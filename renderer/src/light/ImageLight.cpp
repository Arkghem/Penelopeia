#include "light/ImageLight.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace light {

namespace {

constexpr double kPi = 3.14159265358979323846;

// sRGB 的码值换成线性，和 drone::srgbToLinear 同一条式子，查表
const std::array<double, 256>& linearTable() {
    static const std::array<double, 256> table = [] {
        std::array<double, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            t[static_cast<size_t>(i)] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
        }
        return t;
    }();
    return table;
}

double smoothstep(double low, double high, double x) {
    const double t = std::clamp((x - low) / std::max(high - low, 1e-9), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

} // namespace

double srgbToLinear(uint8_t code) {
    return linearTable()[code];
}

double luminance(const glm::dvec3& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

Estimate estimate(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                  const glm::dmat3& frameToBase, const Config& config) {
    const auto start = std::chrono::steady_clock::now();
    Estimate e;
    if (rgba == nullptr || w == 0 || h == 0 || k.fx <= 0.0 || k.fy <= 0.0) {
        e.nanoseconds = 0;
        return e;
    }
    const int step = std::max(1, static_cast<int>(std::lround(
                                     std::sqrt(static_cast<double>(w) * static_cast<double>(h) /
                                               static_cast<double>(std::max(config.samples, 1))))));
    const double pixelOmega =
        static_cast<double>(step) * static_cast<double>(step) / (k.fx * k.fy);

    // ---- 第一遍：累加。V0 = ∫ dω，M = ∫ d dω；S0 = ∫ L dω，S1 = ∫ L d dω（三个通道）。
    // 存成 4×4 的 A = [[V0, M],[Mᵀ, Q]] 和每个通道的 [S0, S1]（Q 现在用不上，留着和独立算的积分对拍）。
    // 地平线以上（相机坐标里 d_y < 0）的立体角和它那一片的 ∫ L dω 另外记 ----
    std::array<std::array<double, 4>, 4> a{};
    std::array<std::array<double, 4>, 3> s{};      // [通道][S0, Sx, Sy, Sz]
    double upOmega = 0.0;
    std::array<double, 3> upS{};                   // [通道]
    std::vector<float> scratch;
    scratch.reserve(static_cast<size_t>(((w + step - 1) / step) * ((h + step - 1) / step)) * 8);

    const auto& table = linearTable();
    for (uint32_t v = 0; v < h; v += static_cast<uint32_t>(step)) {
        const double y = (static_cast<double>(v) + 0.5 - k.cy) / k.fy;
        for (uint32_t u = 0; u < w; u += static_cast<uint32_t>(step)) {
            const double x = (static_cast<double>(u) + 0.5 - k.cx) / k.fx;
            const double zz = 1.0 / (x * x + y * y + 1.0);
            const double omega = pixelOmega * zz * std::sqrt(zz);        // dω = 像素的面积 × (x²+y²+1)^−3/2
            const glm::dvec3 dCam(x * std::sqrt(zz), y * std::sqrt(zz), std::sqrt(zz));
            const glm::dvec3 d = glm::normalize(frameToBase * dCam);
            const uint8_t* px = rgba + (static_cast<size_t>(v) * w + u) * 4;
            const glm::dvec3 c(table[px[0]], table[px[1]], table[px[2]]);

            // 斜率在帧的相机坐标里拟合（dCam）：看到的范围在相机坐标里是不变的，下面的“份额”才和相机转到哪无关。
            // 存给第二遍的方向是基准里的（d），太阳的方向要基准里的
            a[0][0] += omega;
            for (int i = 0; i < 3; ++i) {
                a[0][1 + i] += dCam[i] * omega;
                a[1 + i][0] += dCam[i] * omega;
                for (int j = 0; j < 3; ++j) {
                    a[1 + i][1 + j] += dCam[i] * dCam[j] * omega;
                }
            }
            for (int ch = 0; ch < 3; ++ch) {
                s[static_cast<size_t>(ch)][0] += c[ch] * omega;
                for (int i = 0; i < 3; ++i) {
                    s[static_cast<size_t>(ch)][1 + i] += c[ch] * dCam[i] * omega;
                }
            }
            if (dCam.y < 0.0) {
                upOmega += omega;
                for (int ch = 0; ch < 3; ++ch) {
                    upS[static_cast<size_t>(ch)] += c[ch] * omega;
                }
            }
            // 第二遍（太阳）要用：方向、线性的色、立体角元
            scratch.push_back(static_cast<float>(d.x));
            scratch.push_back(static_cast<float>(d.y));
            scratch.push_back(static_cast<float>(d.z));
            scratch.push_back(static_cast<float>(c.x));
            scratch.push_back(static_cast<float>(c.y));
            scratch.push_back(static_cast<float>(c.z));
            scratch.push_back(static_cast<float>(omega));
            scratch.push_back(0.0f);
        }
    }

    // ---- 各向同性的项和一阶项 ----
    // 左右、前后：一阶的矩除以 2π，a = ∫ (L − m) d dω 只算视场里的，没看到的按平均的辐亮度 m 补上（补的对矩没有贡献）。
    // 竖直：地平线上下两半各当成均匀的半球，env0 = (L上 + L下)/2，一阶项 = (L上 − L下)/2；有一半几乎看不到时退回矩。
    // 每个分量夹到 ±env0，模型不落到 0 以下。
    // （12 月 14 日起先是解 Q·b = S1 − m·M 再乘上 Q_ii ÷ (4π/3)，常数和斜率也试着放在一起拟合过：视场里 d_z 总在
    // 0.74 到 1 之间，常数那一列和 d_z 那一列几乎成正比，解出来的常数没有意义。现在不解方程了。）
    glm::dmat3 env1Cam(0.0);                           // 列是相机坐标里的轴，行是颜色通道
    const double total = std::max(a[0][0], 1e-18);
    const bool split = upOmega >= config.minZoneShare * total && (total - upOmega) >= config.minZoneShare * total;
    for (int ch = 0; ch < 3; ++ch) {
        const double mean = std::max(s[static_cast<size_t>(ch)][0] / total, 0.0);
        double m = mean;
        if (split) {
            const double up = std::max(upS[static_cast<size_t>(ch)] / upOmega, 0.0);
            const double down = std::max((s[static_cast<size_t>(ch)][0] - upS[static_cast<size_t>(ch)]) / (total - upOmega), 0.0);
            m = (up + down) / 2.0;
            // y 向下：法线朝上是 n_y = −1，要它得 L上，斜率就是 (L下 − L上)/2
            env1Cam[1][ch] = std::clamp((down - up) / 2.0, -m, m);
        } else {
            env1Cam[1][ch] = std::clamp((s[static_cast<size_t>(ch)][2] - mean * a[0][2]) / (2.0 * kPi), -m, m);
        }
        e.env0[ch] = m;
        for (const int i : { 0, 2 }) {
            const double moment = s[static_cast<size_t>(ch)][1 + i] - mean * a[0][1 + i];
            env1Cam[static_cast<size_t>(i)][ch] = std::clamp(moment / (2.0 * kPi), -m, m);
        }
    }
    // 换到基准里：法线 n_基 = R·n_相机，env1_基·n_基 = env1_相机·n_相机，所以 env1_基 = env1_相机·Rᵀ
    e.env1 = env1Cam * glm::transpose(frameToBase);
    e.meanLum = luminance(e.env0);

    // ---- 第二遍：亮斑的质心 ----
    double spotStrength = 0.0;
    glm::dvec3 centroid(0.0);
    if (e.meanLum >= config.minMeanLum) {
        const double threshold = config.sunKnee * e.meanLum;
        double weight = 0.0, weightedLum = 0.0;
        glm::dvec3 colour(0.0);
        for (size_t i = 0; i + 7 < scratch.size(); i += 8) {
            const glm::dvec3 d(scratch[i], scratch[i + 1], scratch[i + 2]);
            const glm::dvec3 c(scratch[i + 3], scratch[i + 4], scratch[i + 5]);
            const double omega = scratch[i + 6];
            const double l = luminance(c);
            const double excess = l - threshold;
            if (excess <= 0.0) {
                continue;
            }
            const double w = excess * omega;
            weight += w;
            weightedLum += w * l;
            centroid += w * d;
            colour += c * (w / std::max(l, 1e-9));      // 亮度的归一色
        }
        if (weight > 0.0) {
            centroid /= weight;
            e.sunColour = colour / weight;
            e.hasSpot = true;
            // 集中度看亮斑在方向上铺得多开：质心周围 1 − cos 的加权平均，一个点是 0。不用质心的模长：视场只有
            // 90° × 60°，里面的方向都挤在一个锥里，质心的模长再小也到不了 0.7 以下，分不出点光源和铺开的亮带
            const glm::dvec3 axis = glm::normalize(centroid);
            double spread = 0.0;
            for (size_t i = 0; i + 7 < scratch.size(); i += 8) {
                const glm::dvec3 d(scratch[i], scratch[i + 1], scratch[i + 2]);
                const double l = luminance(glm::dvec3(scratch[i + 3], scratch[i + 4], scratch[i + 5]));
                const double excess = l - threshold;
                if (excess > 0.0) {
                    spread += excess * scratch[i + 6] * (1.0 - glm::dot(d, axis));
                }
            }
            spread /= weight;
            e.concentration = 1.0 - std::clamp(spread / config.spreadRef, 0.0, 1.0);
            // 强度跟着整幅的亮度走（曝光一致），跟着亮斑比整幅亮出多少走，再过集中度的门。乘 π：这是辐照度，着色器里
            // 对它除 π；环境光是辐照度除过 π 的
            const double contrast = std::max(weightedLum / weight / e.meanLum - 1.0, 0.0);
            spotStrength = kPi * e.meanLum * config.contrastGain * contrast *
                           smoothstep(config.concLow, config.concHigh, e.concentration);
        }
    }

    // ---- 方向光：方向是给定的，强度和颜色从画面来 ----
    const glm::dvec3 dir = glm::normalize(config.manualDirection ? config.manualSunDirection : config.fallbackDirection);
    if (e.hasSpot) {
        e.spotDirection = glm::normalize(centroid);
    }
    double strength = 0.0;
    if (e.meanLum >= config.minMeanLum) {
        strength = kPi * e.meanLum * config.contrastGain * config.fallbackContrast;     // 下限：跟着整幅的亮度走
        if (spotStrength > 0.0) {
            strength = std::max(strength, spotStrength);                              // 有集中的亮斑：更强，颜色是亮斑的
        }
    }
    if (config.manualStrength) {
        strength = config.manualSunStrength;
    }
    e.sunStrength = strength;
    e.sunCentroid = dir * strength;
    e.hasSun = strength > 0.0;
    e.nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    return e;
}

Estimate scaled(const Estimate& e, double ambient, double sun) {
    Estimate out = e;
    out.env0 *= ambient;
    out.env1 *= ambient;
    out.sunStrength *= sun;
    out.hasSun = out.sunStrength > 0.0;     // 和 estimate() 的约定一致：有方向光就是强度大于 0
    return out;
}

Estimate advance(const Estimate& current, const Estimate& raw, double dt, const Config& config) {
    if (!current.hasSun && current.sunStrength == 0.0 && current.meanLum == 0.0) {
        // 还没有过估计：直接从这一张开始，诊断的量照这一张的
        Estimate e = raw;
        return e;
    }
    const double tau = std::max(config.tau, 1e-3);
    Estimate e = current;
    if (!(dt >= 10.0 * tau)) {
        const double alpha = (dt <= 0.0) ? 0.0 : 1.0 - std::exp(-dt / tau);
        const auto lerp = [alpha](const glm::dvec3& a, const glm::dvec3& b) { return a + (b - a) * alpha; };
        e.env0 = lerp(current.env0, raw.env0);
        e.env1 = current.env1 + (raw.env1 - current.env1) * alpha;
        e.sunCentroid = lerp(current.sunCentroid, raw.sunCentroid);
        e.sunStrength = current.sunStrength + (raw.sunStrength - current.sunStrength) * alpha;
        e.meanLum = current.meanLum + (raw.meanLum - current.meanLum) * alpha;
    } else {
        e.env0 = raw.env0;
        e.env1 = raw.env1;
        e.sunCentroid = raw.sunCentroid;
        e.sunStrength = raw.sunStrength;
        e.meanLum = raw.meanLum;
    }
    if (raw.hasSun) {
        e.sunColour = raw.sunColour;
    }
    e.concentration = raw.concentration;
    e.hasSun = raw.hasSun;
    e.hasSpot = raw.hasSpot;
    e.nanoseconds = raw.nanoseconds;
    return e;
}

const Estimate& Estimator::push(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                                const glm::dmat3& frameToBase, int64_t nowNs) {
    Estimate raw = estimate(rgba, w, h, k, frameToBase, m_config);
    const double dt = m_started ? static_cast<double>(nowNs - m_lastNs) * 1e-9 : 0.0;
    m_current = advance(m_started ? m_current : Estimate{}, raw, dt, m_config);
    m_started = true;
    m_lastNs = nowNs;
    return m_current;
}

// ---- Worker ----

Worker::Worker(const Config& config) : m_config(config), m_thread([this] { run(); }) {}

Worker::~Worker() {
    {
        const std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_cv.notify_all();
    m_thread.join();
}

void Worker::submit(std::vector<uint8_t>&& rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                    const glm::dmat3& frameToBase, int64_t atNs, uint32_t generation) {
    {
        const std::lock_guard lock(m_mutex);
        // 排队的不超过两张：工作线程追不上（机器被占着）时丢掉最旧的
        while (m_queue.size() >= 2) {
            m_queue.pop_front();
            --m_pending;
            ++m_dropped;
        }
        m_queue.push_back(Task{ std::move(rgba), w, h, k, frameToBase, atNs, generation });
        ++m_pending;
    }
    m_cv.notify_one();
}

std::optional<Estimate> Worker::current() const {
    const std::lock_guard lock(m_mutex);
    return m_current;
}

void Worker::drain() {
    std::unique_lock lock(m_mutex);
    m_cv.wait(lock, [this] { return m_pending == 0; });
}

uint64_t Worker::solved() const {
    const std::lock_guard lock(m_mutex);
    return m_solved;
}

uint64_t Worker::dropped() const {
    const std::lock_guard lock(m_mutex);
    return m_dropped;
}

void Worker::run() {
    Estimator estimator(m_config);
    uint32_t generation = 0;
    bool started = false;
    for (;;) {
        Task task;
        {
            std::unique_lock lock(m_mutex);
            m_cv.wait(lock, [this] { return m_stopping || !m_queue.empty(); });
            if (m_queue.empty()) {
                return;         // 要停了，而且没有排队的
            }
            task = std::move(m_queue.front());
            m_queue.pop_front();
        }
        // 换了基准：估计从这一张重新开始，立方图的覆盖记录也清掉
        if (!started || task.generation != generation) {
            estimator.reset();
            m_cubeWork.reset();
            started = true;
            generation = task.generation;
        }
        estimator.push(task.rgba.data(), task.w, task.h, task.k, task.frameToBase, task.atNs);
        // 镜面环境光（C22）：和估计用同一批像素画立方图，没看到的方向用刚算出的估计补
        m_cubeWork.paint(task.rgba.data(), task.w, task.h, task.k, task.frameToBase, estimator.current());
        task.rgba.clear();
        task.rgba.shrink_to_fit();
        const std::lock_guard lock(m_mutex);
        m_current = estimator.current();
        m_cube = m_cubeWork;
        m_cubeGeneration = m_cubeWork.generation;
        ++m_solved;
        --m_pending;
        m_cv.notify_all();
    }
}

uint64_t Worker::cubeGeneration(void) const {
    const std::lock_guard lock(m_mutex);
    return m_cubeGeneration;
}

SpecCube Worker::cube(void) const {
    const std::lock_guard lock(m_mutex);
    return m_cube;
}

} // namespace light
