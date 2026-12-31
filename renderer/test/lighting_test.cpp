// lighting_test：从画面解算光照（C19，light/ImageLight）的单元测试。不开窗口、不用 GPU。
//
//   1. 纯色的帧：各向同性的环境光等于这个颜色（线性），一阶项是 0，没有方向光（第 1、2、4、5 项里都把“没有亮斑时退到
//      默认的方向”关掉，那一件事在第 8 项）
//   2. 左右渐变的帧：一阶项对一个独立算的积分（全分辨率、矩除以 2π）差不到 1%，符号对
//   3. 已知位置的一个亮斑：质心的方向和解析的差不到 1 度，集中度高，方向光比没有亮斑时强、颜色是亮斑的、方向不跟它走；
//      帧的位姿转了以后再量质心还是不到 1 度
//   4. 亮斑拿掉以后：3 个时间常数内强度降到 5% 以下，方向不变；头一张直接就是原始的估计
//   5. 铺开的亮带（阴天）：亮斑在，但铺开了，从它来的强度是 0
//   6. 解算用的时间：832×464 和 1664×928（只看量级，门槛放到清单的 3 倍）
//   7. 工作线程（light::Worker）：结果和顺序调 Estimator 的逐位相同；像素的所有权交过去；换了基准从这一张重新开始；
//      排队里最多两张；不 drain 就析构也不挂
//   8. 方向光：方向是给定的（默认的，或者 --sun），不跟亮斑走；强度从画面来，没有集中的亮斑时是下限、有亮斑更强，
//      颜色有亮斑时是亮斑的；--sun 只给方向、给强度、强度给 0；黑画面没有方向光；亮斑出现、消失时强度平滑、方向不变
//   9. 上下的差：上半一种亮度、下半另一种的一张图，当成两个均匀的半球，法线朝上的面得上半的亮度、朝下的得下半的
//
// 清单在 docs/sessions/C19-画面解算光照.md。退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。
// 带“[量]”的行是数。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <tuple>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "camera/Reproject.h"
#include "light/ImageLight.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr double kPi = 3.14159265358979323846;

// 一帧 8 位的 sRGB，按线性的值填
struct Frame {
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> rgba;

    Frame(uint32_t width, uint32_t height, const glm::dvec3& linear) : w(width), h(height), rgba(static_cast<size_t>(width) * height * 4) {
        for (uint32_t v = 0; v < h; ++v) {
            for (uint32_t u = 0; u < w; ++u) {
                set(u, v, linear);
            }
        }
    }

    static uint8_t toCode(double linear) {
        const double code = linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
        return static_cast<uint8_t>(std::lround(std::clamp(code, 0.0, 1.0) * 255.0));
    }

    void set(uint32_t u, uint32_t v, const glm::dvec3& linear) {
        uint8_t* p = rgba.data() + (static_cast<size_t>(v) * w + u) * 4;
        p[0] = toCode(linear.x);
        p[1] = toCode(linear.y);
        p[2] = toCode(linear.z);
        p[3] = 255;
    }

    glm::dvec3 at(uint32_t u, uint32_t v) const {
        const uint8_t* p = rgba.data() + (static_cast<size_t>(v) * w + u) * 4;
        return glm::dvec3(light::srgbToLinear(p[0]), light::srgbToLinear(p[1]), light::srgbToLinear(p[2]));
    }
};

// 3×3 的一阶项有多大：三列的长度的和
double matNorm(const glm::dmat3& m) {
    return glm::length(m[0]) + glm::length(m[1]) + glm::length(m[2]);
}

double angleDeg(const glm::dvec3& a, const glm::dvec3& b) {
    return std::acos(std::clamp(glm::dot(glm::normalize(a), glm::normalize(b)), -1.0, 1.0)) * 180.0 / kPi;
}

// 解析的方向：像素 (u, v) 的中心在帧的相机坐标里的方向，转到基准里
glm::dvec3 analyticDirection(uint32_t u, uint32_t v, const cam::Intrinsics& k, const glm::dmat3& frameToBase) {
    return glm::normalize(frameToBase * glm::dvec3((static_cast<double>(u) + 0.5 - k.cx) / k.fx,
                                                    (static_cast<double>(v) + 0.5 - k.cy) / k.fy, 1.0));
}

// 1. 纯色
void testSolidColour(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const glm::dvec3 colour(0.4, 0.25, 0.1);
    Frame frame(832, 464, colour);
    const glm::dvec3 decoded = frame.at(400, 200);             // 量化到 8 位以后的线性的值
    light::Config config;
    config.fallbackContrast = 0.0;
    const glm::dmat3 pose(1.0);
    const light::Estimate e = light::estimate(frame.rgba.data(), frame.w, frame.h, k, pose, config);
    CHECK(glm::all(glm::lessThan(glm::abs(e.env0 - decoded), glm::dvec3(1e-9))), "纯色：各向同性的环境光等于这个颜色");
    CHECK(matNorm(e.env1) < 1e-9, "纯色：一阶项是 0");
    CHECK(std::abs(e.meanLum - light::luminance(decoded)) < 1e-12, "纯色：平均亮度对");
    CHECK(!e.hasSun && e.sunStrength == 0.0 && !e.hasSpot, "纯色：没有方向光，也没有亮斑");
}

// 2. 左右渐变，对一个独立算的积分
void testGradient(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame frame(w, h, glm::dvec3(0.0));
    for (uint32_t u = 0; u < w; ++u) {
        const double l = 0.05 + 0.6 * (static_cast<double>(u) + 0.5) / w;
        for (uint32_t v = 0; v < h; ++v) {
            frame.set(u, v, glm::dvec3(l, l * 0.9, l * 0.8));
        }
    }
    const glm::dmat3 pose(1.0);
    light::Config config;
    config.fallbackContrast = 0.0;
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, pose, config);

    // 独立的算法：全分辨率、按像素累加。各向同性的项是 S0 / V0，一阶项是矩除以 2π，同样的夹取
    glm::dmat4 a(0.0);
    glm::dvec4 s[3](glm::dvec4(0.0), glm::dvec4(0.0), glm::dvec4(0.0));
    for (uint32_t v = 0; v < h; ++v) {
        for (uint32_t u = 0; u < w; ++u) {
            const glm::dvec3 d = analyticDirection(u, v, k, pose);
            const glm::dvec3 c = frame.at(u, v);
            const double x = (static_cast<double>(u) + 0.5 - k.cx) / k.fx;
            const double y = (static_cast<double>(v) + 0.5 - k.cy) / k.fy;
            const double omega = std::pow(x * x + y * y + 1.0, -1.5) / (k.fx * k.fy);
            a[0][0] += omega;
            for (int i = 0; i < 3; ++i) {
                a[0][1 + i] += d[i] * omega;
                a[1 + i][0] += d[i] * omega;
                for (int j = 0; j < 3; ++j) {
                    a[1 + i][1 + j] += d[i] * d[j] * omega;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    s[ch][1 + i] += c[ch] * d[i] * omega;
                }
            }
            for (int ch = 0; ch < 3; ++ch) {
                s[ch][0] += c[ch] * omega;
            }
        }
    }
    for (int ch = 0; ch < 3; ++ch) {
        const double a0 = std::max(s[ch][0] / a[0][0], 0.0);
        CHECK(std::abs(e.env0[ch] - a0) / a0 < 0.005, "渐变：各向同性的项对独立算的积分，0.5% 以内");
        for (int i = 0; i < 3; ++i) {
            const double want = std::clamp((s[ch][1 + i] - a0 * a[0][1 + i]) / (2.0 * kPi), -a0, a0);
            const double got = e.env1[static_cast<size_t>(i)][ch];
            // 采样间隔是 3 像素，对接近 0 的分量差到一成上下；所以绝对值上放宽到平均亮度的万分之一
            CHECK(std::abs(got - want) <= 0.01 * std::abs(want) + 1e-4 * a0,
                  "渐变：一阶项（矩除以 2π）对独立算的积分，1% 以内（接近 0 的分量看绝对值）");
        }
    }
    // 沿 y 轴的差 1e-8 上下：上下两半采到的行数不一样（78 对 77），像素的立体角元在 x、y 上分不开，权重差一点
    CHECK(e.env1[0][0] > 0.0 && std::abs(e.env1[1][0]) < 1e-6, "渐变：右边亮，沿 x 轴的斜率朝 +x（相机坐标里 x 向右），沿 y 轴的是 0");
    CHECK(!e.hasSun && !e.hasSpot, "渐变：没有亮斑");
}

// 3. 亮斑
void testSunSpot(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame frame(w, h, glm::dvec3(0.2));
    const uint32_t u0 = 600, v0 = 140, radius = 20;
    for (uint32_t v = v0 - radius; v <= v0 + radius; ++v) {
        for (uint32_t u = u0 - radius; u <= u0 + radius; ++u) {
            const double dx = static_cast<double>(u) - static_cast<double>(u0), dy = static_cast<double>(v) - static_cast<double>(v0);
            if (dx * dx + dy * dy <= static_cast<double>(radius) * radius) {
                frame.set(u, v, glm::dvec3(1.0, 0.95, 0.85));
            }
        }
    }
    const light::Config config;
    const glm::dmat3 identity(1.0);
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, identity, config);
    const glm::dvec3 want = analyticDirection(u0, v0, k, identity);
    const glm::dvec3 defaultDir = glm::normalize(config.fallbackDirection);
    CHECK(e.hasSpot, "亮斑：有亮斑");
    CHECK(angleDeg(e.spotDirection, want) < 1.0, "亮斑：质心的方向和解析的差不到 1 度");
    CHECK(e.concentration > 0.9, "亮斑：集中度高");
    CHECK(e.hasSun && e.sunStrength > 0.0, "亮斑：有方向光");
    // 没有亮斑的同一张图：强度是下限；有集中的亮斑更强
    Frame plain(w, h, glm::dvec3(0.2));
    const light::Estimate base = light::estimate(plain.rgba.data(), w, h, k, identity, config);
    const double floor = kPi * base.meanLum * config.contrastGain * config.fallbackContrast;
    CHECK(base.hasSun && std::abs(base.sunStrength - floor) < 1e-9 * floor, "没有亮斑：方向光的强度是下限（跟着整幅的亮度）");
    CHECK(e.sunStrength > base.sunStrength, "亮斑：有集中的亮斑时方向光更强");
    CHECK(angleDeg(e.sunCentroid, defaultDir) < 1e-3, "亮斑：方向光的方向是默认的，不跟亮斑走");
    CHECK(e.sunColour.x > e.sunColour.z && base.sunColour == glm::dvec3(1.0), "亮斑：有亮斑时颜色是亮斑的，没有是白的");
    std::printf("[量] 亮斑半径 %u 像素在 (%u, %u)：质心的方向差 %.4f 度，集中度 %.4f，环境光的亮度 %.4f，方向光的强度 %.4f"
                "（没有亮斑 %.4f）\n",
                radius, u0, v0, angleDeg(e.spotDirection, want), e.concentration, e.meanLum, e.sunStrength, base.sunStrength);

    // 帧的位姿转 30 度（绕一个斜的轴）：质心的方向跟着转
    const glm::dvec3 axis = glm::normalize(glm::dvec3(0.3, -0.5, 0.8));
    const glm::dmat3 pose = glm::mat3_cast(glm::angleAxis(glm::radians(30.0), axis));
    const light::Estimate turned = light::estimate(frame.rgba.data(), w, h, k, pose, config);
    CHECK(angleDeg(turned.spotDirection, pose * want) < 1.0, "亮斑：帧的位姿转 30 度以后，质心的方向差还是不到 1 度");
    // 位姿是 R：换到基准里的一阶项是 env1_相机·Rᵀ（斜率和份额都在相机坐标里算）
    CHECK(matNorm(turned.env1 - e.env1 * glm::transpose(pose)) < 1e-6, "亮斑：一阶项换到基准里是 env1·Rᵀ");
}

// 4. 时间上的平滑
void testTemporal(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame withSpot(w, h, glm::dvec3(0.2));
    Frame without(w, h, glm::dvec3(0.2));
    for (uint32_t v = 120; v < 160; ++v) {
        for (uint32_t u = 580; u < 620; ++u) {
            withSpot.set(u, v, glm::dvec3(1.0));
        }
    }
    light::Config config;
    config.tau = 0.5;
    config.fallbackContrast = 0.0;      // 亮斑拿掉以后要降到 0：不退到默认的方向
    const glm::dmat3 pose(1.0);
    light::Estimator estimator(config);
    const light::Estimate& first = estimator.push(withSpot.rgba.data(), w, h, k, pose, 1000000000);
    const light::Estimate raw = light::estimate(withSpot.rgba.data(), w, h, k, pose, config);
    CHECK(first.sunStrength == raw.sunStrength && first.env0 == raw.env0, "头一张直接就是原始的估计");
    const glm::dvec3 direction = glm::normalize(first.sunCentroid);
    const double strength0 = first.sunStrength;
    CHECK(strength0 > 0.0, "头一张有太阳");
    int64_t now = 1000000000;
    for (int i = 0; i < 15; ++i) {                 // 15 步、每步 0.1 秒：3 个时间常数
        now += 100000000;
        estimator.push(without.rgba.data(), w, h, k, pose, now);
    }
    const light::Estimate& later = estimator.current();
    CHECK(later.sunStrength <= 0.05 * strength0, "亮斑拿掉以后 3 个时间常数内强度降到 5% 以下");
    CHECK(angleDeg(later.sunCentroid, direction) < 1e-6, "衰减的时候方向不变");
    CHECK(std::abs(later.sunStrength / strength0 - std::exp(-3.0)) < 1e-9, "衰减是指数的：e 的负 3 次方");
    CHECK(!later.hasSun && later.concentration == 0.0 && !later.hasSpot, "诊断的量是最新一张的");
    std::printf("[量] 亮斑拿掉以后 1.5 秒：强度是原来的 %.5f（e 的负 3 次方是 %.5f）\n", later.sunStrength / strength0,
                std::exp(-3.0));
}

// 5. 阴天：铺开的亮带
void testOvercast(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame frame(w, h, glm::dvec3(0.2));
    for (uint32_t v = 0; v < 110; ++v) {
        for (uint32_t u = 0; u < w; ++u) {
            frame.set(u, v, glm::dvec3(0.9));
        }
    }
    light::Config config;
    config.fallbackContrast = 0.0;
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, glm::dmat3(1.0), config);
    CHECK(e.hasSpot, "阴天：有亮斑（顶上的亮带比平均亮度亮一倍以上）");
    CHECK(e.concentration < config.concLow, "阴天：集中度低");
    CHECK(!e.hasSun && e.sunStrength == 0.0, "阴天（不退到默认的方向）：从亮斑来的强度是 0");
    CHECK(e.env1[1][0] < 0.0, "阴天：上面亮，沿 y 轴的斜率朝 −y（相机坐标里 y 向下）");
    std::printf("[量] 顶上的亮带：集中度 %.4f，环境光的亮度 %.4f，沿 x、y、z 轴的斜率（红） (%.5f, %.5f, %.5f)\n",
                e.concentration, e.meanLum, e.env1[0][0], e.env1[1][0], e.env1[2][0]);
}

// 6. 时间
void testTiming(void) {
    uint64_t rng = 0x12345678;
    const auto next = [&]() {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return static_cast<double>(z ^ (z >> 31)) / 18446744073709551616.0;
    };
    const light::Config config;
    for (const auto& [w, h, budget] : { std::tuple<uint32_t, uint32_t, double>{ 832, 464, 3.0 }, { 1664, 928, 12.0 } }) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
        for (size_t i = 0; i < rgba.size(); i += 4) {
            const double l = next();
            rgba[i] = Frame::toCode(l);
            rgba[i + 1] = Frame::toCode(l * 0.9);
            rgba[i + 2] = Frame::toCode(l * 0.8);
            rgba[i + 3] = 255;
        }
        const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, w, h);
        std::vector<double> ms;
        for (int i = 0; i < 21; ++i) {
            const light::Estimate e = light::estimate(rgba.data(), w, h, k, glm::dmat3(1.0), config);
            ms.push_back(static_cast<double>(e.nanoseconds) * 1e-6);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("[量] 解算 %ux%u：中位数 %.3f 毫秒，最小 %.3f，最大 %.3f（21 次）\n", w, h, ms[10], ms.front(), ms.back());
        CHECK(ms[10] < budget, "解算用的时间在门槛以内（清单的 3 倍）");

        // 立方图的画（C22）：和解算用同一张帧，同样的门槛
        light::SpecCube cube;
        light::Estimate sh;
        sh.env0 = glm::dvec3(0.2, 0.3, 0.1);
        std::vector<double> paintMs;
        for (int i = 0; i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            cube.paint(rgba.data(), w, h, k, glm::dmat3(1.0), sh);
            paintMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(paintMs.begin(), paintMs.end());
        std::printf("[量] 立方图 %ux%u：中位数 %.3f 毫秒，最小 %.3f，最大 %.3f（21 次）\n",
                    w, h, paintMs[10], paintMs.front(), paintMs.back());
        CHECK(paintMs[10] < budget, "立方图的画在门槛以内（和解算同一把尺）");
    }
}

// 7. 工作线程
void testWorker(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame withSpot(w, h, glm::dvec3(0.2));
    for (uint32_t v = 120; v < 160; ++v) {
        for (uint32_t u = 580; u < 620; ++u) {
            withSpot.set(u, v, glm::dvec3(1.0));
        }
    }
    Frame without(w, h, glm::dvec3(0.2, 0.3, 0.1));
    const glm::dmat3 pose(1.0);
    light::Config config;
    light::Worker worker(config);
    light::Estimator sequential(config);
    CHECK(!worker.current().has_value(), "工作线程：一张都没算完时是空");
    int64_t now = 5000000000;
    int64_t solves = 0;
    for (int i = 0; i < 6; ++i) {
        const Frame& f = (i % 2 == 0) ? withSpot : without;
        std::vector<uint8_t> rgba = f.rgba;
        worker.submit(std::move(rgba), w, h, k, pose, now, 0);
        CHECK(rgba.empty(), "工作线程：像素的所有权交过去了");
        sequential.push(f.rgba.data(), w, h, k, pose, now);
        now += 62500000;
        ++solves;
    }
    worker.drain();
    const std::optional<light::Estimate> got = worker.current();
    CHECK(got.has_value(), "工作线程：drain 以后有估计");
    if (got.has_value()) {
        const light::Estimate& want = sequential.current();
        CHECK(got->env0 == want.env0 && got->env1 == want.env1 && got->sunCentroid == want.sunCentroid &&
              got->sunStrength == want.sunStrength && got->meanLum == want.meanLum,
              "工作线程：六张交替以后和顺序调 Estimator 的逐位相同");
    }
    CHECK(worker.solved() == static_cast<uint64_t>(solves) && worker.dropped() == 0, "工作线程：六张都算了，没有丢");

    // 镜面环境光（C22）：立方图跟着解算走，每张画一次；+Z 的方向盖住了，采到的是最后一张画面的颜色
    CHECK(worker.cubeGeneration() == static_cast<uint64_t>(solves), "工作线程：立方图每张画一次");
    const light::SpecCube workerCube = worker.cube();
    const glm::vec3 fromCube = workerCube.sample(glm::vec3(0.0f, 0.0f, 1.0f), 0.0f);
    CHECK(glm::length(fromCube - glm::vec3(0.2f, 0.3f, 0.1f)) < 0.05f,
          "工作线程：立方图盖住的方向是最后一张画面的颜色（sRGB 往返有一点舍入）");

    // 换了基准（第 1 轮）：估计从这一张重新开始，等于这一张的原始估计
    {
        std::vector<uint8_t> rgba = withSpot.rgba;
        worker.submit(std::move(rgba), w, h, k, pose, now, 1);
    }
    worker.drain();
    const light::Estimate raw = light::estimate(withSpot.rgba.data(), w, h, k, pose, config);
    CHECK(worker.current().has_value() && worker.current()->env0 == raw.env0 && worker.current()->sunStrength == raw.sunStrength,
          "工作线程：换了基准以后等于这一张的原始估计");
    CHECK(worker.solved() == static_cast<uint64_t>(solves) + 1, "工作线程：第七张也算了");

    // 排队里最多两张。两张大图（2000×2000，各 400 万个采样点）把工作线程占住：第一张算完的时候它一定在算第二张，
    // 这时接连交六张小的，前四张被后面的顶掉，最后两张算
    {
        light::Config busy = config;
        busy.samples = 4000000;
        light::Worker slow(busy);
        const cam::Intrinsics bigK = cam::scaledTo(cam::kLakeIntrinsics, 2000, 2000);
        std::vector<uint8_t> bigA(2000u * 2000u * 4u, 200);
        std::vector<uint8_t> bigB = bigA;
        slow.submit(std::move(bigA), 2000, 2000, bigK, pose, now, 0);
        slow.submit(std::move(bigB), 2000, 2000, bigK, pose, now, 0);
        for (int i = 0; i < 2000 && slow.solved() < 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(slow.solved() >= 1, "工作线程：第一张大图算完了");
        for (int i = 0; i < 6; ++i) {
            std::vector<uint8_t> rgba = without.rgba;
            // 每张隔 10 秒：过了 10 个时间常数，估计直接取这一张的
            slow.submit(std::move(rgba), w, h, k, pose, now + static_cast<int64_t>(i + 1) * 10000000000LL, 0);
        }
        slow.drain();
        // 交了八张：两张大的、六张小的。顶掉的至少四张（六张小的里前四张），算了的至少三张
        CHECK(slow.solved() + slow.dropped() == 8, "工作线程：算了的加丢的等于交进去的");
        CHECK(slow.dropped() >= 4, "工作线程：排队里最多两张，后面的把前面的顶掉");
        CHECK(slow.solved() >= 3, "工作线程：最新的一张永远算");
        CHECK(slow.current().has_value() &&
              glm::all(glm::lessThan(glm::abs(slow.current()->env0 - without.at(10, 10)), glm::dvec3(1e-9))),
              "工作线程：最后一张小的算了（环境光等于它的颜色）");
        std::printf("[量] 排队：交了 8 张，算了 %llu 张，顶掉 %llu 张\n",
                    static_cast<unsigned long long>(slow.solved()), static_cast<unsigned long long>(slow.dropped()));
    }

    // 不 drain 就析构：等正在算的那一张算完，不挂
    {
        light::Worker worker2(config);
        std::vector<uint8_t> rgba = withSpot.rgba;
        worker2.submit(std::move(rgba), w, h, k, pose, now, 0);
    }
    CHECK(true, "工作线程：不 drain 就析构也不挂");
}

// 8. 方向光：方向是给定的（默认的，或者 --sun），强度和颜色从画面来
void testDirectionalLight(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    // 铺开的亮带
    Frame band(w, h, glm::dvec3(0.2));
    for (uint32_t v = 0; v < 110; ++v) {
        for (uint32_t u = 0; u < w; ++u) {
            band.set(u, v, glm::dvec3(0.9));
        }
    }
    // 集中的亮斑
    Frame spot(w, h, glm::dvec3(0.2));
    for (uint32_t v = 120; v < 160; ++v) {
        for (uint32_t u = 580; u < 620; ++u) {
            spot.set(u, v, glm::dvec3(1.0, 0.95, 0.8));
        }
    }
    // 黑画面
    Frame black(w, h, glm::dvec3(0.0));
    const glm::dmat3 pose(1.0);

    light::Config config;
    const glm::dvec3 defaultDir = glm::normalize(config.fallbackDirection);
    const light::Estimate b = light::estimate(band.rgba.data(), w, h, k, pose, config);
    const double floor = kPi * b.meanLum * config.contrastGain * config.fallbackContrast;
    CHECK(b.hasSpot && b.concentration < config.concLow, "方向光：亮带在，铺开了");
    CHECK(b.hasSun && std::abs(b.sunStrength - floor) < 1e-9 * floor, "方向光：没有集中的亮斑时强度是下限 = π × 环境光的亮度 × 增益 × fallbackContrast");
    CHECK(angleDeg(b.sunCentroid, defaultDir) < 1e-3, "方向光：方向是默认的");
    // GCC 和 clang 对 w/l 的求值差 1 ulp，逐位相等会跟着编译器走；"是白的"按各分量差 < 1e-9 判
    const bool white = glm::all(glm::lessThan(glm::abs(b.sunColour - 1.0), glm::dvec3(1e-9)));
    CHECK(white, "方向光：颜色是白的（各分量差 < 1e-9）");
    std::printf("[量] 铺开的亮带：环境的亮度 %.4f，方向光的强度 %.4f（对着它的白面再亮 %.4f），颜色 (%.17g, %.17g, %.17g)\n",
                b.meanLum, b.sunStrength, b.sunStrength / kPi, b.sunColour.x, b.sunColour.y, b.sunColour.z);

    // 集中的亮斑：更强，颜色是亮斑的，方向不变
    const light::Estimate s1 = light::estimate(spot.rgba.data(), w, h, k, pose, config);
    CHECK(s1.hasSun && s1.sunStrength > kPi * s1.meanLum * config.contrastGain * config.fallbackContrast, "方向光：有集中的亮斑时比下限强");
    CHECK(angleDeg(s1.sunCentroid, defaultDir) < 1e-3 && s1.sunColour.x > s1.sunColour.z, "方向光：方向还是默认的，颜色是亮斑的");

    // 没有下限（fallbackContrast 是 0）：有亮斑才有方向光，这是计划里原先写的“阴天时强度归零”
    light::Config off = config;
    off.fallbackContrast = 0.0;
    CHECK(!light::estimate(band.rgba.data(), w, h, k, pose, off).hasSun, "方向光：没有下限时铺开的亮带不给方向光");
    CHECK(light::estimate(spot.rgba.data(), w, h, k, pose, off).hasSun, "方向光：没有下限时集中的亮斑还给");

    // --sun 只给方向
    light::Config dirOnly = config;
    dirOnly.manualDirection = true;
    dirOnly.manualSunDirection = glm::dvec3(0.0, -1.0, 0.0);
    const light::Estimate m1 = light::estimate(band.rgba.data(), w, h, k, pose, dirOnly);
    CHECK(m1.sunStrength == b.sunStrength, "--sun 只给方向：强度不变");
    CHECK(angleDeg(m1.sunCentroid, glm::dvec3(0.0, -1.0, 0.0)) < 1e-3, "--sun 只给方向：方向是给的");
    const light::Estimate m1s = light::estimate(spot.rgba.data(), w, h, k, pose, dirOnly);
    CHECK(angleDeg(m1s.sunCentroid, glm::dvec3(0.0, -1.0, 0.0)) < 1e-3 && m1s.sunStrength == s1.sunStrength,
          "--sun 只给方向：有亮斑时也用手动的方向，强度还是跟着亮斑");

    // --sun 给强度；0 是关掉
    light::Config both = dirOnly;
    both.manualStrength = true;
    both.manualSunStrength = 2.0;
    const light::Estimate m2 = light::estimate(band.rgba.data(), w, h, k, pose, both);
    CHECK(m2.hasSun && m2.sunStrength == 2.0, "--sun 给强度：强度是给的");
    both.manualSunStrength = 0.0;
    const light::Estimate m0 = light::estimate(spot.rgba.data(), w, h, k, pose, both);
    CHECK(!m0.hasSun && m0.sunStrength == 0.0, "--sun 的强度给 0：关掉方向光，画面里有亮斑也没有");

    // 黑画面：没有方向光
    const light::Estimate d = light::estimate(black.rgba.data(), w, h, k, pose, config);
    CHECK(!d.hasSun && !d.hasSpot && d.sunStrength == 0.0, "黑画面：没有方向光");

    // 亮斑出现、消失：强度平滑地过去，方向一直不变
    light::Config smooth = config;
    smooth.tau = 0.5;
    light::Estimator estimator(smooth);
    int64_t now = 1000000000;
    estimator.push(band.rgba.data(), w, h, k, pose, now);
    const double from = estimator.current().sunStrength;
    double minStrength = from, maxStrength = from;
    bool directionSteady = true;
    const auto run = [&](const Frame& f, int steps) {
        for (int i = 0; i < steps; ++i) {
            now += 100000000;
            const light::Estimate& e = estimator.push(f.rgba.data(), w, h, k, pose, now);
            minStrength = std::min(minStrength, e.sunStrength);
            maxStrength = std::max(maxStrength, e.sunStrength);
            directionSteady = directionSteady && angleDeg(e.sunCentroid, defaultDir) < 1e-3;
        }
    };
    run(spot, 15);
    CHECK(std::abs(estimator.current().sunStrength - s1.sunStrength) < 0.06 * std::abs(s1.sunStrength - from),
          "亮斑出现以后 1.5 秒：强度到了亮斑的");
    run(band, 15);
    CHECK(std::abs(estimator.current().sunStrength - floor) < 0.06 * std::abs(s1.sunStrength - floor),
          "亮斑消失以后 1.5 秒：强度回到下限");
    CHECK(directionSteady, "亮斑来去的时候方向一直不变");
    CHECK(from <= minStrength + 1e-12 && maxStrength <= s1.sunStrength + 1e-12, "强度在两头之间，不过冲");
}

// 9. 上下的差
void testSkyGround(void) {
    const cam::Intrinsics k = cam::scaledTo(cam::kLakeIntrinsics, 832, 464);
    const uint32_t w = 832, h = 464;
    Frame frame(w, h, glm::dvec3(0.0));
    // 分界取在光轴上（cy = 231.79）：“上半”是相机坐标里 d_y < 0 的采样点，就是地平线以上。233 不是 3 的倍数也不要紧：
    // 采样的行是 0、3、…、231、234，231 在上半、234 在下半
    const uint32_t horizon = 233;
    const glm::dvec3 sky(0.6, 0.7, 0.9), ground(0.2, 0.15, 0.1);
    for (uint32_t v = 0; v < h; ++v) {
        for (uint32_t u = 0; u < w; ++u) {
            frame.set(u, v, v < horizon ? sky : ground);
        }
    }
    const glm::dvec3 up = frame.at(100, 60), down = frame.at(100, 300);     // 量化到 8 位以后的
    const light::Config config;
    const glm::dmat3 identity(1.0);
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, identity, config);
    const glm::dvec3 facingUp = e.env0 + e.env1 * glm::dvec3(0.0, -1.0, 0.0);
    const glm::dvec3 facingDown = e.env0 + e.env1 * glm::dvec3(0.0, 1.0, 0.0);
    CHECK(glm::all(glm::lessThan(glm::abs(e.env0 - (up + down) / 2.0), glm::dvec3(1e-9))), "上下：各向同性的项是上下两半的平均");
    CHECK(glm::all(glm::lessThan(glm::abs(facingUp - up), glm::dvec3(1e-9))), "上下：法线朝上的面得上半的亮度");
    CHECK(glm::all(glm::lessThan(glm::abs(facingDown - down), glm::dvec3(1e-9))), "上下：法线朝下的面得下半的亮度");
    CHECK(glm::all(glm::lessThan(glm::abs(e.env1[0]) + glm::abs(e.env1[2]), glm::dvec3(1e-3))), "上下：左右、前后没有差");
    std::printf("[量] 上半 (%.3f, %.3f, %.3f)、下半 (%.3f, %.3f, %.3f)：各向同性 (%.4f, %.4f, %.4f)，朝上的面 (%.4f, %.4f, %.4f)，"
                "朝下的面 (%.4f, %.4f, %.4f)\n",
                up.x, up.y, up.z, down.x, down.y, down.z, e.env0.x, e.env0.y, e.env0.z,
                facingUp.x, facingUp.y, facingUp.z, facingDown.x, facingDown.y, facingDown.z);

    // 帧的位姿转 30 度：换到基准里还是 env1·Rᵀ，法线跟着转
    const glm::dvec3 axis = glm::normalize(glm::dvec3(0.3, -0.5, 0.8));
    const glm::dmat3 pose = glm::mat3_cast(glm::angleAxis(glm::radians(30.0), axis));
    const light::Estimate turned = light::estimate(frame.rgba.data(), w, h, k, pose, config);
    const glm::dvec3 upInBase = pose * glm::dvec3(0.0, -1.0, 0.0);
    CHECK(matNorm(turned.env1 - e.env1 * glm::transpose(pose)) < 1e-6, "上下：一阶项换到基准里是 env1·Rᵀ");
    CHECK(glm::all(glm::lessThan(glm::abs(turned.env0 + turned.env1 * upInBase - up), glm::dvec3(1e-9))),
          "上下：法线跟着转到基准里，朝上的面还是得上半的亮度");
}

// 6. 现场调的倍率（12 月 16 日）：scaled() 只乘在输出上，方向、颜色和诊断的量不动
void testScaled(void) {
    light::Estimate e;
    e.env0 = glm::dvec3(0.4, 0.3, 0.2);
    e.env1 = glm::dmat3(0.10, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0, 0.02);
    e.sunCentroid = glm::dvec3(0.0, 0.0, 2.0);
    e.sunStrength = 3.0;
    e.sunColour = glm::dvec3(1.0, 0.9, 0.7);
    e.hasSun = true;
    e.meanLum = 0.35;
    e.hasSpot = true;
    e.concentration = 0.6;
    e.nanoseconds = 1234;

    const light::Estimate same = light::scaled(e, 1.0, 1.0);
    CHECK(same.env0 == e.env0 && same.env1 == e.env1 && same.sunStrength == e.sunStrength && same.hasSun,
          "倍率 1：逐位等于原值");

    const light::Estimate doubled = light::scaled(e, 2.0, 1.0);
    CHECK(glm::all(glm::lessThan(glm::abs(doubled.env0 - e.env0 * 2.0), glm::dvec3(1e-12))),
          "环境光 ×2：env0 翻倍");
    CHECK(matNorm(doubled.env1 - e.env1 * 2.0) < 1e-12, "环境光 ×2：env1 一起翻倍");
    CHECK(doubled.sunStrength == e.sunStrength && doubled.sunColour == e.sunColour && doubled.hasSun,
          "环境光 ×2：方向光不动");

    const light::Estimate sunny = light::scaled(e, 1.0, 0.0);
    CHECK(sunny.sunStrength == 0.0 && !sunny.hasSun && sunny.env0 == e.env0,
          "方向光 ×0：强度归 0、hasSun 落下来，环境光不动");
    CHECK(sunny.sunCentroid == e.sunCentroid && sunny.hasSpot && sunny.concentration == e.concentration
              && sunny.meanLum == e.meanLum && sunny.nanoseconds == e.nanoseconds,
          "方向光 ×0：方向和诊断的量原样");

    const light::Estimate off = light::scaled(e, 0.0, 0.0);
    CHECK(glm::all(glm::equal(off.env0, glm::dvec3(0.0))) && matNorm(off.env1) == 0.0 && !off.hasSun,
          "全关：环境光是 0，方向光也没有");
}

// 7. 镜面环境光（C22）的立方图：面序和 uv 公式（轴向对着面正中，手算的 GLSL 表）、面内的双线性、投影
//（画面里 u 小的是 x 负的方向）、覆盖的持久和重置、盒滤波的最粗一级
void testSpecCube(void) {
    // 六个面各一种颜色：轴向的方向对着那一面的正中，sample 直接出那一面的颜色（面序就钉在这里）
    light::SpecCube cube;
    const glm::vec3 faceColour[6] = {
        { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f },
        { 1.0f, 1.0f, 0.0f }, { 1.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 1.0f },
    };
    const glm::vec3 axes[6] = {
        { 1.0f, 0.0f, 0.0f }, { -1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
        { 0.0f, -1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, -1.0f },
    };
    for (int l = 0; l < light::SpecCube::kLevels; ++l) {
        const uint32_t size = light::SpecCube::levelSize(l);
        for (int face = 0; face < 6; ++face) {
            for (uint32_t i = 0; i < size * size; ++i) {
                cube.levels[l][face][i] = faceColour[face];
            }
        }
    }
    for (int face = 0; face < 6; ++face) {
        CHECK(cube.sample(axes[face], 0.0f) == faceColour[face], "立方图：轴向的方向对着那一面的正中（GLSL 的面序）");
    }
    CHECK(cube.sample(axes[4], 1.0f) == faceColour[4] && cube.sample(axes[4], 5.0f) == faceColour[4],
          "立方图：级间混在整面同一种颜色里不变");

    // 面内的双线性：+Z 面铺一个沿 u 的梯度，面中心（u = 0.5）取到两个 texel 的中点
    light::SpecCube gradient;
    for (uint32_t t = 0; t < light::SpecCube::kSize; ++t) {
        for (uint32_t s = 0; s < light::SpecCube::kSize; ++s) {
            gradient.levels[0][4][t * light::SpecCube::kSize + s] =
                glm::vec3(static_cast<float>(s) / 31.0f, 0.0f, 0.0f);
        }
    }
    const glm::vec3 centre = gradient.sample(glm::vec3(0.0f, 0.0f, 1.0f), 0.0f);
    CHECK(std::abs(centre.r - 0.5f) < 1e-6, "立方图：面内的双线性在中心取到两个 texel 的中点");

    // 投影：相机在基准的原点看着 +Z（frameToBase 是单位阵，OpenCV 的 z 是前方），内参横向 90 度；
    // 画面左半红右半绿，+Z 面上 x 负的方向是红、x 正的是绿
    const uint32_t w = 64, h = 64;
    const cam::Intrinsics k90{ 32.0, 32.0, 32.0, 32.0 };
    Frame scene(w, h, glm::dvec3(0.0));
    for (uint32_t v = 0; v < h; ++v) {
        for (uint32_t u = 0; u < w; ++u) {
            scene.set(u, v, u < w / 2 ? glm::dvec3(1.0, 0.0, 0.0) : glm::dvec3(0.0, 1.0, 0.0));
        }
    }
    light::Estimate shFill;
    shFill.env0 = glm::dvec3(0.1, 0.2, 0.3);
    light::SpecCube painted;
    painted.paint(scene.rgba.data(), w, h, k90, glm::dmat3(1.0), shFill);
    CHECK(painted.generation == 1, "立方图：画一次 generation 加一");
    const glm::vec3 left = painted.sample(glm::vec3(-0.3f, 0.0f, 1.0f), 0.0f);
    const glm::vec3 right = painted.sample(glm::vec3(0.3f, 0.0f, 1.0f), 0.0f);
    CHECK(left.r > 0.9f && left.g < 0.1f, "立方图：投影后 x 负的方向是画面里 u 小的那一半（红）");
    CHECK(right.g > 0.9f && right.r < 0.1f, "立方图：投影后 x 正的方向是绿");
    CHECK(glm::length(painted.sample(glm::vec3(0.0f, 0.0f, -1.0f), 0.0f) - glm::vec3(0.1f, 0.2f, 0.3f)) < 1e-5f,
          "立方图：没盖住的方向用一阶模型补");
    const glm::vec3 coarse = painted.sample(glm::vec3(0.0f, 0.0f, 1.0f), 5.0f);
    CHECK(std::abs(coarse.r - 0.5f) < 0.01f && std::abs(coarse.g - 0.5f) < 0.01f,
          "立方图：最粗一级是整面的平均（盒滤波的预过滤）");

    // 覆盖的持久：第二张画面朝 −Z（yaw 180 度），+Z 面上画的留着；reset 以后回一阶模型
    light::SpecCube persist;
    persist.paint(scene.rgba.data(), w, h, k90, glm::dmat3(1.0), shFill);
    const glm::dmat3 yaw180 = glm::mat3_cast(glm::angleAxis(glm::radians(180.0), glm::dvec3(0.0, 1.0, 0.0)));
    Frame back(w, h, glm::dvec3(0.0, 0.0, 1.0));
    persist.paint(back.rgba.data(), w, h, k90, yaw180, shFill);
    CHECK(persist.sample(glm::vec3(-0.3f, 0.0f, 1.0f), 0.0f).r > 0.9f, "立方图：看到过的方向留着（持久）");
    CHECK(persist.sample(glm::vec3(0.0f, 0.0f, -1.0f), 0.0f).b > 0.9f, "立方图：新盖住的方向是新画面的");
    persist.reset();
    persist.paint(back.rgba.data(), w, h, k90, yaw180, shFill);
    CHECK(glm::length(persist.sample(glm::vec3(-0.3f, 0.0f, 1.0f), 0.0f) - glm::vec3(0.1f, 0.2f, 0.3f)) < 1e-5f,
          "立方图：reset 以后没盖住的方向回到一阶模型");
}

} // namespace

int main(void) {
    testSolidColour();
    testGradient();
    testSunSpot();
    testTemporal();
    testOvercast();
    testTiming();
    testWorker();
    testDirectionalLight();
    testSkyGround();
    testScaled();
    testSpecCube();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] lighting: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("[PASS] lighting: %d checks\n", g_checks);
    return 0;
}
