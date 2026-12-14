// lighting_test：从画面解算光照（C19，light/ImageLight）的单元测试。不开窗口、不用 GPU。
//
//   1. 纯色的帧：各向同性的环境光等于这个颜色（线性），一阶项是 0，没有太阳
//   2. 左右渐变的帧：对一个独立算的积分（全分辨率、glm::inverse 解法方程）差不到 1%，符号对
//   3. 已知位置的一个亮斑：太阳的方向和解析的差不到 1 度，集中度高，强度大于 0；帧的位姿转了以后再量还是不到 1 度
//   4. 亮斑拿掉以后：3 个时间常数内强度降到 5% 以下，方向不变；头一张直接就是原始的估计
//   5. 铺开的亮带（阴天）：太阳的强度是 0
//   6. 解算用的时间：832×464 和 1664×928（只看量级，门槛放到清单的 3 倍）
//   7. 工作线程（light::Worker）：结果和顺序调 Estimator 的逐位相同；像素的所有权交过去；换了基准从这一张重新开始；
//      排队里最多两张；不 drain 就析构也不挂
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
    const light::Config config;
    const glm::dmat3 pose(1.0);
    const light::Estimate e = light::estimate(frame.rgba.data(), frame.w, frame.h, k, pose, config);
    CHECK(glm::all(glm::lessThan(glm::abs(e.env0 - decoded), glm::dvec3(1e-9))), "纯色：各向同性的环境光等于这个颜色");
    CHECK(matNorm(e.env1) < 1e-9, "纯色：一阶项是 0");
    CHECK(std::abs(e.meanLum - light::luminance(decoded)) < 1e-12, "纯色：平均亮度对");
    CHECK(!e.hasSun && e.sunStrength == 0.0, "纯色：没有太阳");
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
    const light::Config config;
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, pose, config);

    // 独立的算法：全分辨率、按像素累加、glm::inverse 解法方程、同样的份额和夹取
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
    // 独立的解法：平均是 S0 / V0，斜率是 glm::inverse(Q)·(S1 − m·M)
    for (int ch = 0; ch < 3; ++ch) {
        const double a0 = std::max(s[ch][0] / a[0][0], 0.0);
        glm::dmat4 system(0.0);
        system[0][0] = 1.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                system[static_cast<size_t>(1 + j)][static_cast<size_t>(1 + i)] = a[static_cast<size_t>(1 + i)][static_cast<size_t>(1 + j)];
            }
        }
        const glm::dvec4 fit = glm::inverse(system) * glm::dvec4(0.0, s[ch][1] - a0 * a[0][1], s[ch][2] - a0 * a[0][2],
                                                                 s[ch][3] - a0 * a[0][3]);
        CHECK(std::abs(e.env0[ch] - a0) / a0 < 0.005, "渐变：各向同性的项对独立算的积分，0.5% 以内");
        for (int i = 0; i < 3; ++i) {
            const double want = std::clamp(fit[1 + i] * a[1 + i][1 + i] / (4.0 * kPi / 3.0), -a0, a0);
            const double got = e.env1[static_cast<size_t>(i)][ch];
            // 采样间隔是 3 像素，对接近 0 的分量（这里是沿 z 的 −2e-5）差到一成；所以绝对值上放宽到平均亮度的万分之一
            CHECK(std::abs(got - want) <= 0.01 * std::abs(want) + 1e-4 * a0,
                  "渐变：一阶项对独立算的积分，1% 以内（接近 0 的分量看绝对值）");
        }
    }
    CHECK(e.env1[0][0] > 0.0 && std::abs(e.env1[1][0]) < 1e-9, "渐变：右边亮，沿 x 轴的斜率朝 +x（相机坐标里 x 向右），沿 y 轴的是 0");
    CHECK(!e.hasSun, "渐变：没有亮斑");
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
    CHECK(e.hasSun, "亮斑：有太阳");
    CHECK(angleDeg(e.sunCentroid, want) < 1.0, "亮斑：太阳的方向和解析的差不到 1 度");
    CHECK(e.concentration > 0.9, "亮斑：集中度高");
    CHECK(e.sunStrength > 0.0, "亮斑：强度大于 0");
    std::printf("[量] 亮斑半径 %u 像素在 (%u, %u)：方向差 %.4f 度，集中度 %.4f，环境光的亮度 %.4f，太阳的强度 %.4f\n",
                radius, u0, v0, angleDeg(e.sunCentroid, want), e.concentration, e.meanLum, e.sunStrength);

    // 帧的位姿转 30 度（绕一个斜的轴）：方向跟着转
    const glm::dvec3 axis = glm::normalize(glm::dvec3(0.3, -0.5, 0.8));
    const glm::dmat3 pose = glm::mat3_cast(glm::angleAxis(glm::radians(30.0), axis));
    const light::Estimate turned = light::estimate(frame.rgba.data(), w, h, k, pose, config);
    CHECK(angleDeg(turned.sunCentroid, pose * want) < 1.0, "亮斑：帧的位姿转 30 度以后，方向差还是不到 1 度");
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
    CHECK(!later.hasSun && later.concentration == 0.0, "诊断的量是最新一张的");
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
    const light::Config config;
    const light::Estimate e = light::estimate(frame.rgba.data(), w, h, k, glm::dmat3(1.0), config);
    CHECK(e.hasSun, "阴天：有亮斑（顶上的亮带比平均亮度亮一倍以上）");
    CHECK(e.concentration < config.concLow, "阴天：集中度低");
    CHECK(e.sunStrength == 0.0, "阴天：太阳的强度是 0");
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

} // namespace

int main(void) {
    testSolidColour();
    testGradient();
    testSunSpot();
    testTemporal();
    testOvercast();
    testTiming();
    testWorker();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] lighting: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("[PASS] lighting: %d checks\n", g_checks);
    return 0;
}
