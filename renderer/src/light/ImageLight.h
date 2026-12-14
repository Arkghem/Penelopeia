#pragma once

// 从画面解算光照（C19）：每上一张新的神经帧，从这一帧解码出来的像素里算出环境光和太阳，无人机的 PBR 按它着色。
// 纯数学，不开窗口、不用 GPU，所以能在 CPU 上对着解析解测试。
//
// 在 CPU 上算、不用 GPU 归约：帧的像素本来就在 CPU 上等着上传，约 4 万个采样点不到 1 毫秒（16 Hz 下占一个核的
// 2% 以内），省掉片元通道的归约和 GPU 到 CPU 的读回。采样间隔按样本数的目标定。
//
// 算法（docs/sessions/C19-画面解算光照.md）：
//   - 每个采样点的方向 d = normalize((u−cx)/fx, (v−cy)/fy, 1)，在帧的相机坐标里；按这一帧自己的位姿转到基准里
//     （无人机也在这个坐标里画）。立体角元 dω = 1/(fx·fy·(x²+y²+1)^1.5)，像素是等面积的。
//   - 环境光是全球上的一阶模型 L(ω) ≈ m + b·ω。各向同性的那一项 env0 = m 是采样到的平均辐亮度；一阶项是减掉平均
//     以后亮度随方向的斜率，Q·b = ∫ (L − m) d dω（3×3 的法方程，三个通道共用一个矩阵）。常数和斜率不放在一起拟合：
//     视场里 d_z 总在 0.74 到 1 之间，两列几乎成正比，解不出来。env1 的每个分量乘上“沿这个轴看到的份额”
//     ∫_看到 d_i² dω ÷ (4π/3)，没看到的部分不过意外推。份额在帧的相机坐标里算（看到的范围在相机坐标里是不变的，
//     相机转到哪都一样），算完再换到基准里：env1_基 = env1_相机·Rᵀ。
//     两项都已经除过 π：漫反射面法线 n 的亮度是 反照率 × max(env0 + env1·n, 0)，env1 是 3×3 的（列是轴，行是颜色通道）。
//   - 太阳：亮度（Rec. 709）超过“平均亮度的 knee 倍”的采样点是亮斑，按超出的亮度加权取方向的质心。集中度看亮斑在方向上
//     铺得多开：质心周围 1 − cos 的加权平均（spread）对 spreadRef 的比，一个点是 1、铺到 spreadRef 以上是 0。不用质心的
//     模长：视场只有 90° × 60°，里面的方向都挤在一个锥里，质心的模长分不出点光源和铺开的亮带。
//     强度 = 环境光的亮度 × contrastGain ×（亮斑的平均亮度比整幅的高出几倍）× 集中度的门。
//   - 时间上指数平滑：advance() 每个新神经帧调用一次。平滑的是没有归一的质心向量，太阳转出画面时方向保持、强度衰减。
//
// 和片元着色器（render/Drone.cpp）一致的是 drone::Light 的五个量；CPU 版的着色是 drone::shade。改这里的环境光公式
// 要改那边。
//
// 在渲染器里解算放在一条工作线程上（下面的 Worker）：主循环每拍大部分时间在睡，系统把它排在能效核上，在它上面
// 算 832×464 要 1.5 到 3 毫秒（紧的循环里 0.44 毫秒，12 月 14 日夜里），所以不占节拍。

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <glm/glm.hpp>

#include "camera/Reproject.h"

namespace light {

struct Estimate {
    // 环境光，线性的辐亮度，基准的坐标里：法线 n 的环境光是 max(env0 + env1·n, 0)；
    // env1 的第 i 列是沿基准里第 i 个轴的斜率（三个颜色通道）；帧的位姿是 R 时 env1_基 = env1_相机·Rᵀ
    glm::dvec3 env0{ 0.0 };
    glm::dmat3 env1{ 0.0 };
    // 太阳：没有归一的质心向量、强度、颜色（亮度的归一色，没有亮斑时是上一回的）
    glm::dvec3 sunCentroid{ 0.0 };
    double sunStrength = 0.0;
    glm::dvec3 sunColour{ 1.0 };
    // 诊断
    double meanLum = 0.0;         // 整幅的平均亮度（平滑的是这一个）
    double concentration = 0.0;   // 这一张的亮斑的集中度（没有亮斑是 0）
    bool hasSun = false;          // 这一张有没有亮斑
    int64_t nanoseconds = 0;      // 这一次解算用了多久
};

struct Config {
    int samples = 40000;          // 采样点的目标数，采样间隔按它定
    double sunKnee = 2.0;         // 亮斑：亮度超过平均亮度的这么多倍
    double contrastGain = 1.5;    // 太阳的强度 = 环境光的亮度 × 它 × 亮斑比整幅亮出的倍数 × 门
    double concLow = 0.35;        // 集中度的门：以下没有太阳
    double concHigh = 0.70;       // 以上满强度
    double spreadRef = 0.05;      // 集中度的尺子：质心周围 1 − cos 的加权平均到了它就是 0（约 18 度的均方半径）
    double minMeanLum = 1e-3;     // 整幅的平均亮度不到它时没有太阳（画面是黑的）
    double tau = 0.5;             // 平滑的时间常数，秒
};

// sRGB 的码值（0 到 255）换成线性的辐亮度
double srgbToLinear(uint8_t code);

// 一帧的原始估计，没有平滑。rgba 是解码以后的 8 位 sRGB，w×h，按内参 k（流的像素）；frameToBase 是帧的相机坐标到
// 基准的旋转（OpenCV：x 右、y 下、z 前）。
Estimate estimate(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                  const glm::dmat3& frameToBase, const Config& config);

// 当前（已经平滑的）估计朝新的一张靠 dt 秒。current 还没有过估计时（meanLum 是 0 且没有强度）直接取 raw。
Estimate advance(const Estimate& current, const Estimate& raw, double dt, const Config& config);

// 亮度（Rec. 709）
double luminance(const glm::dvec3& linear);

// 带着状态的估计器：每个新神经帧调一次 push()，拿到的是平滑以后的估计。
class Estimator {
public:
    explicit Estimator(const Config& config) : m_config(config) {}

    // 新的一张神经帧上屏了。nowNs 是单调的时钟，两次 push 之间隔多久就是平滑用的 dt。frameToBase 是这一帧的位姿。
    const Estimate& push(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                         const glm::dmat3& frameToBase, int64_t nowNs);
    // 回到什么都没有（重新连上、会话重开）
    void reset() { m_started = false; m_current = Estimate{}; }
    const Estimate& current() const { return m_current; }
    void setConfig(const Config& config) { m_config = config; }

private:
    Config m_config;
    Estimate m_current;
    bool m_started = false;
    int64_t m_lastNs = 0;
};

// 在一条工作线程上解算的估计器。主循环每上一张新的神经帧调一次 submit() 就走（像素的所有权交过来，解算完丢掉）；
// current() 随时取最近一次解算完的、已经平滑的估计，一张都没解算完时是空的。所以某一张上屏以后的头一两拍用的还是
// 上一张的光，差不到一次解算的时间。
// 排队的不超过两张：工作线程追不上时丢掉最旧的，新的那张永远算。
// generation 是这一帧所属的那一轮（EngineTrack::rolloutOf）。换了说明基准换了（按 R、引擎重开一轮）：估计从这一张
// 重新开始，不在两套坐标之间过渡。
class Worker {
public:
    explicit Worker(const Config& config);
    ~Worker();
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // rgba 是解码以后的 8 位 sRGB，w×h，按内参 k（流的像素）；frameToBase、atNs 同 Estimator::push
    void submit(std::vector<uint8_t>&& rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                const glm::dmat3& frameToBase, int64_t atNs, uint32_t generation);

    std::optional<Estimate> current() const;
    // 等到交进来的都解算完（或者丢掉）。析构和测试用
    void drain();
    uint64_t solved() const;        // 解算完的张数
    uint64_t dropped() const;       // 排队里被新的顶掉的张数

private:
    struct Task {
        std::vector<uint8_t> rgba;
        uint32_t w = 0;
        uint32_t h = 0;
        cam::Intrinsics k;
        glm::dmat3 frameToBase{ 1.0 };
        int64_t atNs = 0;
        uint32_t generation = 0;
    };

    void run();

    Config m_config;
    std::thread m_thread;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::deque<Task> m_queue;           // 还没开始算的
    std::optional<Estimate> m_current;
    uint64_t m_pending = 0;             // 交进来了、还没算完也没丢的（排队里的加上正在算的那一张）
    uint64_t m_solved = 0;
    uint64_t m_dropped = 0;
    bool m_stopping = false;
};

} // namespace light
