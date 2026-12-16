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
//   - 环境光是全球上的一阶模型 E(n)/π ≈ env0 + env1·n。左右、前后两个轴：辐亮度场 m + b·ω 时法线 n 的辐照度除以 π 是
//     m + (2/3)·b·n，一阶的矩 a = ∫ L d dω = (4π/3)·b，所以是 m + a·n/(2π)。a 只算得到视场里的那一片
//     ∫_看到 (L − m) d dω，没看到的按平均的辐亮度 m 补上（补的对矩没有贡献）。每个分量夹到 ±m，模型不落到 0 以下。
//     竖直的那个轴不用矩：视场只有 90° × 60°，矩看不到天顶和天底，而室外的画面里天空和地面各是均匀的一片，上下的差
//     主要就在那两处，只看视场会小一个数量级（12 月 15 日试跑湖的回放：一阶项只有环境光的 4% 到 8%）。
//     所以把视场里地平线上（相机坐标里 d_y < 0）、下两半各自的平均辐亮度记成 L上、L下，当成两个均匀的半球：
//     env0 = (L上 + L下)/2，env1 的竖直分量 = (L上 − L下)/2，法线朝上的面正好得 L上、朝下得 L下。两半里有一半占不到
//     视场的 minZoneShare 时（只看得见天、或者只看得见地）退回矩。
//     （12 月 15 日改过两次：起先三个轴都是拟合的斜率乘 Q_ii ÷ (4π/3)，等于矩的 1/(4π/3)，和矩除以 2π 差 1.5 倍。）
//     都在帧的相机坐标里算（看到的范围在相机坐标里是不变的），算完再换到基准里：env1_基 = env1_相机·Rᵀ。
//     两项都是辐照度除过 π 的：漫反射面法线 n 的亮度是 反照率 × max(env0 + env1·n, 0)，env1 是 3×3 的（列是轴，行是颜色通道）。
//   - 方向光（太阳）。方向是给定的，不从画面里来：--sun 给的，没有就是默认的方向（Config::fallbackDirection，基准里固定）。
//     画面给的是强度和颜色：强度（辐照度，着色器里对它除 π）至少是 π × 环境光的亮度 × contrastGain × fallbackContrast，
//     画面里有集中的亮斑时更强：π × 环境光的亮度 × contrastGain ×（亮斑的平均亮度比整幅的高出几倍）× 集中度的门，颜色取亮斑的。
//     亮斑：亮度（Rec. 709）超过“平均亮度的 knee 倍”的采样点，按超出的亮度加权取方向的质心；集中度看亮斑在方向上铺得多开：
//     质心周围 1 − cos 的加权平均（spread）对 spreadRef 的比，一个点是 1、铺到 spreadRef 以上是 0（不用质心的模长：视场只有
//     90° × 60°，里面的方向都挤在一个锥里，分不出点光源和铺开的亮带）。亮斑的方向只留作诊断（Estimate::spotDirection）。
//     （12 月 15 日试跑湖的回放改的：起先方向取亮斑的质心、没有亮斑时强度归零，可湖是晴天、太阳不在画面里，30 秒里开头 1 秒以后方向光的强度不到开头
//     十分之一的神经帧占 89%；改成没有亮斑时退到默认的方向，亮斑来去时方向又在两处之间摆，悬停那一段一秒内 86 度。画面里推不出
//     太阳的方向，反光和白色的小东西都会被当成亮斑。这一条和批准的计划不一样，要本人定。）
//     --sun 的强度给了就用它（0 是关掉方向光）；fallbackContrast 是 0 时没有亮斑就没有方向光。
//   - 时间上指数平滑：advance() 每个新神经帧调用一次，平滑的是没有归一的“方向 × 强度”（方向不变，所以就是强度）。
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
#include "light/SpecCube.h"

namespace light {

struct Estimate {
    // 环境光，线性的辐亮度，基准的坐标里：法线 n 的环境光是 max(env0 + env1·n, 0)；
    // env1 的第 i 列是沿基准里第 i 个轴的斜率（三个颜色通道）；帧的位姿是 R 时 env1_基 = env1_相机·Rᵀ
    glm::dvec3 env0{ 0.0 };
    glm::dmat3 env1{ 0.0 };
    // 方向光：没有归一的“方向 × 强度”、强度（辐照度）、颜色（有集中的亮斑时是亮斑的，否则是白的）
    glm::dvec3 sunCentroid{ 0.0 };
    double sunStrength = 0.0;
    glm::dvec3 sunColour{ 1.0 };
    bool hasSun = false;          // 有方向光（强度大于 0）
    // 诊断
    double meanLum = 0.0;         // 整幅的平均亮度（平滑的是这一个）
    bool hasSpot = false;         // 这一张里有没有亮斑（亮度超过膝点的采样点）
    double concentration = 0.0;   // 这一张的亮斑的集中度（没有亮斑是 0）
    glm::dvec3 spotDirection{ 0.0 };   // 亮斑的质心的方向（基准的坐标里，已归一）；没有亮斑是 0。不参与着色
    int64_t nanoseconds = 0;      // 这一次解算用了多久
};

struct Config {
    int samples = 40000;          // 采样点的目标数，采样间隔按它定
    double sunKnee = 2.0;         // 亮斑：亮度超过平均亮度的这么多倍
    double contrastGain = 1.5;    // 太阳的强度 = 环境光的亮度 × 它 × 亮斑比整幅亮出的倍数 × 门
    double concLow = 0.35;        // 集中度的门：以下没有太阳
    double concHigh = 0.70;       // 以上满强度
    double spreadRef = 0.05;      // 集中度的尺子：质心周围 1 − cos 的加权平均到了它就是 0（约 18 度的均方半径）
    double minZoneShare = 0.02;   // 地平线上、下两半各要占到的立体角的份额，不到就退回矩
    double minMeanLum = 1e-3;     // 整幅的平均亮度不到它时没有方向光（画面是黑的）
    double tau = 0.5;             // 平滑的时间常数，秒

    // 方向光的下限：没有集中的亮斑时强度 = π × 环境光的亮度 × contrastGain × fallbackContrast。是 0 就没有下限
    // （没有亮斑就没有方向光，计划里原先写的“阴天时强度归零”）
    double fallbackContrast = 0.8;
    glm::dvec3 fallbackDirection{ -0.5, -0.55, -0.67 };   // 基准的坐标里指向太阳的方向（和 C18 的占位光起飞时的相同），用的时候归一

    // --sun：手动给。方向给了就用它；强度给了就用它（0 是关掉方向光）
    bool manualDirection = false;
    glm::dvec3 manualSunDirection{ 0.0, 0.0, 1.0 };
    bool manualStrength = false;
    double manualSunStrength = 0.0;
};

// sRGB 的码值（0 到 255）换成线性的辐亮度
double srgbToLinear(uint8_t code);

// 一帧的原始估计，没有平滑。rgba 是解码以后的 8 位 sRGB，w×h，按内参 k（流的像素）；frameToBase 是帧的相机坐标到
// 基准的旋转（OpenCV：x 右、y 下、z 前）。
Estimate estimate(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
                  const glm::dmat3& frameToBase, const Config& config);

// 当前（已经平滑的）估计朝新的一张靠 dt 秒。current 还没有过估计时（meanLum 是 0 且没有强度）直接取 raw。
Estimate advance(const Estimate& current, const Estimate& raw, double dt, const Config& config);

// 现场调的倍率（12 月 16 日）：环境光（env0 和 env1 一起）和太阳的强度各乘一个系数，1 是解算的原值、0 是
// 全关（消融用）。只乘在输出上，不进平滑的状态；方向、颜色和诊断的量不动。窗口里按 Z/X 调环境光、C/V 调方向光
Estimate scaled(const Estimate& e, double ambient, double sun);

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

    // 镜面环境光（C22）的立方图：每解算一张就画一次（和估计用同一批像素、同一个一阶模型补没看到的）。
    // cubeGeneration() 变了才有新内容，cube() 把整个立方图拷一份（约 0.4 MB，别每拍都拷）。
    // 换基准（submit 的 generation 变）时覆盖的记录清掉重来
    uint64_t cubeGeneration(void) const;
    SpecCube cube(void) const;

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
    SpecCube m_cubeWork;                // 工作线程自己画的那份（不用锁；画完才发布）
    std::optional<Estimate> m_current;
    uint64_t m_pending = 0;             // 交进来了、还没算完也没丢的（排队里的加上正在算的那一张）
    uint64_t m_solved = 0;
    uint64_t m_dropped = 0;
    SpecCube m_cube;                    // 发布出来的（m_mutex 保护）
    uint64_t m_cubeGeneration = 0;
    bool m_stopping = false;
};

} // namespace light
