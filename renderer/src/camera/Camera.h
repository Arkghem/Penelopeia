#pragma once

// 客户端相机：按键和鼠标位移 -> 相机轨迹；再从轨迹上切出每个 chunk 的 4 个相对位姿。
//
// 坐标和引擎的位姿在同一套约定里（lingbot/play/control.py 的 CameraMotionPlanner，模型就是按它
// 训练的）：OpenCV 轴，x 右、y 下、z 前；位姿是 c2w；一个相对位姿是“新相机到旧相机”的变换，
// 平移是 (strafe, −vertical, forward)，全速是 1；每个隐帧 0.25 秒，最多转 11.25°。
//
// 朝向比引擎多一条约束：永远没有滚转。引擎把每一步右乘在相机自身上（c2w_new = c2w_old @ delta），
// 用它自己的规划器算，先俯视 45° 再转 90°，视线回到水平而地平线歪 45°；再转 90°，视线变成仰视
// 45°、朝后。偏航成了绕着斜轴转一圈。这里偏航绕世界的竖直轴，俯仰绕相机自己的横轴。只在俯仰着
// 转向时两者有差别，那时发给引擎的相对位姿带一点滚转分量，和真实云台摇出来的运动一样。引擎那条
// 单步公式原样留在 deltaFromAxes 里。
//
// 纯数学：不开窗口，不用 GPU，时间由调用方给。

#include <array>
#include <cstdint>
#include <deque>
#include <optional>

#include <glm/glm.hpp>

#include "Clock.h"
#include "net/Wire.h"

namespace cam {

constexpr int kSlots = 4;                               // 一个 chunk 的隐帧数
constexpr double kSlotSeconds = 0.25;                   // 引擎：TEMPORAL_STRIDE / FPS
constexpr double kDegPerSecond = 45.0;                  // 引擎：轴为 1 时的转速
constexpr double kSlotMaxDeg = kDegPerSecond * kSlotSeconds;   // 11.25
constexpr double kWalkScale = 0.5;                      // 引擎：WALK_SCALE
constexpr double kMousePixelsPerFullRate = 1200.0;      // 引擎：每秒这么多像素等于全速转向

// 六个轴，就是 ACK 里那六个，每个在 −1 到 1 之间
struct Axes {
    double forward = 0.0;
    double strafe = 0.0;
    double vertical = 0.0;
    double pitch = 0.0;
    double yaw = 0.0;
    double roll = 0.0;
};

// 绝对朝向：yaw 绕世界的 +y（向下），正值转向 +x，也就是向右；pitch 绕相机自己的 +x，正值转向 +y，向下
struct Look {
    double yawDeg = 0.0;
    double pitchDeg = 0.0;
};

struct Config {
    double mouseDegPerPixel = kDegPerSecond / kMousePixelsPerFullRate;   // 0.0375，引擎自己的映射
    double maxDegPerSecond = kDegPerSecond;     // 模型的上限。客户端不比引擎转得快，引擎才跟得上
    double keyDegPerSecond = kDegPerSecond;     // 方向键
    double pitchLimitDeg = 45.0;
    double settleSeconds = 0.25;                 // 平移的弹簧到 98% 用的时间
    double walkScale = kWalkScale;               // 不按 Shift
    double runScale = 1.0;                       // 按 Shift
};

// 引擎规划器的单步公式（CameraMotionPlanner.plan_chunk，normalize=False，time_scale=1），
// 只是把 0.25 秒换成了任意的 seconds：旋转随时间缩放，平移也是。
glm::dmat4 deltaFromAxes(const Axes& axes, double seconds);

class ClientCamera {
public:
    explicit ClientCamera(const Config& config = {});

    // 一拍。keys 是 wire::keys 的位；dx、dy 是这一拍里鼠标移动的像素数。
    void update(int64_t nowNs, uint16_t keys, float dx, float dy);

    // 一拍，位姿由外面给（C17 的追尾相机）。历史照记，闭环窗口和重投影从这里取，和步行的相机走同一条路；
    // 朝向拆成 yaw、pitch 给 HUD 和 CSV。c2w 要是没有滚转的，否则拆出来的朝向不准。
    void drive(int64_t nowNs, const glm::dmat4& c2w);

    // 回到锚点位姿（一轮生成从这里开始），历史也从这一刻重新开始。
    // rollout 是新一轮的编号，和 EngineTrack 的数法一样。它和相机现在所在的基准不同时，归零前的
    // 位姿记下来：poseInBase 靠它把相机换算回之前各轮的基准里。
    void reset(int64_t nowNs, uint32_t rollout = 0);

    // 此刻的相机在第 rollout 轮的基准里的位姿。一轮生成的第一个 chunk 的 ACK 比画面回到首帧早
    // 一秒多，这期间上屏的还是上一轮的帧；拿相机和那种帧比，要先换回上一轮的基准。
    glm::dmat4 poseInBase(uint32_t rollout) const;

    uint32_t rollout(void) const { return m_rollout; }

    glm::dmat4 pose(void) const { return m_pose; }        // 此刻的 c2w
    glm::dvec3 position(void) const { return glm::dvec3(m_pose[3]); }
    Look look(void) const { return Look{ m_yawDeg, m_pitchDeg }; }

    // 此刻按键和鼠标给出的指令，平滑过，单位同引擎。给 HUD 和 CSV 看。
    Axes axes(void) const;

    const Config& config(void) const { return m_config; }

    // 历史里最早的样本的时刻；还没有样本时返回 0。
    int64_t historyStartNs(void) const { return m_history.empty() ? 0 : m_history.front().tNs; }

    // 下一个 chunk 的 4 个相对位姿：相机从 sinceNs 到 nowNs 这一段的轨迹，按时间四等分，每一段
    // 首尾两点之间的相对变换，再按引擎的界限制过（最多转 11.25°，平移的模长最多 1）。
    // startPose 非空时进入闭环模式：以引擎上一个已确认的终点位姿（EngineTrack::latestPose）为起点
    // 追赶客户端轨迹，前一个 chunk 被限幅丢掉的转角、平移和俯仰转向带出的滚转会在后续 chunk 自动追回。
    // 历史不够长就只取有的那一段；无 startPose 且 sinceNs 不早于 nowNs 时 4 个都是单位矩阵。
    std::array<glm::dmat4, kSlots> windowPoses(int64_t sinceNs, int64_t nowNs,
                                               const std::optional<glm::dmat4>& startPose = std::nullopt) const;

private:
    struct Sample {
        int64_t tNs;
        glm::dmat4 pose;
    };

    struct Base {
        uint32_t rollout;          // 进入的是第几轮
        glm::dmat4 poseBefore;     // 进入之前相机的位姿，在上一轮的基准里
    };

    static constexpr size_t kMaxSamples = 4096;
    static constexpr size_t kMaxBases = 8;
    static constexpr int64_t kHistoryNs = 8 * kNsPerSecond;

    void step(int64_t nowNs, double dt, uint16_t keys, float dx, float dy);
    void record(int64_t nowNs);      // 把此刻的位姿记进历史，太老的丢掉

    Config m_config;
    glm::dmat4 m_pose{ 1.0 };                         // 旋转在左上 3×3，位置在第四列
    double m_yawDeg = 0.0;
    double m_pitchDeg = 0.0;
    glm::dvec3 m_springX{ 0.0 };                      // 平移三个轴：当前值
    glm::dvec3 m_springV{ 0.0 };                      // 和它的速度
    glm::dvec2 m_turnRate{ 0.0 };                     // 每秒多少度：yaw、pitch，给 axes() 用
    uint32_t m_rollout = 0;                          // 相机现在在第几轮的基准里
    std::deque<Base> m_bases;
    int64_t m_lastNs = 0;
    bool m_started = false;
    std::deque<Sample> m_history;
};

// 按引擎的界限制一个相对位姿：旋转最多转 maxDeg，平移的模长最多 1。
glm::dmat4 boundPose(const glm::dmat4& relative, double maxDeg = kSlotMaxDeg);

// 一个 c2w 旋转的朝向。只有没有滚转的旋转才和 (yaw, pitch) 一一对应，这里的相机都是。
Look lookOf(const glm::dmat4& c2w);

// 两个位姿之间的插值：旋转在 SO(3) 上按四元数球面线性插值（slerp，走短弧），位置线性插值；
// t ≤ 0 给回 a、t ≥ 1 给回 b（逐位相同）。支持带滚转的引擎位姿，不会在 t = 1 处丢滚转跳变。
glm::dmat4 blendPoses(const glm::dmat4& a, const glm::dmat4& b, double t);

// 两个 c2w 之间的转角（度）：a⁻¹·b 的旋转部分转了多少。
double rotationBetweenDeg(const glm::dmat4& a, const glm::dmat4& b);

// 一个旋转矩阵的转角（度）。矩阵可以带一点噪声（float32 的位姿乘出来的，矩阵元差 10⁻⁷），量出来还是准的。
double rotationDeg(const glm::dmat3& rotation);

// 行主序的 16 个数，协议里位姿的排法。
void toRowMajor(const glm::dmat4& pose, float out[16]);

} // namespace cam
