#pragma once

// 追尾相机（C17，提案第四版）：机体驱动、相机跟随。
//
// 相机不绑在机体上：位置是一个临界阻尼的弹簧，追着“机身后方 distance 米、上方 height 米”的目标点；航向一阶
// 滞后地跟机头的水平航向；俯仰跟着“看向机体的角度”相对起飞时的变化走一部分。没有滚转：引擎的相机没有滚转，
// 机体的滚转和俯仰只画在模型上。
//
// 飞行的世界系（x 前、y 左、z 上，米）以重置时的相机为原点：+x 是它出发时的朝向。重置时机体在相机的正前方
// distance 米、下方 height 米（restDronePosition），相机在原点、俯仰 0，换到引擎的基准（x 右、y 下、z 前，u）
// 里就是单位矩阵，和引擎每一轮第一块的位姿一致。
//
// 包线（引擎只接受每个隐帧 0.25 秒内平移模长不超过 1 u、转角不超过 11.25 度，也就是每秒 4 u、每秒 45 度）：
// 相机位置的速度钳在 maxSpeedU，偏航和俯仰合起来的角速度钳在 maxTurnDegPerSec，俯仰钳在 ±pitchLimitDeg。
// 钳到的步数各记一个数，给 HUD 和 CSV。cam::boundPose 还是最后一道。
//
// 一步里只有加减乘除和开方（三角函数只在拆航向和建矩阵时用），和机体一样可以逐位重放。

#include <cstdint>

#include <glm/glm.hpp>

#include "flight/FlightController.h"
#include "flight/Quadrotor.h"

namespace flight {

struct ChaseConfig {
    double metersPerU = 0.9;         // 场景的尺度（长城量到 0.90 到 0.92，巨石阵 0.58；别的场景没量过，占位）
    double distance = 2.2;           // 米，目标点在机身后方多远
    double height = 0.6;             // 米，目标点在机身上方多高
    double springOmega = 5.0;        // 弧度每秒，水平方向位置弹簧的自然频率（临界阻尼）；稳态滞后是 2v/ω
    double springOmegaZ = 7.0;       // 弧度每秒，竖直方向的；跟得紧一点，机体爬升和下降时不出画面
    double yawTau = 0.12;            // 秒，航向跟踪的时间常数；每秒 45 度时稳态落后 5.4 度
    double pitchTau = 0.15;          // 秒，俯仰跟踪的时间常数
    double pitchGain = 0.8;          // 看向机体的角度变化了多少，俯仰跟几分之几
    double maxSpeedU = 4.0;          // u 每秒，引擎的平移上限
    double maxTurnDegPerSec = 45.0;  // 度每秒，引擎的转向上限（偏航和俯仰合起来）
    double pitchLimitDeg = 45.0;     // 度，和步行相机一样
};

// 飞行的世界系（x 前、y 左、z 上，米）→ 引擎的基准（x 右、y 下、z 前，u）。方向不缩放，位置按米每 u 缩放。
glm::dvec3 toEngineDir(const glm::dvec3& v);
glm::dvec3 toEnginePos(const glm::dvec3& p, double metersPerU);

class ChaseCamera {
public:
    explicit ChaseCamera(const ChaseConfig& config = {});

    // 机体重新起飞时的位置：相机在原点、朝 +x 时机体的重心。
    glm::dvec3 restDronePosition(void) const;

    // 归位：相机到原点、俯仰 0，航向取机体此刻的航向；速度、计数清零。俯仰的参考角取此刻看向机体的角度。
    // 调用以前先把机体放回 restDronePosition、放平，这样位姿就是单位矩阵。
    void reset(const State& drone);

    // 走一步（dt 秒），返回引擎基准里的相机到世界的变换。
    glm::dmat4 update(const State& drone, double dt);

    const ChaseConfig& config(void) const { return m_config; }
    const glm::dmat4& poseEngine(void) const { return m_pose; }
    glm::dvec3 position(void) const { return m_pos; }
    glm::dvec3 velocity(void) const { return m_vel; }
    // 引擎的约定：偏航右转为正，俯仰向下看为正。
    double yawDeg(void) const { return -glm::degrees(m_yawRad); }
    double pitchDeg(void) const { return m_pitchDeg; }
    double speedMps(void) const { return glm::length(m_vel); }
    // 相机离它的目标点多远（米）：稳态飞行时就是它落后机体的距离减去 distance。
    double lagMeters(void) const { return m_lag; }
    uint64_t speedClamps(void) const { return m_speedClamps; }
    uint64_t turnClamps(void) const { return m_turnClamps; }

private:
    glm::dvec3 targetOf(const State& drone) const;
    glm::dmat4 buildPose(void) const;

    ChaseConfig m_config;
    glm::dvec3 m_pos{ 0.0 };
    glm::dvec3 m_vel{ 0.0 };
    double m_yawRad = 0.0;            // 世界系里的航向，+x 起算、左转为正
    double m_pitchDeg = 0.0;
    double m_pitchRefDeg = 0.0;       // 起飞时看向机体的角度
    glm::dmat4 m_pose{ 1.0 };
    double m_lag = 0.0;
    uint64_t m_speedClamps = 0;
    uint64_t m_turnClamps = 0;
};

} // namespace flight
