#pragma once

// 飞行的外壳（C17）：机体、飞控、风和追尾相机装在一起，按定步长推进。渲染器每拍调一次 advance()。
//
// 一次起飞（reset）：机体悬停在追尾相机的前下方（ChaseCamera::restDronePosition），电机已经在悬停转速上、电池
// 满电；相机在原点、朝 +x、俯仰 0。渲染器每收到一个 FIRST（引擎重开一轮）或玩家按 R 就重新起飞。
// 地面在悬停高度下方 kGroundBelow 米：z = groundZ。

#include <cstdint>

#include <glm/glm.hpp>

#include "flight/ChaseCamera.h"
#include "flight/FlightController.h"
#include "flight/Quadrotor.h"
#include "flight/Wind.h"

namespace flight {

struct FlightConfig {
    double metersPerU = 0.9;          // 场景的尺度
    double maxTiltDeg = 35.0;         // 机体的最大倾角，也是飞控角度模式的上限
    double topSpeedFraction = 0.9;    // 极速是相机上限的几成（地速，顺风满杆时也不超过）
    Mode mode = Mode::Angle;
    ControllerConfig controller;      // maxTiltDeg 由这里的 maxTiltDeg 定
    ChaseConfig chase;                // metersPerU 由这里的 metersPerU 定
    WindConfig wind;

    // 极速（空速，米每秒）：相机上限乘比例，扣掉风的最大模长。
    double topSpeedMps(void) const {
        return topSpeedFraction * chase.maxSpeedU * metersPerU - (wind.steadyMps + wind.gustMps);
    }
};

// 给 HUD 和 CSV 的读数。
struct Telemetry {
    double timeS = 0.0;              // 从起飞起的物理时间，秒。它是确定的：包线的账按它算，不按提交时刻
    glm::dvec3 position{ 0.0 };      // 世界系，米
    glm::dvec3 velocity{ 0.0 };      // 世界系，米每秒
    double groundSpeed = 0.0;        // 米每秒
    double airspeed = 0.0;           // 米每秒
    double verticalSpeed = 0.0;      // 米每秒，向上为正
    double headingDeg = 0.0;         // 机头的航向，世界系从 +x 起算、左转为正
    double rollDeg = 0.0;            // 右压为正
    double pitchDeg = 0.0;           // 机头下压为正
    double tiltDeg = 0.0;            // 合起来的倾角
    double altitudeM = 0.0;          // 离地，米
    bool onGround = false;
    double throttle = 0.0;           // 上一步四个电机平均的推力比例
    double motorMin = 0.0;           // 上一步四个电机推力比例的最小、最大
    double motorMax = 0.0;
    double hoverThrottle = 0.0;      // 此刻悬停要的推力比例
    double volts = 0.0;
    double amps = 0.0;
    double battery = 1.0;            // 剩下的电量，0 到 1
    glm::dvec3 wind{ 0.0 };          // 世界系，米每秒
    double cameraLagM = 0.0;         // 相机离它的目标点多远
    double cameraSpeedU = 0.0;       // u 每秒
    uint64_t cameraSpeedClamps = 0;
    uint64_t cameraTurnClamps = 0;
};

class FlightSim {
public:
    explicit FlightSim(const FlightConfig& config = {});

    // 重新起飞。
    void reset(void);
    // 推进到 nowNs。物理按 kStepSeconds 走，余数留到下一拍；一拍最多补 0.25 秒，机器卡住的时候飞行不快进。
    // 第一次调用只记时刻。
    void advance(int64_t nowNs, const Sticks& sticks);

    void setMode(Mode mode) { m_controller.setMode(mode); m_config.mode = mode; }
    void setWindEnabled(bool enabled) { m_wind.setEnabled(enabled); }
    // 换尺度要重新按包线定阻力，所以是整个重建，也就是重新起飞。
    void setMetersPerU(double metersPerU);

    // 按配置定机体的参数：阻力按包线，地面在悬停高度下方。给测试和 HUD 用。
    static Params paramsFor(const FlightConfig& config);

    const Quadrotor& drone(void) const { return m_drone; }
    const FlightController& controller(void) const { return m_controller; }
    const ChaseCamera& camera(void) const { return m_camera; }
    const WindField& wind(void) const { return m_wind; }
    const FlightConfig& config(void) const { return m_config; }
    // 从起飞起过了多少秒（物理时间）。
    double timeSeconds(void) const { return m_time; }
    const std::array<double, 4>& lastCommands(void) const { return m_commands; }
    Telemetry telemetry(void) const;

private:
    static FlightConfig normalized(const FlightConfig& config);
    void stepOnce(const Sticks& sticks);

    FlightConfig m_config;
    Quadrotor m_drone;
    FlightController m_controller;
    ChaseCamera m_camera;
    WindField m_wind;
    std::array<double, 4> m_commands{ 0.0, 0.0, 0.0, 0.0 };
    int64_t m_lastNs = 0;
    int64_t m_accumNs = 0;
    double m_time = 0.0;
    bool m_started = false;
};

} // namespace flight
