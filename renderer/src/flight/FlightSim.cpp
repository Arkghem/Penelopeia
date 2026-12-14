#include "flight/FlightSim.h"

#include <algorithm>
#include <cmath>

namespace flight {

namespace {

constexpr int64_t kStepNs = 1000000;             // kStepSeconds
constexpr int64_t kMaxCatchUpNs = 250 * kStepNs;  // 一拍最多补 0.25 秒

} // namespace

FlightConfig FlightSim::normalized(const FlightConfig& config) {
    FlightConfig c = config;
    // 顶层的两项是准的，子配置里的跟它走。
    c.controller.maxTiltDeg = c.maxTiltDeg;
    c.chase.metersPerU = c.metersPerU;
    return c;
}

Params FlightSim::paramsFor(const FlightConfig& config) {
    Params params = Params::forEnvelope(config.topSpeedMps(), glm::radians(config.maxTiltDeg));
    params.groundZ = -config.chase.height - kGroundBelow;
    return params;
}

FlightSim::FlightSim(const FlightConfig& config)
    : m_config(normalized(config)), m_drone(paramsFor(m_config)),
      m_controller(m_config.controller, m_config.mode), m_camera(m_config.chase), m_wind(m_config.wind) {
    reset();
}

void FlightSim::setMetersPerU(double metersPerU) {
    // 尺度进了阻力的拟合和相机的换算，所以整个重建（也就是重新起飞）。
    FlightConfig config = m_config;
    config.metersPerU = std::max(metersPerU, 0.05);
    *this = FlightSim(config);
}

void FlightSim::reset(void) {
    m_drone.reset();
    m_drone.state().position = m_camera.restDronePosition();
    m_controller.reset();
    m_camera.reset(m_drone.state());
    m_commands.fill(m_drone.hoverThrottle());
    m_accumNs = 0;
    m_time = 0.0;
    m_started = false;
}

void FlightSim::stepOnce(const Sticks& sticks) {
    m_commands = m_controller.command(m_drone, sticks);
    m_drone.step(m_commands, m_wind.sample(m_time));
    m_time += kStepSeconds;
    m_camera.update(m_drone.state(), kStepSeconds);
}

void FlightSim::advance(int64_t nowNs, const Sticks& sticks) {
    if (!m_started) {
        m_started = true;
        m_lastNs = nowNs;
        return;
    }
    m_accumNs += std::max<int64_t>(nowNs - m_lastNs, 0);
    m_lastNs = nowNs;
    m_accumNs = std::min(m_accumNs, kMaxCatchUpNs);
    while (m_accumNs >= kStepNs) {
        stepOnce(sticks);
        m_accumNs -= kStepNs;
    }
}

Telemetry FlightSim::telemetry(void) const {
    const State& s = m_drone.state();
    const EulerAngles e = eulerOf(s.attitude);
    Telemetry t;
    t.timeS = m_time;
    t.position = s.position;
    t.velocity = s.velocity;
    t.groundSpeed = std::hypot(s.velocity.x, s.velocity.y);
    t.airspeed = glm::length(m_drone.bodyAirspeed(m_wind.sample(m_time)));
    t.verticalSpeed = s.velocity.z;
    t.headingDeg = glm::degrees(e.yaw);
    t.rollDeg = glm::degrees(e.roll);
    t.pitchDeg = glm::degrees(e.pitch);
    // 机体 z 轴和世界 z 轴的夹角。
    const glm::dvec3 up = s.attitude * glm::dvec3(0.0, 0.0, 1.0);
    t.tiltDeg = glm::degrees(std::acos(std::clamp(up.z, -1.0, 1.0)));
    t.altitudeM = s.position.z - m_drone.params().groundZ;
    t.onGround = t.altitudeM <= 1e-9;
    t.throttle = (m_commands[0] + m_commands[1] + m_commands[2] + m_commands[3]) / 4.0;
    t.motorMin = *std::min_element(m_commands.begin(), m_commands.end());
    t.motorMax = *std::max_element(m_commands.begin(), m_commands.end());
    t.hoverThrottle = m_drone.hoverThrottle();
    t.volts = m_drone.volts();
    t.amps = m_drone.amps();
    t.battery = m_drone.params().capacityAh > 0.0 ? s.batteryAh / m_drone.params().capacityAh : 0.0;
    t.wind = m_wind.sample(m_time);
    t.cameraLagM = m_camera.lagMeters();
    t.cameraSpeedU = m_camera.speedMps() / m_camera.config().metersPerU;
    t.cameraSpeedClamps = m_camera.speedClamps();
    t.cameraTurnClamps = m_camera.turnClamps();
    return t;
}

} // namespace flight
