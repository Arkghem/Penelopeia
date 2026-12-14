#include "flight/ChaseCamera.h"

#include <algorithm>
#include <cmath>

namespace flight {

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapPi(double a) {
    double x = std::fmod(a + kPi, 2.0 * kPi);
    if (x < 0.0) {
        x += 2.0 * kPi;
    }
    return x - kPi;
}

// 和 cam::compose 同样的构造：先绕世界的 y 偏航，再绕相机自己的 x 俯仰。GLM 按列给。
glm::dmat3 rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

glm::dmat3 rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

// 看向机体的角度（度，向下看为正）：从相机指向机体的向量，在水平面上的投影长和竖直分量。
double lookDegFrom(const glm::dvec3& from, const glm::dvec3& to) {
    const glm::dvec3 d = to - from;
    return glm::degrees(std::atan2(-d.z, std::max(std::hypot(d.x, d.y), 1e-9)));
}

} // namespace

glm::dvec3 toEngineDir(const glm::dvec3& v) {
    return glm::dvec3(-v.y, -v.z, v.x);
}

glm::dvec3 toEnginePos(const glm::dvec3& p, double metersPerU) {
    return toEngineDir(p) / std::max(metersPerU, 1e-6);
}

ChaseCamera::ChaseCamera(const ChaseConfig& config) : m_config(config) {
    State rest;
    rest.position = restDronePosition();
    reset(rest);
}

glm::dvec3 ChaseCamera::restDronePosition(void) const {
    return glm::dvec3(m_config.distance, 0.0, -m_config.height);
}

glm::dvec3 ChaseCamera::targetOf(const State& drone) const {
    // 机头的水平航向：世界系 x 前的量是 cos、y 左的量是 sin。
    const glm::dvec3 nose = drone.attitude * glm::dvec3(1.0, 0.0, 0.0);
    const double yaw = std::atan2(nose.y, nose.x);
    const glm::dvec3 behind(std::cos(yaw), std::sin(yaw), 0.0);
    return drone.position - behind * m_config.distance + glm::dvec3(0.0, 0.0, m_config.height);
}

glm::dmat4 ChaseCamera::buildPose(void) const {
    // 引擎的偏航右转为正，世界系的航向左转为正，所以取负。
    glm::dmat4 m(rotY(-m_yawRad) * rotX(-glm::radians(m_pitchDeg)));
    m[3] = glm::dvec4(toEnginePos(m_pos, m_config.metersPerU), 1.0);
    return m;
}

void ChaseCamera::reset(const State& drone) {
    m_pos = glm::dvec3(0.0);
    m_vel = glm::dvec3(0.0);
    const glm::dvec3 nose = drone.attitude * glm::dvec3(1.0, 0.0, 0.0);
    m_yawRad = std::atan2(nose.y, nose.x);
    m_pitchDeg = 0.0;
    m_pitchRefDeg = lookDegFrom(m_pos, drone.position);
    m_lag = glm::length(targetOf(drone) - m_pos);
    m_speedClamps = 0;
    m_turnClamps = 0;
    m_pose = buildPose();
}

glm::dmat4 ChaseCamera::update(const State& drone, double dt) {
    if (dt <= 0.0) {
        return m_pose;
    }

    // 1. 位置：临界阻尼弹簧 x'' = −ω²(x − u) − 2ωx'（每个轴自己的 ω），半隐式欧拉；然后钳速度。
    const glm::dvec3 target = targetOf(drone);
    const double w = m_config.springOmega;
    const double wz = m_config.springOmegaZ;
    const glm::dvec3 omega2(w * w, w * w, wz * wz);
    const glm::dvec3 omega(w, w, wz);
    m_vel += (-(m_pos - target) * omega2 - 2.0 * m_vel * omega) * dt;
    const double maxSpeed = m_config.maxSpeedU * m_config.metersPerU;
    const double speed = glm::length(m_vel);
    if (speed > maxSpeed && speed > 0.0) {
        m_vel *= maxSpeed / speed;
        ++m_speedClamps;
    }
    m_pos += m_vel * dt;
    m_lag = glm::length(target - m_pos);

    // 2. 航向和俯仰：一阶跟踪，合起来的角速度钳在 maxTurnDegPerSec。
    const glm::dvec3 nose = drone.attitude * glm::dvec3(1.0, 0.0, 0.0);
    const double yawStep = wrapPi(std::atan2(nose.y, nose.x) - m_yawRad) * std::min(1.0, dt / std::max(m_config.yawTau, 1e-6));

    const double look = lookDegFrom(m_pos, drone.position);
    const double limit = m_config.pitchLimitDeg;
    const double pitchTarget = std::clamp(m_config.pitchGain * (look - m_pitchRefDeg), -limit, limit);
    const double pitchStep = wrapPi(glm::radians(pitchTarget - m_pitchDeg)) * std::min(1.0, dt / std::max(m_config.pitchTau, 1e-6));

    const double want = std::hypot(glm::degrees(yawStep), glm::degrees(pitchStep));
    const double maxStep = m_config.maxTurnDegPerSec * dt;
    if (want > maxStep && want > 0.0) {
        const double scale = glm::radians(maxStep) / std::hypot(yawStep, pitchStep);
        m_yawRad = wrapPi(m_yawRad + yawStep * scale);
        m_pitchDeg = std::clamp(m_pitchDeg + glm::degrees(pitchStep * scale), -limit, limit);
        ++m_turnClamps;
    } else {
        m_yawRad = wrapPi(m_yawRad + yawStep);
        m_pitchDeg = std::clamp(m_pitchDeg + glm::degrees(pitchStep), -limit, limit);
    }

    m_pose = buildPose();
    return m_pose;
}

} // namespace flight
