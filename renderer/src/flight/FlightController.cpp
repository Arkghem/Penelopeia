#include "flight/FlightController.h"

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

double clampUnit(double v) {
    return std::clamp(v, -1.0, 1.0);
}

} // namespace

EulerAngles eulerOf(const glm::dquat& attitude) {
    // R = Rz(偏航)·Ry(俯仰)·Rx(横滚)：R20 = −sin(俯仰)，R21、R22 给横滚，R10、R00 给偏航。GLM 按列存。
    const glm::dmat3 r(attitude);
    EulerAngles e;
    e.pitch = std::asin(std::clamp(-r[0][2], -1.0, 1.0));
    e.roll = std::atan2(r[1][2], r[2][2]);
    e.yaw = std::atan2(r[0][1], r[0][0]);
    return e;
}

Pid::Pid(const PidGains& gains, double integralClamp) : m_gains(gains), m_iClamp(integralClamp) {}

void Pid::reset(void) {
    m_integral = 0.0;
    m_prev = 0.0;
    m_first = true;
    m_frozen = false;
}

double Pid::update(double error, double measurement, double dt) {
    if (m_first) {
        m_prev = measurement;
        m_first = false;
    }
    const double derivative = dt > 0.0 ? (measurement - m_prev) / dt : 0.0;
    m_prev = measurement;
    if (!m_frozen) {
        m_integral = std::clamp(m_integral + m_gains.i * error * dt, -m_iClamp, m_iClamp);
    }
    m_frozen = false;
    return m_gains.p * error + m_integral - m_gains.d * derivative;
}

std::array<double, 4> mixThrust(double thrustTotal, const glm::dvec3& torque, const Quadrotor& quad, bool& saturated) {
    const Params& p = quad.params();
    const double d = std::max(armDistance(p), 1e-6);
    const double kM = std::max(p.torqueToThrust, 1e-6);
    const double a = torque.x / (4.0 * d);
    const double b = torque.y / (4.0 * d);
    const double c = torque.z / (4.0 * kM);
    const double t = thrustTotal / 4.0;
    // torqueFromThrust 的逆。
    std::array<double, 4> thrust{ t - a - b + c, t - a + b - c, t + a + b + c, t + a - b - c };

    const double maxThrust = std::max(quad.maxThrustNow(), 1e-9);
    saturated = false;
    double highest = 0.0;
    for (double& value : thrust) {
        if (value < 0.0) {
            value = 0.0;
            saturated = true;
        }
        highest = std::max(highest, value);
    }
    if (highest > maxThrust) {
        const double scale = maxThrust / highest;
        for (double& value : thrust) {
            value *= scale;
        }
        saturated = true;
    }
    return thrust;
}

FlightController::FlightController(const ControllerConfig& config, Mode mode)
    : m_config(config), m_mode(mode),
      m_roll(config.rateGains, config.integralClamp),
      m_pitch(config.rateGains, config.integralClamp),
      m_yaw(config.yawGains, config.integralClamp) {}

void FlightController::reset(void) {
    m_roll.reset();
    m_pitch.reset();
    m_yaw.reset();
    m_target = EulerAngles{};
    m_angles = EulerAngles{};
    m_rateTarget = glm::dvec3(0.0);
    m_torque = glm::dvec3(0.0);
    m_saturated = false;
}

std::array<double, 4> FlightController::command(const Quadrotor& quad, const Sticks& sticks) {
    const double dt = kStepSeconds;
    const State& state = quad.state();
    m_angles = eulerOf(state.attitude);

    double rollTarget = 0.0, pitchTarget = 0.0;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    if (m_mode == Mode::Angle) {
        // 目标倾角：两个轴合起来的量不超过上限。
        const double maxTilt = glm::radians(m_config.maxTiltDeg);
        rollTarget = clampUnit(sticks.roll) * maxTilt;
        pitchTarget = clampUnit(sticks.pitch) * maxTilt;
        const double magnitude = std::hypot(rollTarget, pitchTarget);
        if (magnitude > maxTilt && magnitude > 0.0) {
            rollTarget *= maxTilt / magnitude;
            pitchTarget *= maxTilt / magnitude;
        }
        const double maxRate = glm::radians(m_config.maxRateDeg);
        wx = std::clamp(m_config.angleP * wrapPi(rollTarget - m_angles.roll), -maxRate, maxRate);
        wy = std::clamp(m_config.angleP * wrapPi(pitchTarget - m_angles.pitch), -maxRate, maxRate);
        wz = clampUnit(sticks.yaw) * glm::radians(m_config.yawRateDeg);
    } else {
        wx = clampUnit(sticks.roll) * glm::radians(m_config.manualRollPitchRateDeg);
        wy = clampUnit(sticks.pitch) * glm::radians(m_config.manualRollPitchRateDeg);
        wz = clampUnit(sticks.yaw) * glm::radians(m_config.manualYawRateDeg);
    }
    m_target.roll = rollTarget;
    m_target.pitch = pitchTarget;
    m_rateTarget = glm::dvec3(wx, wy, wz);

    // 内环。上一步饱和时这一步的积分项不累加（抗饱和）。
    if (m_saturated) {
        m_roll.freeze();
        m_pitch.freeze();
        m_yaw.freeze();
    }
    m_torque = glm::dvec3(m_roll.update(wx - state.omega.x, state.omega.x, dt),
                          m_pitch.update(wy - state.omega.y, state.omega.y, dt),
                          m_yaw.update(wz - state.omega.z, state.omega.z, dt));

    const double thrustTotal = std::clamp(sticks.throttle, 0.0, 1.0) * 4.0 * quad.maxThrustNow();
    const std::array<double, 4> thrust = mixThrust(thrustTotal, m_torque, quad, m_saturated);

    std::array<double, 4> commands{};
    const double maxThrust = std::max(quad.maxThrustNow(), 1e-9);
    for (int i = 0; i < 4; ++i) {
        commands[static_cast<size_t>(i)] = std::clamp(thrust[static_cast<size_t>(i)] / maxThrust, 0.0, 1.0);
    }
    return commands;
}

} // namespace flight
