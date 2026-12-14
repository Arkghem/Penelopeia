#include "flight/FlightInput.h"

#include <algorithm>
#include <cmath>

#include "net/Wire.h"

namespace flight {

namespace {

double wrap180(double deg) {
    double d = std::fmod(deg + 180.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

} // namespace

FlightInput::FlightInput(const FlightInputConfig& config) : m_config(config) {
    reset(0.0);
}

void FlightInput::reset(double throttle) {
    m_stick = glm::dvec2(0.0);
    m_sticks = Sticks{};
    setThrottle(throttle);
}

void FlightInput::setThrottle(double throttle) {
    m_sticks.throttle = std::clamp(throttle, m_config.throttleMin, 1.0);
}

Sticks FlightInput::update(double dt, uint16_t keys, float dx, float dy) {
    // 鼠标摇杆：位移加进去，再按时间常数回中。dt 是 0 时只加不移。
    const double gain = 1.0 / std::max(m_config.stickPixels * m_config.stickTau, 1.0);
    m_stick.x += gain * static_cast<double>(dx);
    m_stick.y -= gain * static_cast<double>(dy);     // 鼠标往前推（dy 为负）是机头下压
    if (dt > 0.0) {
        const double decay = std::exp(-dt / std::max(m_config.stickTau, 1e-3));
        m_stick *= decay;
    }
    m_stick = glm::clamp(m_stick, glm::dvec2(-1.0), glm::dvec2(1.0));

    // 油门：W 加、S 减。
    const int throttleDir = ((keys & wire::keys::kW) != 0 ? 1 : 0) - ((keys & wire::keys::kS) != 0 ? 1 : 0);
    setThrottle(m_sticks.throttle + throttleDir * m_config.throttleRate * std::max(dt, 0.0));

    m_sticks.roll = m_stick.x;
    m_sticks.pitch = m_stick.y;
    m_sticks.yaw = static_cast<double>(((keys & wire::keys::kA) != 0 ? 1 : 0) - ((keys & wire::keys::kD) != 0 ? 1 : 0));
    return m_sticks;
}

Sticks FlightScript::at(double t, double headingDeg, double windFromDeg, double hoverThrottle) const {
    Sticks s;
    s.throttle = hoverThrottle;
    if (t < 2.0) {
        return s;                                           // 起飞，悬停
    }
    if (t < 7.0) {                                          // 加速：机头下压，多给油门
        s.pitch = 0.7;
        s.throttle = hoverThrottle + 0.14;
        return s;
    }
    if (t < 11.0) {                                         // 巡航
        s.pitch = 0.4;
        s.throttle = hoverThrottle + 0.07;
        return s;
    }
    if (t < 20.0) {                                         // 左转半圈：偏航满杆的一半，约 180 度
        s.pitch = 0.4;
        s.yaw = 0.5;
        s.throttle = hoverThrottle + 0.07;
        return s;
    }
    if (t < 24.0) {                                         // 飞回来
        s.pitch = 0.4;
        s.throttle = hoverThrottle + 0.07;
        return s;
    }
    if (t < 32.0) {                                         // 转到机头迎着风
        s.yaw = std::clamp(0.08 * wrap180(windFromDeg - headingDeg), -0.6, 0.6);
        s.throttle = hoverThrottle;
        return s;
    }
    if (t < 35.0) {                                         // 逆风悬停：压一点机头顶住风
        s.pitch = 0.12;
        s.throttle = hoverThrottle + 0.02;
        return s;
    }
    if (t < 37.0) {                                         // 刹车
        s.pitch = -0.3;
        s.throttle = hoverThrottle;
        return s;
    }
    if (t < 44.0) {                                         // 落地：油门从悬停值匀速收到下限
        const double k = (t - 37.0) / 7.0;
        s.throttle = hoverThrottle * (1.0 - k) + 0.02 * k;
        return s;
    }
    s.throttle = 0.02;                                      // 落在地上了
    return s;
}

} // namespace flight
