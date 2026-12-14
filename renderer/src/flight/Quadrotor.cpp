#include "flight/Quadrotor.h"

#include <algorithm>
#include <cmath>

namespace flight {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kGroundFriction = 8.0;     // 1/秒，落到地面上水平速度的衰减

// 动量理论的诱导功率：T^(3/2) / sqrt(2 ρ A)。T^(3/2) 只有乘法和开方。
double inducedPower(double thrust, const Params& p) {
    if (thrust <= 0.0) {
        return 0.0;
    }
    const double area = kPi * p.propRadius * p.propRadius;
    return (thrust * std::sqrt(thrust)) / std::sqrt(2.0 * p.airDensity * area);
}

} // namespace

double armDistance(const Params& params) {
    return params.armLength / (2.0 * kSqrt2);
}

// 右手系（x 前、y 左、z 上）的 r × F：
// 滚转正（+x）= 左抬右沉（左边的 2、3 多出力）；俯仰正（+y）= 机头下压（后边的 1、2 多出力）；
// 偏航正（+z）= 机头左转、逆时针（顺时针转的 0、2 把机身往逆时针推）。
glm::dvec3 torqueFromThrust(const std::array<double, 4>& t, const Params& params) {
    const double d = armDistance(params);
    return glm::dvec3(d * (t[2] + t[3] - t[0] - t[1]),
                      d * (t[1] + t[2] - t[0] - t[3]),
                      params.torqueToThrust * (t[0] + t[2] - t[1] - t[3]));
}

Params Params::forEnvelope(double vTopMps, double maxTiltRad) {
    Params p;
    const double v = std::max(vTopMps, 0.1);
    const double tilt = std::clamp(maxTiltRad, 0.05, 1.2);
    const double s = std::sin(tilt), c = std::cos(tilt);
    const double k = std::max(p.dragAnisotropy, 1.0);
    const double weight = p.mass * kGravity;

    // 定倾角平飞（速度沿水平面、机头下压 tilt）：空气相对速度在机体系里是 v·(cos, 0, sin)。记两个轴上阻力的大小
    // 为 Dx、Dz，它在世界系里的水平分量是 c·Dx + s·Dz，竖直分量向下是 c·Dz − s·Dx。平衡：
    //   T·s = c·Dx + s·Dz，T·c = 重力 + c·Dz − s·Dx。
    // 消去 T 以后对 c2xy 是线性的，二次项的系数恰好是 v²，线性项和各向异性都约掉了，剩下 (W·tan − c1xy·v) / v²。
    p.dragQuadXY = std::max(0.02, (weight * s / c - p.dragLinearXY * v) / (v * v));
    p.dragQuadZ = k * p.dragQuadXY;
    const double dx = p.dragLinearXY * v * c + p.dragQuadXY * v * v * c;
    const double dz = p.dragLinearZ * v * s + p.dragQuadZ * v * v * s;
    p.cruiseThrust = (weight + c * dz - s * dx) / c;
    return p;
}

Quadrotor::Quadrotor(const Params& params) : m_params(params) {
    reset();
}

void Quadrotor::reset(void) {
    m_state = State{};
    m_state.batteryAh = m_params.capacityAh;
    m_volts = m_params.nominalVolts();
    m_amps = 0.0;
    m_voltageFactor = 1.0;
    // 电机转速是推力的开方：悬停推力 / 最大推力，再开方。
    const double hoverPerMotor = (m_params.mass * kGravity) / 4.0;
    const double hoverOmega = std::sqrt(std::clamp(hoverPerMotor / std::max(m_params.maxThrust, 1e-6), 0.0, 1.0));
    m_state.motor.fill(hoverOmega);
    m_thrust = m_params.mass * kGravity;
}

double Quadrotor::hoverThrottle(void) const {
    const double maxTotal = 4.0 * maxThrustNow();
    if (maxTotal <= 1e-9) {
        return 1.0;
    }
    return std::clamp((m_params.mass * kGravity) / maxTotal, 0.0, 1.0);
}

glm::dvec3 Quadrotor::bodyAirspeed(const glm::dvec3& wind) const {
    return glm::conjugate(m_state.attitude) * (m_state.velocity - wind);
}

void Quadrotor::step(const std::array<double, 4>& motorCommands, const glm::dvec3& wind) {
    const double dt = kStepSeconds;
    const Params& p = m_params;

    // 1. 电机：指令是推力的比例，转速是它的开方，一阶滞后逼近。
    const double alpha = p.motorTau > 1e-9 ? std::min(1.0, dt / p.motorTau) : 1.0;
    for (int i = 0; i < 4; ++i) {
        const auto idx = static_cast<size_t>(i);
        const double cmdOmega = std::sqrt(std::clamp(motorCommands[idx], 0.0, 1.0));
        m_state.motor[idx] += (cmdOmega - m_state.motor[idx]) * alpha;
    }

    // 2. 推力和力矩：推力是转速的平方乘此刻电压下的最大推力（电压用的是上一步算出来的）。
    std::array<double, 4> thrust{};
    for (int i = 0; i < 4; ++i) {
        const auto idx = static_cast<size_t>(i);
        thrust[idx] = maxThrustNow() * m_state.motor[idx] * m_state.motor[idx];
    }
    m_thrust = thrust[0] + thrust[1] + thrust[2] + thrust[3];

    // 3. 线运动：重力、推力（机体的 z 轴）和阻力（机体系里各向异性），半隐式欧拉。
    const glm::dvec3 air = bodyAirspeed(wind);
    const double airspeed = glm::length(air);
    const glm::dvec3 dragBody(-(p.dragLinearXY + p.dragQuadXY * airspeed) * air.x,
                              -(p.dragLinearXY + p.dragQuadXY * airspeed) * air.y,
                              -(p.dragLinearZ + p.dragQuadZ * airspeed) * air.z);
    const glm::dvec3 forceBody(dragBody.x, dragBody.y, m_thrust + dragBody.z);
    const glm::dvec3 accel = (m_state.attitude * forceBody) / p.mass + glm::dvec3(0.0, 0.0, -kGravity);
    m_state.velocity += accel * dt;
    m_state.position += m_state.velocity * dt;

    // 地面：竖直速度归零，水平速度被摩擦吃掉。停在地上时机体可以歪着，按 R 重新起飞。
    if (m_state.position.z < p.groundZ) {
        m_state.position.z = p.groundZ;
        if (m_state.velocity.z < 0.0) {
            m_state.velocity.z = 0.0;
        }
        const double damp = std::max(0.0, 1.0 - kGroundFriction * dt);
        m_state.velocity.x *= damp;
        m_state.velocity.y *= damp;
        m_state.omega *= damp;
    }

    // 4. 角运动：欧拉方程 I·ω' = τ − ω × (I·ω)，然后四元数 q' = ½·q⊗ω（ω 在机体系里），归一。
    const glm::dvec3 torque = torqueFromThrust(thrust, p) - p.angularDrag * m_state.omega;
    const glm::dvec3 inertia(p.inertiaXX, p.inertiaYY, p.inertiaZZ);
    m_state.omega += ((torque - glm::cross(m_state.omega, inertia * m_state.omega)) / inertia) * dt;

    const glm::dquat omegaQuat(0.0, m_state.omega.x, m_state.omega.y, m_state.omega.z);
    const glm::dquat dq = m_state.attitude * omegaQuat;
    m_state.attitude = glm::normalize(glm::dquat(m_state.attitude.w + 0.5 * dt * dq.w,
                                                 m_state.attitude.x + 0.5 * dt * dq.x,
                                                 m_state.attitude.y + 0.5 * dt * dq.y,
                                                 m_state.attitude.z + 0.5 * dt * dq.z));

    // 5. 电池：功率按四个电机的诱导功率除以效率算，加航电。端电压 V = 开路电压 − I·R，P = V·I，
    //    解 R·I² − 开路电压·I + P = 0 取小根。
    double power = p.avionicsWatts;
    for (const double t : thrust) {
        power += inducedPower(t, p) / std::max(p.propEfficiency, 0.1);
    }
    const double soc = std::clamp(m_state.batteryAh / std::max(p.capacityAh, 1e-6), 0.0, 1.0);
    const double openVolts = p.cells * (p.cellMinVolts + (p.cellMaxVolts - p.cellMinVolts) * soc);
    const double r = p.internalResistance;
    if (r > 1e-9) {
        const double disc = std::max(0.0, openVolts * openVolts - 4.0 * r * power);
        m_amps = (openVolts - std::sqrt(disc)) / (2.0 * r);
    } else {
        m_amps = openVolts > 1e-6 ? power / openVolts : 0.0;
    }
    m_volts = openVolts - m_amps * r;
    m_state.batteryAh = std::max(0.0, m_state.batteryAh - m_amps * (dt / 3600.0));
    const double ratio = m_volts / std::max(p.nominalVolts(), 1e-6);
    m_voltageFactor = ratio * ratio;
}

} // namespace flight
