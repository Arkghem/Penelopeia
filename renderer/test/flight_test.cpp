// flight_test：飞行动力学内核、飞控、风和追尾相机的单元测试。不开窗口、不用 GPU，一秒多跑完。
//
//   1. 混合器是 torqueFromThrust 的逆；出界时夹到 0 或等比缩小，并报饱和
//   2. 悬停平衡：没有内阻、电量不掉，悬停油门下 5 秒位置不动
//   3. 全油门爬升的解析末速度（c1·v + c2·v² = 4·Tmax − m·g），并且在极速以内
//   4. 按包线定阻力：阻力是闭式解；定倾角平飞时水平速度收敛到极速、竖直速度为零；平飞要的推力出得起来；
//      换巨石阵的尺度再来一遍
//   5. 电机的一阶滞后对离散的解析解
//   6. 电池：悬停和满油门下的压降、电量下降、最大推力变小；端电压等于开路电压减内阻上的压降
//   7. 风：模长不超过上限、同种子逐位相同、不同种子不同、关着是零；有风时悬停的机体顺风飘、没风时不飘
//   8. 角度模式：20° 的阶跃 0.6 秒内收敛、超调小；从 30° 松杆自平；两杆满杆的倾角；偏航率是 45°/秒
//   9. 手动模式：横滚率到 200°/秒
//  10. 重新起飞：相机的位姿逐位是单位矩阵、机体在前下方离地 1 米；跟着悬停油门高度只掉几厘米；
//      油门收到底落到地上停住
//  11. 逐位重放：两个外壳、同一串输入、同样的拍，20 秒后机体和相机的每一个数都相同
//  12. 60 秒的随机输入，两种模式：相机速度不超过 4 u/s、转向不超过 45°/s（每 0.25 秒 11.25°）、没有滚转、
//      不穿地；角度模式里机体始终在画面里（832×464 的半视场 45° × 29°）
//  13. 世界系到引擎系的换算：方向和位置；相机的位姿和 cam::compose 同一条式子
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。带“[量]”的行是数。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "Clock.h"
#include "camera/Camera.h"
#include "flight/FlightSim.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr double kPi = 3.14159265358979323846;

// 和 cam::compose 同样的构造（Camera.cpp 里是文件内部的函数，这里照抄一份来对拍）。
glm::dmat3 rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

glm::dmat3 rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

// 没有内阻、电量不掉的参数：用来对解析解。
flight::Params idealParams(const flight::Params& base) {
    flight::Params p = base;
    p.internalResistance = 0.0;
    p.capacityAh = 1e15;    // 电量还在掉，只是掉十的负十五次方，电压看不出来
    return p;
}

// splitmix64，给随机输入。只用整数运算，各平台逐位相同。
uint64_t g_rng = 0;
double randUnit(void) {
    g_rng += 0x9e3779b97f4a7c15ull;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

double randSigned(void) {
    return 2.0 * randUnit() - 1.0;
}

// 一拍是 60 Hz，整数纳秒。
constexpr int64_t kTickNs = kNsPerSecond / 60;

void testMixer(void) {
    flight::Quadrotor quad;
    const flight::Params& p = quad.params();
    bool saturated = true;
    const glm::dvec3 torque(0.08, -0.06, 0.015);
    const auto t = flight::mixThrust(10.0, torque, quad, saturated);
    CHECK(!saturated, "混合：没出界时不报饱和");
    CHECK(std::abs(t[0] + t[1] + t[2] + t[3] - 10.0) < 1e-12, "混合：总推力还原");
    const glm::dvec3 back = flight::torqueFromThrust(t, p);
    CHECK(glm::length(back - torque) < 1e-12, "混合：力矩还原");

    // 小推力、大力矩：有电机要出负的推力。
    const auto s = flight::mixThrust(1.0, glm::dvec3(0.3, 0.0, 0.0), quad, saturated);
    CHECK(saturated, "混合：负推力夹到 0 时报饱和");
    CHECK(s[0] == 0.0 && s[1] == 0.0, "混合：右边的电机夹到 0");
    CHECK(s[2] > 0.0 && s[3] > 0.0, "混合：左边的电机出正的推力");

    // 满油门加力矩：最大的超过上限，四个一起缩。
    const auto big = flight::mixThrust(4.0 * quad.maxThrustNow(), glm::dvec3(0.0, 0.2, 0.0), quad, saturated);
    const double hi = *std::max_element(big.begin(), big.end());
    CHECK(saturated, "混合：超过上限时报饱和");
    CHECK(hi <= quad.maxThrustNow() + 1e-12, "混合：缩到上限以内");
    // 俯仰力矩为正 = 机头下压 = 后边的 1、2 多。
    CHECK(big[1] > big[0] && big[2] > big[3], "混合：正的俯仰力矩给后边的电机多");
}

void testHover(void) {
    const flight::Params p = idealParams(flight::Params{});
    flight::Quadrotor quad(p);
    const double hover = quad.hoverThrottle();
    const std::array<double, 4> cmd{ hover, hover, hover, hover };
    for (int i = 0; i < 5000; ++i) {
        quad.step(cmd, glm::dvec3(0.0));
    }
    std::printf("[量] 悬停 5 秒：位置 (%.3e, %.3e, %.3e)，速度 (%.3e, %.3e, %.3e)，推力 %.17g，电压因子 %.17g\n",
                quad.state().position.x, quad.state().position.y, quad.state().position.z, quad.state().velocity.x,
                quad.state().velocity.y, quad.state().velocity.z, quad.thrust(), quad.maxThrustNow() / p.maxThrust);
    CHECK(glm::length(quad.state().position) < 1e-9, "悬停：5 秒位置不动");
    CHECK(glm::length(quad.state().velocity) < 1e-9, "悬停：速度为零");
}

void testClimb(void) {
    const double metersPerU = 0.9;
    flight::FlightConfig config;
    config.metersPerU = metersPerU;
    flight::Params p = idealParams(flight::FlightSim::paramsFor(config));
    p.motorTau = 0.0;
    flight::Quadrotor quad(p);
    const std::array<double, 4> full{ 1.0, 1.0, 1.0, 1.0 };
    for (int i = 0; i < 15000; ++i) {
        quad.step(full, glm::dvec3(0.0));
    }
    const double net = 4.0 * p.maxThrust - p.mass * flight::kGravity;
    const double analytic = (-p.dragLinearZ + std::sqrt(p.dragLinearZ * p.dragLinearZ + 4.0 * p.dragQuadZ * net)) /
                            (2.0 * p.dragQuadZ);
    std::printf("[量] 全油门爬升的末速度 %.4f 米每秒（解析 %.4f），%.2f u/s\n", quad.state().velocity.z, analytic,
                quad.state().velocity.z / metersPerU);
    CHECK(std::abs(quad.state().velocity.z - analytic) < 1e-6, "爬升：收敛到解析末速度");
    CHECK(quad.state().velocity.z < config.topSpeedMps(), "爬升：不超过极速");
}

void testTopSpeed(void) {
    const double metersPerU = 0.9;
    flight::FlightConfig config;
    config.metersPerU = metersPerU;
    flight::Params p = idealParams(flight::FlightSim::paramsFor(config));
    const double tilt = glm::radians(config.maxTiltDeg);
    const double vTop = config.topSpeedMps();
    std::printf("[量] 按包线定：极速 %.4f 米每秒，c2xy %.4f，c2z %.4f，平飞要的总推力 %.3f 牛（最大 %.1f）\n", vTop,
                p.dragQuadXY, p.dragQuadZ, p.cruiseThrust, 4.0 * p.maxThrust);
    CHECK(p.cruiseThrust < 4.0 * p.maxThrust, "极速：平飞要的推力出得起来");
    CHECK(std::abs(p.dragQuadXY - (p.mass * flight::kGravity * std::tan(tilt) - p.dragLinearXY * vTop) / (vTop * vTop)) <
              1e-12, "极速：阻力是闭式解");

    flight::Quadrotor quad(p);
    // 姿态钉在“机头下压 tilt”，角速度为零；只让线运动走。
    const glm::dquat attitude = glm::angleAxis(tilt, glm::dvec3(0.0, 1.0, 0.0));
    const double perMotor = p.cruiseThrust / (4.0 * p.maxThrust);
    const std::array<double, 4> cmd{ perMotor, perMotor, perMotor, perMotor };
    double zLate = quad.state().position.z;
    for (int i = 0; i < 10000; ++i) {
        quad.state().attitude = attitude;
        quad.state().omega = glm::dvec3(0.0);
        quad.step(cmd, glm::dvec3(0.0));
        if (i == 8999) {
            zLate = quad.state().position.z;
        }
    }
    std::printf("[量] 定倾角平飞 10 秒后：水平 %.4f 米每秒（极速的 %.1f%%），竖直 %.6f，最后 1 秒高度变了 %.4f 米\n",
                quad.state().velocity.x, 100.0 * quad.state().velocity.x / vTop, quad.state().velocity.z,
                quad.state().position.z - zLate);
    CHECK(std::abs(quad.state().velocity.x - vTop) < 0.005 * vTop, "极速：水平速度收敛到极速");
    CHECK(std::abs(quad.state().velocity.z) < 0.005, "极速：竖直速度为零");
    CHECK(std::abs(quad.state().position.z - zLate) < 0.001, "极速：最后 1 秒高度不变");

    // 换一个场景的尺度：极速跟着米每 u 走。
    flight::FlightConfig stonehenge = config;
    stonehenge.metersPerU = 0.58;
    const flight::Params q = flight::FlightSim::paramsFor(stonehenge);
    std::printf("[量] 巨石阵（0.58 米每 u）：极速 %.4f 米每秒，c2xy %.4f，c2z %.4f，总推力 %.3f 牛\n",
                stonehenge.topSpeedMps(), q.dragQuadXY, q.dragQuadZ, q.cruiseThrust);
    CHECK(q.cruiseThrust < 4.0 * q.maxThrust, "极速：巨石阵的尺度下平飞要的推力出得起来");
}

void testMotorLag(void) {
    flight::Params p;
    p.motorTau = 0.05;
    flight::Quadrotor quad(p);
    quad.state().motor.fill(0.0);
    const std::array<double, 4> full{ 1.0, 1.0, 1.0, 1.0 };
    for (int i = 0; i < 50; ++i) {
        quad.step(full, glm::dvec3(0.0));
    }
    // 转速 ω 的一阶滞后：ω ← ω + (1 − ω)·h/τ，50 步（一个 τ）以后是 1 − (1 − h/τ)^50。
    const double expected = 1.0 - std::pow(1.0 - flight::kStepSeconds / 0.05, 50);
    CHECK(std::abs(quad.state().motor[0] - expected) < 1e-12, "电机：一个时间常数后到 1 − (1 − h/τ)^n");
    CHECK(std::abs(quad.state().motor[0] - (1.0 - std::exp(-1.0))) < 0.01, "电机：和连续的解差不到 1%");
}

void testBattery(void) {
    flight::Quadrotor quad;
    const double hover = quad.hoverThrottle();
    const std::array<double, 4> cmd{ hover, hover, hover, hover };
    for (int i = 0; i < 10; ++i) {
        quad.step(cmd, glm::dvec3(0.0));
    }
    const double volts0 = quad.volts();
    const double amps0 = quad.amps();
    const std::array<double, 4> full{ 1.0, 1.0, 1.0, 1.0 };
    for (int i = 0; i < 2000; ++i) {
        quad.step(full, glm::dvec3(0.0));
    }
    const double voltsFull = quad.volts();
    const double ampsFull = quad.amps();
    const double factor = quad.maxThrustNow() / quad.params().maxThrust;
    // 电压是按这一步放电以前的电量算的，放回这一步放掉的。
    const double soc = (quad.state().batteryAh + quad.amps() * flight::kStepSeconds / 3600.0) / quad.params().capacityAh;
    const double openVolts = quad.params().cells *
                             (quad.params().cellMinVolts + (quad.params().cellMaxVolts - quad.params().cellMinVolts) * soc);
    const double voltsExpected = openVolts - ampsFull * quad.params().internalResistance;
    std::printf("[量] 电池：悬停 %.2f 伏 %.2f 安，满油门 2 秒后 %.2f 伏 %.2f 安，最大推力剩 %.3f\n", volts0, amps0,
                voltsFull, ampsFull, factor);
    CHECK(volts0 < quad.params().nominalVolts(), "电池：悬停时端电压低于开路电压");
    CHECK(voltsFull < volts0 - 0.3, "电池：满油门下压降更大");
    CHECK(std::abs(voltsFull - voltsExpected) < 1e-9, "电池：端电压等于开路电压减内阻上的压降");
    CHECK(quad.state().batteryAh < quad.params().capacityAh, "电池：电量下降");
    CHECK(factor < 1.0, "电池：最大推力跟着电压变小");
}

void testWind(void) {
    flight::WindConfig config;
    config.seed = 42;
    const flight::WindField wind(config);
    double maxLen = 0.0, minLen = 1e9;
    for (int i = 0; i < 20000; ++i) {
        maxLen = std::max(maxLen, glm::length(wind.sample(i * 0.01)));
        minLen = std::min(minLen, glm::length(wind.sample(i * 0.01)));
    }
    std::printf("[量] 风：200 秒里模长 %.3f 到 %.3f 米每秒（定常 %.2f，阵风幅度 %.2f）\n", minLen, maxLen,
                config.steadyMps, config.gustMps);
    CHECK(maxLen <= wind.maxMps() + 1e-9, "风：模长不超过定常风加阵风幅度");
    CHECK(maxLen > config.steadyMps, "风：有阵风");
    const flight::WindField same(config);
    flight::WindConfig other = config;
    other.seed = 43;
    const flight::WindField different(other);
    bool identical = true, differs = false;
    for (int i = 0; i < 1000; ++i) {
        identical = identical && wind.sample(i * 0.137) == same.sample(i * 0.137);
        differs = differs || wind.sample(i * 0.137) != different.sample(i * 0.137);
    }
    CHECK(identical, "风：同一个种子逐位相同");
    CHECK(differs, "风：种子不同就不同");
    CHECK(glm::length(wind.sample(3.3)) > 0.0, "风：开着时有值");
    flight::WindConfig off = config;
    off.enabled = false;
    const flight::WindField calm(off);
    CHECK(calm.sample(3.3) == glm::dvec3(0.0), "风：关着时是零");

    // 悬停的机体（推力竖直、姿态水平）没有力顶着水平方向，最后随风漂：低速时线性阻力给的时间常数是 m/c1 = 13 秒，
    // 所以看 20 秒。
    flight::Quadrotor drifting(idealParams(flight::Params{})), still(idealParams(flight::Params{}));
    const double hover = drifting.hoverThrottle();
    const std::array<double, 4> cmd{ hover, hover, hover, hover };
    constexpr int kSteps = 20000;
    for (int i = 0; i < kSteps; ++i) {
        drifting.step(cmd, wind.sample(i * flight::kStepSeconds));
        still.step(cmd, glm::dvec3(0.0));
    }
    const glm::dvec3 moved = drifting.state().position;
    const double last = kSteps * flight::kStepSeconds;
    std::printf("[量] 悬停的机体 %.0f 秒里被风吹走 %.3f 米，末速 %.3f 米每秒（风 %.3f）\n", last, glm::length(moved),
                glm::length(drifting.state().velocity), glm::length(wind.sample(last)));
    CHECK(glm::length(moved) > 0.5, "风：悬停的机体顺风飘");
    CHECK(glm::length(still.state().position) < 1e-9, "风：没风时不动");
    CHECK(glm::length(drifting.state().velocity - wind.sample(last)) < 0.3, "风：末速接近风速");
}

void testAngleMode(void) {
    flight::Quadrotor quad(idealParams(flight::Params{}));
    flight::FlightController controller({}, flight::Mode::Angle);
    flight::Sticks s;
    s.roll = 20.0 / 35.0;
    s.throttle = quad.hoverThrottle();
    double peak = 0.0;
    for (int i = 0; i < 600; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
        peak = std::max(peak, glm::degrees(flight::eulerOf(quad.state().attitude).roll));
    }
    const double final = glm::degrees(flight::eulerOf(quad.state().attitude).roll);
    std::printf("[量] 角度模式 20° 的阶跃：0.6 秒后 %.3f°，峰值 %.3f°\n", final, peak);
    CHECK(std::abs(final - 20.0) < 1.0, "角度模式：阶跃 0.6 秒内收敛到 20°");
    CHECK(peak < 26.0, "角度模式：超调不到 30%");
    CHECK(std::abs(glm::degrees(flight::eulerOf(quad.state().attitude).pitch)) < 0.2, "角度模式：不带动俯仰");

    // 自平：从 30° 松杆。
    quad.reset();
    controller.reset();
    quad.state().attitude = glm::angleAxis(glm::radians(30.0), glm::dvec3(1.0, 0.0, 0.0));
    s.roll = 0.0;
    s.throttle = quad.hoverThrottle();
    for (int i = 0; i < 2000; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
    }
    const double level = glm::degrees(flight::eulerOf(quad.state().attitude).roll);
    std::printf("[量] 从 30° 松杆 2 秒后 %.4f°\n", level);
    CHECK(std::abs(level) < 0.5, "角度模式：松杆自平");

    // 满杆的倾角不超上限，两个轴合起来也不超。
    quad.reset();
    s.roll = 1.0;
    s.pitch = 1.0;
    s.throttle = 0.6;
    double maxTilt = 0.0;
    for (int i = 0; i < 3000; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
        const flight::EulerAngles e = flight::eulerOf(quad.state().attitude);
        maxTilt = std::max(maxTilt, std::hypot(glm::degrees(e.roll), glm::degrees(e.pitch)));
    }
    std::printf("[量] 两杆满杆 3 秒：合起来的倾角最大 %.3f°\n", maxTilt);
    CHECK(maxTilt < 37.0, "角度模式：合起来的倾角不超过 35° 加角度环的超调");

    // 偏航率：满杆一秒以后，第二秒里转过的角度。
    quad.reset();
    controller.reset();
    s.roll = 0.0;
    s.pitch = 0.0;
    s.yaw = 1.0;
    s.throttle = quad.hoverThrottle();
    for (int i = 0; i < 1000; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
    }
    const double heading1 = flight::eulerOf(quad.state().attitude).yaw;
    for (int i = 0; i < 1000; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
    }
    const double turned = glm::degrees(std::abs(
        std::fmod(flight::eulerOf(quad.state().attitude).yaw - heading1 + 2.0 * kPi, 2.0 * kPi)));
    std::printf("[量] 角度模式偏航满杆：稳态每秒 %.3f°\n", turned);
    CHECK(turned > 43.0 && turned < 46.0, "角度模式：偏航率是 45°/秒");
}

void testManualMode(void) {
    // 横滚着推力向量跟着转，机体往下掉：把地面挪到很远，免得摩擦把转速吃掉。
    flight::Params p = idealParams(flight::Params{});
    p.groundZ = -1e6;
    flight::Quadrotor quad(p);
    flight::FlightController controller({}, flight::Mode::Manual);
    flight::Sticks s;
    s.roll = 1.0;
    s.throttle = quad.hoverThrottle();
    for (int i = 0; i < 500; ++i) {
        quad.step(controller.command(quad, s), glm::dvec3(0.0));
    }
    const double rate = glm::degrees(quad.state().omega.x);
    std::printf("[量] 手动模式横滚满杆 0.5 秒后 %.2f°/秒\n", rate);
    CHECK(std::abs(rate - 200.0) < 5.0, "手动模式：横滚率到 200°/秒");
    CHECK(controller.mode() == flight::Mode::Manual, "手动模式：模式记下了");
}

void testTakeoff(void) {
    flight::FlightSim sim;
    const glm::dmat4 pose = sim.camera().poseEngine();
    bool identity = true;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            identity = identity && pose[c][r] == glm::dmat4(1.0)[c][r];
        }
    }
    CHECK(identity, "起飞：相机的位姿逐位等于单位矩阵");
    const flight::Telemetry t = sim.telemetry();
    CHECK(std::abs(t.altitudeM - flight::kGroundBelow) < 1e-12, "起飞：机体离地 1 米");
    CHECK(std::abs(sim.drone().state().position.x - sim.config().chase.distance) < 1e-12 &&
              std::abs(sim.drone().state().position.z + sim.config().chase.height) < 1e-12,
          "起飞：机体在相机前方 distance、下方 height");
    CHECK(sim.timeSeconds() == 0.0, "起飞：物理时间从 0 起");

    // 不碰摇杆 3 秒：油门在悬停值上不动。电池的压降让悬停值慢慢变，所以给一点余量。
    flight::Sticks s;
    for (int i = 0; i < 180; ++i) {
        s.throttle = sim.drone().hoverThrottle();
        sim.advance(static_cast<int64_t>(i + 1) * kTickNs, s);
    }
    std::printf("[量] 悬停 3 秒：高度变了 %.4f 米，物理时间 %.4f 秒\n", sim.telemetry().altitudeM - flight::kGroundBelow,
                sim.timeSeconds());
    // 第一次 advance 只记时刻，所以 180 拍走了 179 拍；每一拍 16 或 17 个物理步，精确到一步。
    CHECK(std::abs(sim.timeSeconds() - 179.0 / 60.0) < 0.002, "推进：179 拍走了 179/60 秒（差一个物理步的余量）");
    // 没有定高：悬停油门跟着电压走，但开头电压压降那一下留下的下降速度只有阻力慢慢吃掉，所以是几厘米。
    CHECK(std::abs(sim.telemetry().altitudeM - flight::kGroundBelow) < 0.1, "悬停：跟着悬停油门，高度只掉几厘米");

    // 油门收到底：落到地上停住。
    flight::Quadrotor quad(idealParams(flight::Params{}));
    const std::array<double, 4> zero{ 0.0, 0.0, 0.0, 0.0 };
    for (int i = 0; i < 5000; ++i) {
        quad.step(zero, glm::dvec3(0.0));
    }
    CHECK(quad.state().position.z == quad.params().groundZ, "落地：停在地面上");
    CHECK(quad.state().velocity == glm::dvec3(0.0), "落地：速度为零");
}

// 两个外壳、同一串输入：返回各自最后的机体状态和相机位姿。
struct Replay {
    flight::State state;
    glm::dmat4 pose;
    double time;
};

Replay runReplay(bool windEnabled) {
    flight::FlightConfig config;
    config.wind.enabled = windEnabled;
    flight::FlightSim sim(config);
    g_rng = 0x1234abcd5678ef90ull;
    flight::Sticks s;
    for (int tick = 1; tick <= 1200; ++tick) {
        if (tick % 30 == 1) {
            s.roll = randSigned() * 0.9;
            s.pitch = randSigned() * 0.9;
            s.yaw = randSigned();
            s.throttle = std::clamp(sim.drone().hoverThrottle() + 0.05 + randSigned() * 0.12, 0.1, 0.95);
        }
        sim.advance(static_cast<int64_t>(tick) * kTickNs, s);
    }
    return Replay{ sim.drone().state(), sim.camera().poseEngine(), sim.timeSeconds() };
}

void testReplay(void) {
    const Replay a = runReplay(true);
    const Replay b = runReplay(true);
    CHECK(std::memcmp(&a.state, &b.state, sizeof(flight::State)) == 0, "重放：带风 20 秒后机体逐位相同");
    CHECK(std::memcmp(&a.pose, &b.pose, sizeof(glm::dmat4)) == 0, "重放：相机的位姿逐位相同");
    CHECK(a.time == b.time, "重放：物理时间相同");
    std::printf("[量] 20 秒的随机飞行：离起点 %.2f 米，高度 %.2f 米，电量剩 %.3f\n",
                glm::length(glm::dvec2(a.state.position.x, a.state.position.y)), a.state.position.z,
                a.state.batteryAh / 1.3);
}

void testProperty(flight::Mode mode, const char* name) {
    flight::FlightConfig config;
    config.mode = mode;
    flight::FlightSim sim(config);
    const double metersPerU = config.metersPerU;
    g_rng = mode == flight::Mode::Angle ? 20261214ull : 20261215ull;

    double maxSpeedU = 0.0;
    double maxTurnDegPerSec = 0.0;
    double maxRoll = 0.0;
    double maxOffAxisDeg = 0.0;
    double maxAzimuthDeg = 0.0;
    double maxElevationDeg = 0.0;
    double maxLagM = 0.0;
    glm::dmat4 quarterStart = sim.camera().poseEngine();
    double quarterTime = 0.0;
    double nextQuarter = 0.25;
    flight::Sticks s;
    s.throttle = sim.drone().hoverThrottle();
    double minAltitude = 1e9;

    for (int tick = 1; tick <= 3600; ++tick) {
        if (tick % 30 == 1) {
            s.roll = randSigned();
            s.pitch = randSigned();
            s.yaw = randSigned();
            s.throttle = std::clamp(sim.drone().hoverThrottle() + 0.08 + randSigned() * 0.25, 0.05, 1.0);
        }
        const glm::dmat4 before = sim.camera().poseEngine();
        const double timeBefore = sim.timeSeconds();
        sim.advance(static_cast<int64_t>(tick) * kTickNs, s);
        const glm::dmat4 after = sim.camera().poseEngine();
        const flight::Telemetry t = sim.telemetry();
        const double time = sim.timeSeconds();

        // 速度按物理时间算：一拍 16 或 17 个 1 毫秒的步。
        const double steps = std::round((time - timeBefore) * 1000.0);
        if (steps >= 1.0) {
            const double speedU = glm::length(glm::dvec3(after[3]) - glm::dvec3(before[3])) / (steps * flight::kStepSeconds);
            maxSpeedU = std::max(maxSpeedU, speedU);
        }
        // 没有滚转：相机的右轴（第一列）在引擎的基准里竖直分量（y）为零。
        maxRoll = std::max(maxRoll, std::abs(after[0][1]));
        minAltitude = std::min(minAltitude, t.altitudeM);
        maxLagM = std::max(maxLagM, t.cameraLagM);

        // 每过 0.25 秒（物理时间）量一次转角：不超过 45°/秒乘实际经过的时间。
        if (time >= nextQuarter) {
            const double deg = cam::rotationBetweenDeg(quarterStart, after);
            maxTurnDegPerSec = std::max(maxTurnDegPerSec, deg / (time - quarterTime));
            quarterStart = after;
            quarterTime = time;
            nextQuarter += 0.25;
        }

        // 机体在相机坐标系里的方位角、俯仰角（度）。832×464 上湖和长城的内参是半视场 45° × 29°。
        const glm::dvec3 droneEngine = flight::toEnginePos(t.position, metersPerU);
        const glm::dvec3 rel = glm::inverse(after) * glm::dvec4(droneEngine, 1.0);
        maxOffAxisDeg = std::max(maxOffAxisDeg, glm::degrees(std::atan2(std::hypot(rel.x, rel.y), rel.z)));
        maxAzimuthDeg = std::max(maxAzimuthDeg, std::abs(glm::degrees(std::atan2(rel.x, rel.z))));
        maxElevationDeg = std::max(maxElevationDeg, std::abs(glm::degrees(std::atan2(rel.y, rel.z))));

        if (tick % 600 == 0) {
            // 和 cam::compose 同一条式子：偏航右转为正 = −航向。
            const glm::dmat4 expected(rotY(glm::radians(sim.camera().yawDeg())) * rotX(-glm::radians(sim.camera().pitchDeg())));
            CHECK(glm::length(glm::dvec3(expected[2]) - glm::dvec3(after[2])) < 1e-12, "换算：相机的前轴和 compose 一致");
            CHECK(glm::length(glm::dvec3(expected[0]) - glm::dvec3(after[0])) < 1e-12, "换算：相机的右轴和 compose 一致");
            CHECK(glm::length(sim.camera().position() - glm::dvec3(0.0)) > 0.0, "换算：相机离开了原点");
        }
    }
    const flight::Telemetry t = sim.telemetry();
    std::printf("[量] %s 随机飞 60 秒：相机速度最大 %.3f u/s，转向最快 %.3f °/s（每 0.25 秒 %.3f°），右轴的竖直分量 %.1e，"
                "机体在相机里方位角最大 %.1f°、俯仰角最大 %.1f°（半视场 45° × 29°），最低高度 %.2f 米，"
                "钳制 速度 %llu 次 转向 %llu 次，相机落后目标点最多 %.2f 米\n",
                name, maxSpeedU, maxTurnDegPerSec, 0.25 * maxTurnDegPerSec, maxRoll, maxAzimuthDeg, maxElevationDeg,
                minAltitude, static_cast<unsigned long long>(t.cameraSpeedClamps),
                static_cast<unsigned long long>(t.cameraTurnClamps), maxLagM);
    CHECK(maxSpeedU <= 4.0 + 1e-6, "包线：相机速度不超过 4 u/s");
    CHECK(maxTurnDegPerSec <= 45.0 + 1e-6, "包线：相机的转向不超过 45°/s，也就是每 0.25 秒 11.25°");
    CHECK(maxRoll == 0.0, "包线：相机没有滚转");
    CHECK(minAltitude >= -1e-9, "地面：机体不穿地");
    if (mode == flight::Mode::Angle) {
        CHECK(maxAzimuthDeg < 40.0, "角度模式：机体始终在画面里（方位角不到半视场 45°）");
        CHECK(maxElevationDeg < 25.0, "角度模式：机体始终在画面里（俯仰角不到半视场 29°）");
    }
}

void testFrames(void) {
    CHECK(flight::toEngineDir(glm::dvec3(1.0, 0.0, 0.0)) == glm::dvec3(0.0, 0.0, 1.0), "换算：前是 +z");
    CHECK(flight::toEngineDir(glm::dvec3(0.0, 1.0, 0.0)) == glm::dvec3(-1.0, 0.0, 0.0), "换算：左是 −x");
    CHECK(flight::toEngineDir(glm::dvec3(0.0, 0.0, 1.0)) == glm::dvec3(0.0, -1.0, 0.0), "换算：上是 −y");
    const glm::dvec3 p = flight::toEnginePos(glm::dvec3(2.2, 0.0, -0.6), 0.9);
    CHECK(std::abs(p.z - 2.2 / 0.9) < 1e-12 && std::abs(p.y - 0.6 / 0.9) < 1e-12 && p.x == 0.0, "换算：位置按米每 u 缩放");
}

} // namespace

int main(void) {
    testFrames();
    testMixer();
    testHover();
    testClimb();
    testTopSpeed();
    testMotorLag();
    testBattery();
    testWind();
    testAngleMode();
    testManualMode();
    testTakeoff();
    testReplay();
    testProperty(flight::Mode::Angle, "角度模式");
    testProperty(flight::Mode::Manual, "手动模式");

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] flight: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("[PASS] flight: %d checks\n", g_checks);
    return 0;
}
