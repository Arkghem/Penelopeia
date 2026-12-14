// C17 飞控增益的扫参（12 月 14 日）：八组增益下角度模式的阶跃指标，定下默认的那一组。
// 确定性模拟，和计时无关。对着构建好的飞行库链接、运行：
//     c++ -std=c++20 -O2 -I renderer/src -I /opt/homebrew/include \
//         data/metrics/2026-12-14_C17_flight/gain_sweep.cpp renderer/build/libpenelopeia_flight.a -o /tmp/gain_sweep
//     /tmp/gain_sweep
// 前两列以外的量：t10-90 是 20° 阶跃从 2° 到 18° 的毫秒数；"峰值" 是超过 20° 的度数；e@0.3、e@0.6 是 0.3 秒、
// 0.6 秒时离 20° 还差的度数（负是超调过去了）；两杆峰是横滚和俯仰同时满杆时合起来的倾角的峰值；
// 自平是从 30° 松杆到 0.5° 以内用的毫秒数；手动是手动模式横滚满杆 0.5 秒后的转速（°/秒）。
// 偏航的增益在这张表里不出现（横滚、俯仰的 1.8 倍和 2 倍只影响偏航）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <glm/gtc/quaternion.hpp>
#include "flight/FlightSim.h"

using namespace flight;

int main() {
    const double tilt = glm::radians(35.0);
    struct Gains { double angleP, p, i, d, clamp; };
    const Gains sets[] = {
        {8.0, 0.05, 0.15, 0.001, 0.02},
        {8.0, 0.05, 0.15, 0.001, 0.05},
        {8.0, 0.08, 0.20, 0.002, 0.05},
        {10.0, 0.10, 0.25, 0.003, 0.05},
        {6.0, 0.08, 0.20, 0.003, 0.05},
        {12.0, 0.12, 0.30, 0.004, 0.05},
        {8.0, 0.10, 0.25, 0.004, 0.05},
        {10.0, 0.15, 0.30, 0.005, 0.05},
    };
    std::printf("%-34s %8s %8s %8s %8s %8s %8s %8s\n", "angleP p i d clamp", "t10-90", "峰值°", "e@0.3", "e@0.6",
                "两杆峰", "自平", "手动");
    for (const Gains& g : sets) {
        Params p; p.internalResistance = 0; p.capacityAh = 1e15;
        ControllerConfig cc; cc.angleP = g.angleP; cc.rateGains = {g.p, g.i, g.d}; cc.yawGains = {g.p * 1.8, g.i * 2, 0.0};
        cc.integralClamp = g.clamp;
        Quadrotor q(p);
        FlightController c(cc, Mode::Angle);
        Sticks s; s.roll = 20.0 / 35.0; s.throttle = q.hoverThrottle();
        double peak = 0, t10 = -1, t90 = -1, e03 = 0, e06 = 0;
        for (int i = 1; i <= 600; ++i) {
            q.step(c.command(q, s), glm::dvec3(0));
            double r = glm::degrees(eulerOf(q.state().attitude).roll);
            if (t10 < 0 && r >= 2.0) t10 = i;
            if (t90 < 0 && r >= 18.0) t90 = i;
            peak = std::max(peak, r);
            if (i == 300) e03 = 20.0 - r;
            if (i == 600) e06 = 20.0 - r;
        }
        // 两杆满杆
        q.reset(); c.reset();
        Sticks f; f.roll = 1; f.pitch = 1; f.throttle = 0.6;
        double two = 0;
        for (int i = 0; i < 3000; ++i) {
            q.step(c.command(q, f), glm::dvec3(0));
            EulerAngles e = eulerOf(q.state().attitude);
            two = std::max(two, std::hypot(glm::degrees(e.roll), glm::degrees(e.pitch)));
        }
        // 自平：30° 松杆到 0.5° 用多久
        q.reset(); c.reset();
        q.state().attitude = glm::angleAxis(glm::radians(30.0), glm::dvec3(1, 0, 0));
        Sticks z; z.throttle = q.hoverThrottle();
        int levelMs = -1;
        for (int i = 1; i <= 3000; ++i) {
            q.step(c.command(q, z), glm::dvec3(0));
            if (std::abs(glm::degrees(eulerOf(q.state().attitude).roll)) < 0.5) { levelMs = i; break; }
        }
        // 手动：横滚满杆 0.5 秒后的转速
        Params pg = p; pg.groundZ = -1e6;
        Quadrotor qm(pg); FlightController cm(cc, Mode::Manual);
        Sticks m; m.roll = 1; m.throttle = qm.hoverThrottle();
        for (int i = 0; i < 500; ++i) qm.step(cm.command(qm, m), glm::dvec3(0));
        char name[64]; std::snprintf(name, sizeof name, "%.0f %.2f %.2f %.3f %.2f", g.angleP, g.p, g.i, g.d, g.clamp);
        std::printf("%-34s %8.0f %8.1f %8.3f %8.3f %8.2f %8d %8.1f\n", name, (t90 - t10) * 1.0, peak - 20.0, e03, e06,
                    two, levelMs, glm::degrees(qm.state().omega.x));
    }
    return 0;
}
