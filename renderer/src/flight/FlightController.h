#pragma once

// 飞控（C17）：把摇杆变成四个电机的推力。照真飞控分三层：
//   外环   角度模式里横滚和俯仰的杆量是目标倾角，比例控制给出目标角速度；手动模式里杆量直接是目标角速度
//   内环   角速度的 PID，输出三个力矩
//   混合   总推力和三个力矩变成四个电机的推力（torqueFromThrust 的逆），出界时等比缩放
//
// 角度模式：松杆自平；倾角最多 maxTiltDeg（两个轴合起来的量）；偏航率最多 yawRateDeg，和追尾相机的上限一样。
// 手动模式：横滚、俯仰的杆量是角速度（最多 manualRollPitchRateDeg），偏航最多 manualYawRateDeg，不自平。
// 大姿态下欧拉角有奇点，这一版不做翻滚。
// 油门在两种模式里都是直接的推力比例，没有定点悬停、没有定高：悬停要自己把油门稳在机体此刻电压下的悬停值上。
//
// 角度的约定（偏航、俯仰、横滚的内旋顺序拆四元数）：俯仰正 = 机头向下（向前飞），横滚正 = 右侧压下去（向右飞），
// 偏航正 = 机头向左转。角度模式的目标倾角直接取在机体的欧拉角上，没有解掉航向的耦合（边偏航边压杆时移动的
// 方向偏一点），是一个简化。拆欧拉角用 atan2 和 asin，所以跨平台只在最后一位上可能不同。

#include <array>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "flight/Quadrotor.h"

namespace flight {

struct Sticks {
    double roll = 0.0;       // −1（左）到 1（右）
    double pitch = 0.0;      // −1（机头抬起、后退）到 1（机头下压、前进）
    double yaw = 0.0;        // −1（右转）到 1（左转）
    double throttle = 0.0;   // 0 到 1，单个电机的推力比例
};

enum class Mode { Angle, Manual };

struct PidGains {
    double p = 0.0;
    double i = 0.0;
    double d = 0.0;
};

struct ControllerConfig {
    double maxTiltDeg = 35.0;                 // 角度模式的倾角上限
    double yawRateDeg = 45.0;                 // 角度模式的偏航率上限
    double manualRollPitchRateDeg = 200.0;    // 手动模式
    double manualYawRateDeg = 90.0;
    double angleP = 10.0;                     // 1/秒：角度差到目标角速度
    double maxRateDeg = 250.0;                // 外环给内环的目标角速度上限
    // 横滚、俯仰的内环，牛米每（弧度每秒）。电机滞后 0.05 秒下穿越约 32 弧度每秒，D 项在那里给约 47° 的超前。
    // 12 月 14 日扫过 8 组（/tmp 里的一次性程序，没有进仓库）：这一组 20° 的阶跃上升 124 毫秒、超调 1.3°。
    PidGains rateGains{ 0.15, 0.30, 0.005 };
    // 偏航靠反扭矩，权限小（悬停时最多 0.051 牛米），P 取横滚的四成。
    PidGains yawGains{ 0.06, 0.30, 0.0 };
    double integralClamp = 0.05;              // 牛米，积分项的上限；角速度阻尼在满杆时要 0.035
};

// 姿态拆成的欧拉角，弧度。
struct EulerAngles {
    double roll = 0.0;
    double pitch = 0.0;
    double yaw = 0.0;
};

EulerAngles eulerOf(const glm::dquat& attitude);

// 一层 PID。微分项用测量的差（目标跳变时没有冲击）；积分项有上限，饱和时不累加。
class Pid {
public:
    Pid(const PidGains& gains, double integralClamp);
    void reset(void);
    void freeze(void) { m_frozen = true; }
    double update(double error, double measurement, double dt);
    double integral(void) const { return m_integral; }

private:
    PidGains m_gains;
    double m_iClamp;
    double m_integral = 0.0;
    double m_prev = 0.0;
    bool m_first = true;
    bool m_frozen = false;
};

// 混合：总推力（牛）和机体系的力矩（牛米）变成四个电机的推力（牛）。有电机要出负的推力就夹到 0，
// 有电机超过它此刻的最大推力就四个一起等比缩小；两种情况都算饱和。
std::array<double, 4> mixThrust(double thrustTotal, const glm::dvec3& torque, const Quadrotor& quad, bool& saturated);

class FlightController {
public:
    explicit FlightController(const ControllerConfig& config = {}, Mode mode = Mode::Angle);

    void reset(void);
    void setMode(Mode mode) { m_mode = mode; }
    Mode mode(void) const { return m_mode; }
    const ControllerConfig& config(void) const { return m_config; }

    // 每个物理步调一次：返回四个电机的推力比例（0 到 1）。
    std::array<double, 4> command(const Quadrotor& quad, const Sticks& sticks);

    // 上一步的读数，给 HUD 和测试。
    EulerAngles target() const { return m_target; }
    EulerAngles angles() const { return m_angles; }
    glm::dvec3 rateTarget() const { return m_rateTarget; }
    glm::dvec3 torque() const { return m_torque; }
    bool saturated(void) const { return m_saturated; }

private:
    ControllerConfig m_config;
    Mode m_mode;
    Pid m_roll, m_pitch, m_yaw;
    EulerAngles m_target, m_angles;
    glm::dvec3 m_rateTarget{ 0.0 };
    glm::dvec3 m_torque{ 0.0 };
    bool m_saturated = false;
};

} // namespace flight
