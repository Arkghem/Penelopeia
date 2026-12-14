#pragma once

// 四旋翼的刚体动力学（C17，提案第四版）。纯数学：不开窗口、不用 GPU，定步长。
//
// 坐标：飞行的世界系 x 前、y 左、z 上，单位米；机体系同样的轴，原点在重心，x 是机头。和引擎的基准
// （x 右、y 下、z 前，u）之间的换算只在 ChaseCamera 里做一次。
//
// 模型照真飞控模拟器（Betaflight、SimpleFc 这一类）的物理：
//   推力      每个电机的推力和转速的平方成正比；电机转速有一阶滞后，给了油门不是立刻到
//   力矩      滚转和俯仰来自差动推力乘力臂；偏航来自反扭矩（对角的一组正转、另一组反转）
//   阻力      线性加二次，在机体系里各向异性（顶着桨平面比顺着大得多）；角速度也有阻尼
//   电池      开路电压减内阻上的压降，电流按动量理论估；电压低了最大推力跟着小
//   地面      一张水平的平面 z = groundZ：碰到它竖直速度归零，水平速度被摩擦吃掉
//
// 数值：半隐式欧拉，四元数积分以后归一。一步里只有加减乘除和开方（三角函数只在 forEnvelope 和飞控里），
// 所以参数和输入定了，同一段飞行在同一条平台上逐位重放。
//
// 电机的布局（从上往下看，x 是机头）：
//     3（前左，逆时针）   0（前右，顺时针）
//     2（后左，顺时针）   1（后右，逆时针）

#include <array>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace flight {

constexpr double kGravity = 9.80665;        // 米每秒平方
constexpr double kStepSeconds = 0.001;      // 定步长
constexpr double kGroundBelow = 1.0;        // 默认的地面在悬停高度（z = 0）下方这么多米

struct Params {
    double mass = 0.65;              // 千克
    double armLength = 0.22;         // 米，轴距（相对的两个电机之间的距离）
    double maxThrust = 4.5;          // 牛，单个电机在额定电压下的最大推力（推重比 2.8）
    double motorTau = 0.05;          // 秒，电机转速的一阶滞后
    double torqueToThrust = 0.016;   // 米，反扭矩除以推力
    double inertiaXX = 0.0025;       // 千克平方米
    double inertiaYY = 0.0025;
    double inertiaZZ = 0.0045;
    // 阻力在机体系里：F_i = −(c1_i + c2_i·|v|)·v_i，v 是空气相对速度。顶着桨平面（z）比顺着（x、y）大。
    double dragLinearXY = 0.05;      // 千克每秒
    double dragLinearZ = 0.2;
    double dragQuadXY = 0.41;        // 千克每米
    double dragQuadZ = 1.23;
    double dragAnisotropy = 3.0;     // c2z / c2xy
    double angularDrag = 0.01;       // 牛米秒，角速度的阻尼
    double groundZ = -kGroundBelow;  // 米，地面的高度
    double cruiseThrust = 13.0;      // 牛，forEnvelope 定倾角平飞要的总推力
    // 电池：锂电池组的单节电压、内阻和容量
    double cells = 4.0;
    double cellMinVolts = 3.3;
    double cellMaxVolts = 4.2;
    double internalResistance = 0.03;    // 欧姆，整组
    double capacityAh = 1.3;
    // 电流的估算：动量理论的诱导功率除以效率，再加航电
    double propRadius = 0.0635;      // 米
    double airDensity = 1.225;
    double propEfficiency = 0.55;
    double avionicsWatts = 1.0;

    double nominalVolts(void) const { return cells * cellMaxVolts; }

    // 按包线定阻力：机体的极速取相机上限的九成。vTopMps 是极速（米每秒），maxTiltRad 是机体的最大倾角。
    // 定倾角平飞的稳态里，水平阻力等于重力的水平分量 mg·tan(倾角)，所以
    //   c2xy = (m·g·tan(倾角) − c1xy·v) / v²，c2z = 各向异性比 × c2xy，
    // 和各向异性无关（多出来的阻力垂直于速度，推力自己吸收）；但各向异性决定要多少推力，记在 cruiseThrust 里，
    // 它必须小于 4 × maxThrust。默认值就是 forEnvelope(3.24, 35°)。
    static Params forEnvelope(double vTopMps, double maxTiltRad);
};

struct State {
    glm::dvec3 position{ 0.0 };              // 米，世界系
    glm::dvec3 velocity{ 0.0 };              // 米每秒，世界系
    glm::dquat attitude{ 1.0, 0.0, 0.0, 0.0 };   // 机体系到世界系
    glm::dvec3 omega{ 0.0 };                 // 弧度每秒，机体系的角速度
    std::array<double, 4> motor{ 0.0, 0.0, 0.0, 0.0 };   // 电机的转速，0 到 1（额定电压下的最大转速是 1）
    double batteryAh = 1.3;                  // 电池还剩多少安时
};

// 四个电机的推力（牛）合成的总力矩（机体系，牛米）。FlightController 的混合器是它的逆。
glm::dvec3 torqueFromThrust(const std::array<double, 4>& thrust, const Params& params);

// 电机到机体重心的力臂（米）：轴距除以 2√2。
double armDistance(const Params& params);

// 一步一步地推。电机指令是四个 0 到 1 的推力比例（FlightController 混合以后给的，1 是此刻电压下这个电机的
// 最大推力），风是世界系里的风速（米每秒）。
class Quadrotor {
public:
    explicit Quadrotor(const Params& params = {});

    // 悬停在原点：电机已经在悬停的转速上，电池满电。
    void reset(void);

    // 走一步（kStepSeconds）。
    void step(const std::array<double, 4>& motorCommands, const glm::dvec3& wind);

    State& state(void) { return m_state; }
    const State& state(void) const { return m_state; }
    const Params& params(void) const { return m_params; }

    // 此刻电压下单个电机能出的最大推力（牛）。电压用的是上一步算出来的。
    double maxThrustNow(void) const { return m_params.maxThrust * m_voltageFactor; }
    // 端电压（伏）和电流（安），上一步的。
    double volts(void) const { return m_volts; }
    double amps(void) const { return m_amps; }
    // 四个电机上一步一共出了多少推力（牛）。
    double thrust(void) const { return m_thrust; }
    // 悬停要的推力比例：总推力等于重力时，单个电机出它此刻最大推力的多少。
    double hoverThrottle(void) const;

    // 空气的相对速度在机体系里的分量（米每秒），给 HUD 和测试看。
    glm::dvec3 bodyAirspeed(const glm::dvec3& wind) const;

private:
    Params m_params;
    State m_state;
    double m_volts = 16.8;
    double m_amps = 0.0;
    double m_voltageFactor = 1.0;    // （端电压 / 额定电压）的平方
    double m_thrust = 0.0;
};

} // namespace flight
