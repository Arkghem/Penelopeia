#pragma once

// 飞行的输入（C17）：把按键的位和鼠标位移变成摇杆，交给 FlightSim。纯逻辑：不开窗口，时间由调用方给。
//
//   鼠标   当横滚和俯仰的虚拟摇杆：鼠标往右、往前推，摇杆往那边偏，手一停它自己回中。稳态的杆量正比于鼠标的
//          速度（stickPixels 是满杆时的像素每秒），所以慢慢移是轻推，甩一下是一下猛操作。
//          往右是横滚右压，往前推是机头下压（向前飞）。
//   W、S   油门加、减。没有定高：要一直照着悬停值调
//   A、D   偏航，左、右
//   R      重新起飞（渲染器里和重开一轮是同一件事）；M 切换角度和手动模式（渲染器里处理）
//
// 脚本的飞行（--script-flight，没有窗口时用）也在这里：一段定死的杆量，给测试和数据用。

#include <cstdint>

#include <glm/glm.hpp>

#include "flight/FlightSim.h"

namespace flight {

struct FlightInputConfig {
    double stickPixels = 1000.0;   // 鼠标每秒移这么多像素时杆量稳在 1
    double stickTau = 0.3;         // 秒，鼠标停下以后杆量回中的时间常数
    double throttleRate = 0.8;     // 每秒：W、S 改油门的速度（走完全程 1.25 秒）
    double throttleMin = 0.02;     // 油门的下限：电机不停转
};

class FlightInput {
public:
    explicit FlightInput(const FlightInputConfig& config = {});

    // 每拍一次。keys 是 wire::keys 的位，dx、dy 是这一拍里鼠标移动的像素数（向下为正）。
    Sticks update(double dt, uint16_t keys, float dx, float dy);

    // 重新起飞：摇杆回中，油门回到给定的值（一般是机体此刻的悬停值）。
    void reset(double throttle);
    void setThrottle(double throttle);
    Sticks sticks(void) const { return m_sticks; }
    // 鼠标摇杆此刻的位置，横滚、俯仰，−1 到 1。
    glm::dvec2 stick(void) const { return m_stick; }

private:
    FlightInputConfig m_config;
    Sticks m_sticks;
    glm::dvec2 m_stick{ 0.0 };
};

// 脚本的飞行：起飞、加速、巡航、左转半圈、飞回来、转到逆风、顶着风飞、刹车、落地，一共 44 秒。
// 油门跟着机体此刻的悬停值走（电压掉了悬停值会变），所以高度大体保得住。角度模式用的；手动模式的杆量是角速度，
// 这段脚本在手动模式下不成立。
class FlightScript {
public:
    // t 是从第一个神经帧上屏起的秒数。headingDeg 是机头的航向，windFromDeg 是风从哪个方向来（都是世界系里
    // 从 +x 起算、左转为正），hoverThrottle 是此刻的悬停油门。
    Sticks at(double t, double headingDeg, double windFromDeg, double hoverThrottle) const;
    // 这段脚本有多长（秒）。
    static double durationSeconds(void) { return 44.0; }
};

} // namespace flight
