#pragma once

// 风（C17）：定常风加阵风，按种子确定。
//
// 定常风沿一个由种子给的水平方向。阵风是两列周期不同（7.3 秒、13.1 秒）的三角波，各有自己的方向，合起来的
// 模长不超过 gustMps；第二列带一点竖直分量。sample() 里只有加减乘除和 floor，所以同一段飞行里风是逐位可重复的；
// 方向的 cos、sin 只在构造时算一次。
//
// 包线：风把地速往上推，所以极速按“定常风加阵风的幅度”扣掉，见 FlightConfig::topSpeedMps()。

#include <cstdint>

#include <glm/glm.hpp>

namespace flight {

struct WindConfig {
    bool enabled = true;
    uint32_t seed = 1;
    double steadyMps = 0.6;         // 米每秒，定常风
    double gustMps = 0.3;           // 米每秒，阵风的幅度上限
    double periodA = 7.3;           // 秒
    double periodB = 13.1;          // 秒
    double verticalFraction = 0.15; // 第二列阵风里竖直分量占的份额
};

class WindField {
public:
    explicit WindField(const WindConfig& config = {});

    void setEnabled(bool enabled) { m_config.enabled = enabled; }
    bool enabled(void) const { return m_config.enabled; }
    const WindConfig& config(void) const { return m_config; }

    // 时刻 t（秒）的风速，世界系，米每秒。关着时是零向量（种子和相位不动，打开接着吹）。
    glm::dvec3 sample(double t) const;

    // 风速的模长上限：定常风加阵风的幅度。和开不开无关，给包线用。
    double maxMps(void) const { return m_config.steadyMps + m_config.gustMps; }
    glm::dvec3 steadyDirection(void) const { return m_steadyDir; }

private:
    WindConfig m_config;
    glm::dvec3 m_steadyDir{ 1.0, 0.0, 0.0 };
    glm::dvec3 m_gustDirA{ 0.0, 1.0, 0.0 };
    glm::dvec3 m_gustDirB{ 1.0, 0.0, 0.0 };
    double m_phaseA = 0.0;
    double m_phaseB = 0.0;
};

} // namespace flight
