#include "flight/Wind.h"

#include <algorithm>
#include <cmath>

namespace flight {

namespace {

constexpr double kPi = 3.14159265358979323846;

// splitmix64：步进一次，返回 [0, 1) 上的双精度数。只用整数运算和一次乘法，各平台逐位相同。
double nextUnit(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// 周期 1、幅度 −1 到 1 的三角波。
double triangleWave(double x) {
    const double f = x - std::floor(x);
    if (f < 0.25) {
        return 4.0 * f;
    }
    if (f < 0.75) {
        return 2.0 - 4.0 * f;
    }
    return 4.0 * f - 4.0;
}

} // namespace

WindField::WindField(const WindConfig& config) : m_config(config) {
    uint64_t state = (static_cast<uint64_t>(config.seed) << 32) | 0x77696e64ull;
    const double a = 2.0 * kPi * nextUnit(state);
    const double b = 2.0 * kPi * nextUnit(state);
    const double c = 2.0 * kPi * nextUnit(state);
    const double up = std::clamp(config.verticalFraction, 0.0, 1.0);
    const double flat = std::sqrt(std::max(1.0 - up * up, 0.0));
    m_steadyDir = glm::dvec3(std::cos(a), std::sin(a), 0.0);
    m_gustDirA = glm::dvec3(std::cos(b), std::sin(b), 0.0);
    m_gustDirB = glm::dvec3(std::cos(c) * flat, std::sin(c) * flat, up);
    m_phaseA = nextUnit(state);
    m_phaseB = nextUnit(state);
}

glm::dvec3 WindField::sample(double t) const {
    if (!m_config.enabled) {
        return glm::dvec3(0.0);
    }
    const double gA = triangleWave(t / std::max(m_config.periodA, 0.1) + m_phaseA);
    const double gB = triangleWave(t / std::max(m_config.periodB, 0.1) + m_phaseB);
    // 两列各占幅度的一半：模长最多是 gustMps。
    return m_steadyDir * m_config.steadyMps +
           (m_gustDirA * gA + m_gustDirB * gB) * (0.5 * m_config.gustMps);
}

} // namespace flight
