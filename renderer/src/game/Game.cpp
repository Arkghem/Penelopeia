#include "game/Game.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// 这个文件在 CMake 里关了乘加合并（-ffp-contract=off）：布局里的距离都按平方比，只用到乘、加和比较，
// 再加上只做整数运算的随机数，同一个种子在 Mac 和 Linux 上摆出来的信标逐位相同。开方和三角函数
// （不同平台的 libm 可能差最后一位）只用在给人看的量上，不参与布局。

namespace game {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGlowPeriod = 2.5;      // 顶部亮带呼吸的周期，秒

double toDeg(double rad) { return rad * 180.0 / kPi; }

// 折到 [0, 360)
double wrap360(double deg) {
    double d = std::fmod(deg, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d;
}

// 折到 [−180, 180)：目标在视线左边还是右边，只看符号
double wrap180(double deg) {
    double d = std::fmod(deg + 180.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

double clamp01(double v) { return std::clamp(v, 0.0, 1.0); }

// splitmix64：状态是一个 64 位的整数，每一步都是整数运算，各个平台上一样
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : m_state(seed) {}

    uint64_t next() {
        uint64_t z = (m_state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // [0, 1)，53 位有效：整数换成 double 是精确的，乘 2 的幂也是精确的
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    uint64_t m_state;
};

// 客户端坐标里的一个水平方向换到地图坐标，归一。零向量按朝北算（调用方不该给）
glm::dvec2 directionInMap(double x, double z, const glm::dvec2& east, const glm::dvec2& north) {
    const double fx = x * east.x + z * east.y;
    const double fz = x * north.x + z * north.y;
    const double length = std::sqrt(fx * fx + fz * fz);
    if (!(length > 1e-12)) {
        return glm::dvec2(0.0, 1.0);
    }
    return glm::dvec2(fx / length, fz / length);
}

// 视线的水平方向
glm::dvec2 forwardInMap(const View& view, const glm::dvec2& east, const glm::dvec2& north) {
    return directionInMap(view.forwardX, view.forwardZ, east, north);
}

void checkRules(const Rules& rules) {
    if (rules.signalBars <= 0 || !(rules.signalRadius > 0.0) || !(rules.timeLimit > 0.0)) {
        throw std::invalid_argument("Game：信号计的格数、信号半径和限时都要是正的");
    }
}

} // namespace

Layout layoutForSeed(uint64_t seed, const Rules& rules) {
    if (rules.beaconCount == 0) {
        throw std::invalid_argument("layoutForSeed：至少要有一个信标");
    }
    if (!(rules.beaconMinDistance >= 0.0) || !(rules.beaconMinDistance <= rules.beaconMaxDistance)) {
        throw std::invalid_argument("layoutForSeed：信标离落点的距离要满足 0 <= 最小 <= 最大");
    }
    Layout layout;
    layout.seed = seed;
    SplitMix64 rng(seed);
    std::vector<glm::dvec3> candidates(rules.beaconCount);
    const double min2 = rules.beaconMinDistance * rules.beaconMinDistance;
    const double max2 = rules.beaconMaxDistance * rules.beaconMaxDistance;
    const double separation2 = rules.beaconMinSeparation * rules.beaconMinSeparation;

    // 逐个放：在前面几个已经放好的前提下，这一个要离它们都够远
    const auto tryPlace = [&](size_t index) {
        for (int attempt = 0; attempt < 64; ++attempt) {
            // 在 [−最大, 最大] 的正方形里均匀取一点，落在圆环里的才要
            const double x = rules.beaconMaxDistance * (2.0 * rng.uniform() - 1.0);
            const double z = rules.beaconMaxDistance * (2.0 * rng.uniform() - 1.0);
            const double r2 = x * x + z * z;
            if (r2 < min2 || r2 > max2) {
                continue;
            }
            bool apart = true;
            for (size_t j = 0; j < index; ++j) {
                const double dx = x - candidates[j].x;
                const double dz = z - candidates[j].z;
                if (dx * dx + dz * dz < separation2) {
                    apart = false;
                    break;
                }
            }
            if (apart) {
                candidates[index] = glm::dvec3(x, rules.groundHeight, z);
                return true;
            }
        }
        return false;
    };

    for (int round = 0; round < 64; ++round) {
        bool placed = true;
        for (size_t i = 0; i < rules.beaconCount && placed; ++i) {
            placed = tryPlace(i);
        }
        if (placed) {
            layout.positions = candidates;
            return layout;
        }
    }

    // 兜底：均分圆周，都放在最远处。默认的规则下走不到这里（测试盯着）
    layout.fallback = true;
    layout.positions.clear();
    for (size_t i = 0; i < rules.beaconCount; ++i) {
        const double angle = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(rules.beaconCount);
        layout.positions.push_back(glm::dvec3(rules.beaconMaxDistance * std::sin(angle), rules.groundHeight,
                                              rules.beaconMaxDistance * std::cos(angle)));
    }
    return layout;
}

Game::Game(uint64_t seed, const Rules& rules) : m_rules(rules) {
    checkRules(m_rules);
    restart(seed);
}

Game::Game(uint64_t seed, std::vector<glm::dvec3> beaconPositions, const Rules& rules) : m_rules(rules) {
    checkRules(m_rules);
    if (beaconPositions.empty()) {
        throw std::invalid_argument("Game：至少要有一个信标");
    }
    m_seed = seed;
    m_layout.seed = seed;
    m_layout.positions = std::move(beaconPositions);
    m_layout.fallback = false;
    resetRound();
}

void Game::restart(uint64_t seed) {
    m_seed = seed;
    m_layout = layoutForSeed(seed, m_rules);
    resetRound();
}

// 一局归零：没开始、没定位、没有轨迹。布局不动
void Game::resetRound() {
    m_phase = Phase::Armed;
    m_startTime = 0.0;
    m_lastFixNow = -1.0;
    m_winNow = -1.0;
    m_home = glm::dvec2(0.0);
    m_north = glm::dvec2(0.0, 1.0);
    m_lastPosition = glm::dvec2(0.0);
    m_fixHeld = false;
    m_fixed.assign(m_layout.positions.size(), false);
    m_fixedAfter.assign(m_layout.positions.size(), 0.0);
    m_trail.clear();
    m_signalWindow.clear();
    m_distanceWalked = 0.0;
    m_observation = Observation{};
    m_observation.beacons.assign(m_layout.positions.size(), BeaconView{});
}

void Game::start(const View& view, double nowSeconds) {
    if (m_phase != Phase::Armed) {
        return;
    }
    m_home = glm::dvec2(view.x, view.z);
    const double length = std::sqrt(view.forwardX * view.forwardX + view.forwardZ * view.forwardZ);
    m_north = length > 1e-12 ? glm::dvec2(view.forwardX / length, view.forwardZ / length) : glm::dvec2(0.0, 1.0);
    m_startTime = nowSeconds;
    m_lastFixNow = -1.0;
    m_winNow = -1.0;
    m_lastPosition = glm::dvec2(0.0);
    m_distanceWalked = 0.0;
    m_trail.clear();
    m_signalWindow.clear();
    m_trail.push_back(TrailPoint{ 0.0f, 0.0f, static_cast<float>(signalAt(0.0, 0.0)) });   // 出发点
    m_phase = Phase::Playing;
}

// 地图上这一点收得到多强的信号：离最近一个没定位的信标
double Game::signalAt(double mapX, double mapZ) const {
    double best = 0.0;
    for (size_t i = 0; i < m_layout.positions.size(); ++i) {
        if (m_fixed[i]) {
            continue;
        }
        const double dx = m_layout.positions[i].x - mapX;
        const double dz = m_layout.positions[i].z - mapZ;
        best = std::max(best, clamp01(1.0 - std::sqrt(dx * dx + dz * dz) / m_rules.signalRadius));
    }
    return best;
}

glm::dvec2 Game::mapOf(double x, double z) const {
    const glm::dvec2 east(m_north.y, -m_north.x);      // 北的右边
    const glm::dvec2 d(x - m_home.x, z - m_home.y);
    return glm::dvec2(d.x * east.x + d.y * east.y, d.x * m_north.x + d.y * m_north.y);
}

glm::dvec3 Game::homeWorld() const {
    return glm::dvec3(m_home.x, 0.0, m_home.y);
}

glm::dvec3 Game::beaconWorld(size_t index) const {
    const glm::dvec3& p = m_layout.positions.at(index);
    const glm::dvec2 east(m_north.y, -m_north.x);
    return glm::dvec3(m_home.x + east.x * p.x + m_north.x * p.z, p.y,
                      m_home.y + east.y * p.x + m_north.y * p.z);
}

const Observation& Game::observation() const { return m_observation; }
const Layout& Game::layout() const { return m_layout; }
const Rules& Game::rules() const { return m_rules; }
uint64_t Game::seed() const { return m_seed; }
const std::vector<TrailPoint>& Game::trail() const { return m_trail; }

// 把这一拍玩家和信标的关系算出来，填进 m_observation。定位和胜负不在这里
void Game::observe(const View& view, bool telescope, double nowSeconds) {
    Observation& o = m_observation;
    const glm::dvec2 east(m_north.y, -m_north.x);
    const glm::dvec2 p = mapOf(view.x, view.z);
    const glm::dvec2 forward = forwardInMap(view, east, m_north);
    // 画面此刻的朝向：信标在不在画面里按它判。没给就是视线
    const glm::dvec2 seen = view.hasViewForward ? directionInMap(view.viewForwardX, view.viewForwardZ, east, m_north)
                                                : forward;
    const double seenHeadingDeg = wrap360(toDeg(std::atan2(seen.x, seen.y)));
    const bool running = m_phase == Phase::Playing;
    const bool ended = m_phase == Phase::Won || m_phase == Phase::Lost;
    const double sinceStart = running || ended ? std::max(0.0, nowSeconds - m_startTime) : nowSeconds;

    o.phase = m_phase;
    o.mapX = p.x;
    o.mapZ = p.y;
    o.headingDeg = wrap360(toDeg(std::atan2(forward.x, forward.y)));

    if (running) {
        const glm::dvec2 step = p - m_lastPosition;
        m_distanceWalked += std::sqrt(step.x * step.x + step.y * step.y);
        m_lastPosition = p;
        o.elapsed = sinceStart;
        // 走出够远才落一个点，带着这一刻的信号
        if (m_trail.size() < m_rules.trailMaxPoints) {
            const bool far = m_trail.empty() ||
                             std::sqrt((p.x - m_trail.back().x) * (p.x - m_trail.back().x) +
                                       (p.y - m_trail.back().z) * (p.y - m_trail.back().z)) >= m_rules.trailSpacing;
            if (far) {
                m_trail.push_back(TrailPoint{ static_cast<float>(p.x), static_cast<float>(p.y),
                                              static_cast<float>(signalAt(p.x, p.y)) });
            }
        }
    }
    // 没开始是 0；结束以后停在那儿
    o.remaining = std::max(0.0, m_rules.timeLimit - o.elapsed);
    o.distanceWalked = m_distanceWalked;
    o.fixPulseAge = m_lastFixNow >= 0.0 ? std::max(0.0, nowSeconds - m_lastFixNow) : -1.0;
    o.winPulseAge = m_winNow >= 0.0 ? std::max(0.0, nowSeconds - m_winNow) : -1.0;

    o.signal = 0.0;
    o.signalMax = m_rules.signalBars;
    o.allFixed = true;
    o.fixPrompt = false;
    o.nearestPromptDist = -1.0;
    for (size_t i = 0; i < m_layout.positions.size(); ++i) {
        const glm::dvec3& b = m_layout.positions[i];
        BeaconView& v = o.beacons[i];
        const double dx = b.x - p.x;
        const double dz = b.z - p.y;
        v.distance = std::sqrt(dx * dx + dz * dz);
        v.bearingDeg = wrap180(toDeg(std::atan2(dx, dz)) - o.headingDeg);
        v.seenBearingDeg = wrap180(toDeg(std::atan2(dx, dz)) - seenHeadingDeg);
        v.mapX = b.x;
        v.mapZ = b.z;
        v.fixed = m_fixed[i];
        v.fixedAfter = m_fixedAfter[i];
        v.color = v.fixed ? kFixedColor : kBeaconColor;
        if (ended) {
            v.alpha = 1.0;                        // 输赢都亮出全部信标
        } else if (!running) {
            v.alpha = 0.0;
        } else {
            double alpha = 0.0;
            if (v.distance < m_rules.revealDistance) {
                const double fade = m_rules.revealFade > 0.0 ? m_rules.revealFade : 1.0;
                alpha = clamp01((m_rules.revealDistance - v.distance) / fade);
            }
            // C14 望远镜开镜：视野中心锥角内的远距信标在 32 u 内隐约显形，鼓励远眺画面确认方位
            if (telescope && v.distance < m_rules.telescopeRevealDistance &&
                std::abs(v.seenBearingDeg) < m_rules.telescopeHalfAngleDeg) {
                const double teleFade = m_rules.telescopeRevealFade > 0.0 ? m_rules.telescopeRevealFade : 1.0;
                alpha = std::max(alpha, clamp01((m_rules.telescopeRevealDistance - v.distance) / teleFade));
            }
            v.alpha = alpha;
        }
        v.canFix = running && !v.fixed && v.distance < m_rules.fixDistance &&
                   std::abs(v.seenBearingDeg) < m_rules.fixHalfAngleDeg;
        if (v.canFix) {
            o.fixPrompt = true;
            if (o.nearestPromptDist < 0.0 || v.distance < o.nearestPromptDist) {
                o.nearestPromptDist = v.distance;
            }
        }
        // 亮带呼吸；定位了的亮着不呼吸
        v.glow = v.fixed ? 1.0f
                         : static_cast<float>(0.5 + 0.5 * std::sin(2.0 * kPi * sinceStart / kGlowPeriod));
        if (!v.fixed) {
            o.allFixed = false;
            o.signal = std::max(o.signal, clamp01(1.0 - v.distance / m_rules.signalRadius));
        }
    }
    o.signalBars = std::clamp(static_cast<int>(std::floor(o.signal * static_cast<double>(m_rules.signalBars) + 0.5)),
                              0, m_rules.signalBars);

    // 信号趋势：约 0.6 s 滑动窗口内信号变强（+1）还是变弱（-1），全部定位或静止时为 0
    if (running && !o.allFixed) {
        m_signalWindow.emplace_back(sinceStart, o.signal);
        while (m_signalWindow.size() > 2 && sinceStart - m_signalWindow.front().first > 0.7) {
            m_signalWindow.pop_front();
        }
        if (m_signalWindow.size() >= 2 && sinceStart - m_signalWindow.front().first >= 0.25) {
            const double ds = o.signal - m_signalWindow.front().second;
            o.signalTrend = ds > 0.008 ? 1 : (ds < -0.008 ? -1 : 0);
        } else {
            o.signalTrend = 0;
        }
    } else {
        o.signalTrend = 0;
    }

    o.homeDistance = std::sqrt(p.x * p.x + p.y * p.y);
    o.atHome = o.homeDistance < m_rules.homeRadius;
    o.homeBearingDeg = o.homeDistance > 1e-9 ? wrap180(toDeg(std::atan2(-p.x, -p.y)) - o.headingDeg) : 0.0;
}

const Observation& Game::update(const View& view, const Input& input, double nowSeconds) {
    const bool pressed = input.fixHeld && !m_fixHeld;
    m_fixHeld = input.fixHeld;

    if (m_phase == Phase::Armed) {
        observe(view, input.telescope, nowSeconds);                 // 只跟着记位置：不计时，不能定位
        return m_observation;
    }
    if (m_phase == Phase::Playing) {
        observe(view, input.telescope, nowSeconds);
        // 限时先判：过了限时的那一拍不能再定位
        if (m_observation.elapsed > m_rules.timeLimit) {
            m_phase = Phase::Lost;
        } else {
            if (pressed) {
                for (size_t i = 0; i < m_fixed.size(); ++i) {
                    if (m_observation.beacons[i].canFix) {
                        m_fixed[i] = true;
                        m_fixedAfter[i] = m_observation.elapsed;
                        m_lastFixNow = nowSeconds;
                        m_signalWindow.clear();      // 换下一个目标信标，清掉旧趋势窗口避免误报远离
                        break;                       // 一拍只定位一个
                    }
                }
                observe(view, input.telescope, nowSeconds);         // 定位改了信号和颜色，重算一遍再判胜负
            }
            if (m_observation.allFixed && m_observation.atHome) {
                m_phase = Phase::Won;
                m_winNow = nowSeconds;
            }
        }
        if (m_phase != Phase::Playing) {
            m_observation.phase = m_phase;         // 判定不再变，elapsed 停在这一拍
            m_observation.winPulseAge = m_winNow >= 0.0 ? std::max(0.0, nowSeconds - m_winNow) : -1.0;
            for (BeaconView& v : m_observation.beacons) {
                v.alpha = 1.0;
                v.canFix = false;
            }
            m_observation.fixPrompt = false;
            m_observation.nearestPromptDist = -1.0;
            m_observation.signalTrend = 0;
            m_observation.remaining = std::max(0.0, m_rules.timeLimit - m_observation.elapsed);
        }
        return m_observation;
    }
    // 结束以后：位置和亮带还跟着玩家走，判定、用时和走过的路不变
    const double frozen = m_observation.elapsed;
    const double walked = m_observation.distanceWalked;
    observe(view, input.telescope, nowSeconds);
    m_observation.elapsed = frozen;
    m_observation.remaining = std::max(0.0, m_rules.timeLimit - frozen);
    m_observation.distanceWalked = walked;
    return m_observation;
}

} // namespace game
