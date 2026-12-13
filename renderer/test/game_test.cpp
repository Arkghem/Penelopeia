// game_test：游戏状态的单元测试（提案第三版“梦里的测绘”的规则）。不开窗口、不用 GPU，时间、位置和
// 按键都由测试给。
//
//   1. 布局：按种子放的三个信标离落点 20 到 45 u、彼此至少 25 u；同一个种子两次摆出来逐位相同；
//      种子 1 的摆法钉住了具体的数（换平台时对这一个）；条件不可能满足时用兜底
//   2. 信号计：s = 1 − d/60，四舍五入成 8 格；只看最近一个没定位的；都定位了是 0
//   3. 显形：20 u 以外不显形，20 到 16 u 线性升到 1；没开始不显形；结束以后全部显形
//   4. 定位：4 u 以内、水平夹角小于 40°；按住只算一次；一拍只定位一个；没开始不能定位
//   5. 赢：三个都定位、回到落点 6 u 以内；输：过了 150 秒；结束以后判定、用时和走过的路不再变
//   6. 重开：换种子，全部归零
//   7. 轨迹：每走出 0.5 u 落一个点，带着那一刻的信号；走过的距离累加
//   8. 重放：同一条脚本喂两遍，结果逐位相同；这条脚本是一局赢的
//   9. 坐标换算：朝向和方位差；落点不在原点、出发不朝北时，地图坐标和客户端坐标互化
//  10. 视野按画面的朝向算：画面比视线慢，信标画进画面了才能定位；不给画面的朝向时按视线
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <vector>

#include <glm/glm.hpp>

#include "game/Game.h"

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

bool near(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) <= eps;
}

template <typename Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// 站在 (x, z)，朝向 heading 度（从北量起、向右为正）
game::View at(double x, double z, double headingDeg) {
    const double h = headingDeg * kPi / 180.0;
    return game::View{ x, z, std::sin(h), std::cos(h) };
}

// 从 from 看向 to 的朝向（度）
double headingTo(double fromX, double fromZ, double toX, double toZ) {
    return std::atan2(toX - fromX, toZ - fromZ) * 180.0 / kPi;
}

using Positions = std::vector<glm::dvec3>;

const Positions kOne{ { 0.0, 0.0, 30.0 } };                               // 北 30 u
const Positions kTwo{ { 0.0, 0.0, 30.0 }, { 40.0, 0.0, 0.0 } };           // 北 30、东 40
const Positions kPair{ { 0.0, 0.0, 30.0 }, { 1.5, 0.0, 30.5 } };          // 挨着的两个
const Positions kThree{ { 0.0, 0.0, 30.0 }, { 40.0, 0.0, 0.0 }, { 0.0, 0.0, -25.0 } };   // 北 30、东 40、南 25

double distance(const glm::dvec3& p, double x, double z) {
    return std::sqrt((p.x - x) * (p.x - x) + (p.z - z) * (p.z - z));
}

// 种子 1 的摆法：三个信标的 x、z 的位模式（16 进制的 0x 值），第一次跑的时候抄下来的。
// 布局的算法、舍入方式或者编译器的乘加合并变了，这一行会先发现；到了目标机器（Linux）上应当一模一样
constexpr std::array<uint64_t, 6> kGolden1{ 0x4017f65094a0ab4c, 0x40361ecfcabdb43e, 0x404531f3a40227d8,
                                           0xc01407dac430f217, 0xc0334de141e131a0, 0x403a75ae8a14ea3c };

// 走到信标跟前（朝落点那一侧 2 u 处）、面朝它、按一下 F：到位、按下、松开三拍。返回下一拍的时刻
double fixBeacon(game::Game& g, size_t index, double now) {
    const glm::dvec3 b = g.layout().positions[index];
    const double len = std::sqrt(b.x * b.x + b.z * b.z);
    const double ux = b.x / len;
    const double uz = b.z / len;
    const double sx = b.x - 2.0 * ux;
    const double sz = b.z - 2.0 * uz;
    const game::View stand = at(sx, sz, headingTo(sx, sz, b.x, b.z));
    g.update(stand, {}, now);
    g.update(stand, { true }, now + 0.02);
    g.update(stand, { false }, now + 0.04);
    return now + 0.06;
}

std::array<uint64_t, 6> bitsOf(const game::Layout& layout) {
    std::array<uint64_t, 6> out{};
    for (size_t i = 0; i < 3 && i < layout.positions.size(); ++i) {
        out[i * 2] = std::bit_cast<uint64_t>(layout.positions[i].x);
        out[i * 2 + 1] = std::bit_cast<uint64_t>(layout.positions[i].z);
    }
    return out;
}

// 一条脚本：去定位三个信标，回落点，赢了以后接着走。每拍 1/60 秒
std::vector<std::pair<game::View, game::Input>> script() {
    std::vector<std::pair<game::View, game::Input>> ticks;
    const auto walk = [&ticks](double fromX, double fromZ, double toX, double toZ, double heading, int count) {
        for (int i = 0; i < count; ++i) {
            const double t = static_cast<double>(i + 1) / count;
            ticks.push_back({ at(fromX + (toX - fromX) * t, fromZ + (toZ - fromZ) * t, heading), {} });
        }
    };
    walk(0, 0, 0, 27.6, 0.0, 300);                        // 去甲
    ticks.push_back({ at(0, 27.6, 0.0), { true } });
    ticks.push_back({ at(0, 27.6, 0.0), {} });
    walk(0, 27.6, 37.6, 0, 50.0, 500);                    // 去乙
    ticks.push_back({ at(37.6, 0, 0.0), { true } });      // 没对着它：定位不了
    ticks.push_back({ at(37.6, 0, 0.0), {} });
    ticks.push_back({ at(37.6, 0, 90.0), { true } });     // 转过来再按
    ticks.push_back({ at(37.6, 0, 90.0), {} });
    walk(37.6, 0, 0, -22.9, 200.0, 700);                  // 去丙
    ticks.push_back({ at(0, -22.9, 180.0), { true } });
    ticks.push_back({ at(0, -22.9, 180.0), {} });
    walk(0, -22.9, 0, 3, 20.0, 400);                      // 回落点：走进 6 u 的那一步就赢
    walk(0, 3, 5, 8, 300.0, 200);                        // 赢了以后接着走
    return ticks;
}

struct Digest {
    game::Phase phase = game::Phase::Armed;
    double elapsed = 0.0;
    double remaining = 0.0;
    int signalBars = 0;
    double signal = 0.0;
    double headingDeg = 0.0;
    double homeDistance = 0.0;
    double homeBearingDeg = 0.0;
    double distanceWalked = 0.0;
    std::vector<std::array<uint64_t, 2>> beacons;         // 每个信标：定位的时刻、颜色是不是绿的
    std::vector<std::array<uint32_t, 3>> trail;           // 轨迹的每个点
};

Digest runScript() {
    game::Game g(42, kThree);
    double now = 500.0;
    g.update(at(0, 0, 0), {}, now);                       // 没开始时先有一拍
    g.start(at(0, 0, 0), now);
    for (const auto& [view, input] : script()) {
        now += 1.0 / 60.0;
        g.update(view, input, now);
    }
    const game::Observation& o = g.observation();
    Digest d;
    d.phase = o.phase;
    d.elapsed = o.elapsed;
    d.remaining = o.remaining;
    d.signalBars = o.signalBars;
    d.signal = o.signal;
    d.headingDeg = o.headingDeg;
    d.homeDistance = o.homeDistance;
    d.homeBearingDeg = o.homeBearingDeg;
    d.distanceWalked = o.distanceWalked;
    for (const game::BeaconView& v : o.beacons) {
        d.beacons.push_back({ std::bit_cast<uint64_t>(v.fixedAfter), v.color == game::kFixedColor ? 1U : 0U });
    }
    for (const game::TrailPoint& p : g.trail()) {
        d.trail.push_back({ std::bit_cast<uint32_t>(p.x), std::bit_cast<uint32_t>(p.z),
                            std::bit_cast<uint32_t>(p.signal) });
    }
    return d;
}

bool sameDigest(const Digest& a, const Digest& b) {
    return a.phase == b.phase &&
           std::bit_cast<uint64_t>(a.elapsed) == std::bit_cast<uint64_t>(b.elapsed) &&
           std::bit_cast<uint64_t>(a.remaining) == std::bit_cast<uint64_t>(b.remaining) &&
           a.signalBars == b.signalBars && std::bit_cast<uint64_t>(a.signal) == std::bit_cast<uint64_t>(b.signal) &&
           std::bit_cast<uint64_t>(a.headingDeg) == std::bit_cast<uint64_t>(b.headingDeg) &&
           std::bit_cast<uint64_t>(a.homeDistance) == std::bit_cast<uint64_t>(b.homeDistance) &&
           std::bit_cast<uint64_t>(a.homeBearingDeg) == std::bit_cast<uint64_t>(b.homeBearingDeg) &&
           std::bit_cast<uint64_t>(a.distanceWalked) == std::bit_cast<uint64_t>(b.distanceWalked) &&
           a.beacons == b.beacons && a.trail == b.trail;
}

} // namespace

int main() {
    const game::Rules rules;

    // ---- 1. 布局 ----
    {
        size_t fallback = 0;
        std::set<std::array<uint64_t, 6>> distinct;
        for (uint64_t seed = 0; seed < 1000; ++seed) {
            const game::Layout layout = game::layoutForSeed(seed, rules);
            const game::Layout again = game::layoutForSeed(seed, rules);
            CHECK(layout.positions.size() == 3, "布局：三个信标");
            CHECK(bitsOf(layout) == bitsOf(again), "布局：同一个种子两次摆出来逐位相同");
            distinct.insert(bitsOf(layout));
            fallback += layout.fallback ? 1 : 0;
            for (const glm::dvec3& p : layout.positions) {
                const double r = distance(p, 0.0, 0.0);
                CHECK(r >= 20.0 - 1e-9 && r <= 45.0 + 1e-9, "布局：离落点 20 到 45 u");
                CHECK(p.y == rules.groundHeight, "布局：底面在规则给的高度");
            }
            for (size_t i = 0; i < layout.positions.size(); ++i) {
                for (size_t j = 0; j < i; ++j) {
                    CHECK(distance(layout.positions[i], layout.positions[j].x, layout.positions[j].z) >= 25.0 - 1e-9,
                          "布局：信标之间至少 25 u");
                }
            }
        }
        std::printf("布局：1000 个种子里用了兜底的 %zu 个，不同的摆法 %zu 种\n", fallback, distinct.size());
        CHECK(fallback == 0, "布局：默认的规则下 1000 个种子都不用兜底");
        CHECK(distinct.size() >= 950, "布局：1000 个种子里绝大多数摆法不同");

        // 换一组更紧的规则也不用兜底
        game::Rules tight = rules;
        tight.beaconMinDistance = 30.0;
        tight.beaconMinSeparation = 30.0;
        size_t tightFallback = 0;
        for (uint64_t seed = 0; seed < 300; ++seed) {
            const game::Layout layout = game::layoutForSeed(seed, tight);
            tightFallback += layout.fallback ? 1 : 0;
            for (const glm::dvec3& p : layout.positions) {
                const double r = distance(p, 0.0, 0.0);
                CHECK(r >= 30.0 - 1e-9 && r <= 45.0 + 1e-9, "布局（紧的规则）：离落点 30 到 45 u");
            }
            for (size_t i = 0; i < 3; ++i) {
                for (size_t j = 0; j < i; ++j) {
                    CHECK(distance(layout.positions[i], layout.positions[j].x, layout.positions[j].z) >= 30.0 - 1e-9,
                          "布局（紧的规则）：信标之间至少 30 u");
                }
            }
        }
        CHECK(tightFallback == 0, "布局（紧的规则）：300 个种子都不用兜底");

        // 不可能满足的条件：兜底，均分圆周、放在最远处
        game::Rules impossible = rules;
        impossible.beaconMinSeparation = 200.0;
        const game::Layout safe = game::layoutForSeed(0, impossible);
        CHECK(safe.fallback && safe.positions.size() == 3, "布局：条件不可能时用兜底");
        for (const glm::dvec3& p : safe.positions) {
            CHECK(near(distance(p, 0.0, 0.0), 45.0, 1e-9), "布局（兜底）：都放在最远处");
        }
        CHECK(near(safe.positions[0].x, 0.0, 1e-9) && near(safe.positions[0].z, 45.0, 1e-9), "布局（兜底）：第一个在北");
        CHECK(near(distance(safe.positions[0], safe.positions[1].x, safe.positions[1].z), 45.0 * std::sqrt(3.0), 1e-9),
              "布局（兜底）：彼此相隔 120 度");

        // 种子 1 的摆法钉住了具体的数：算法、舍入或者编译器的乘加合并变了，这里会先发现。
        // 到了目标机器（Linux）上跑一遍，这六个数应当一模一样。
        const game::Layout golden = game::layoutForSeed(1, rules);
        const std::array<uint64_t, 6> goldenBits = bitsOf(golden);
        std::printf("[量] 种子 1 的摆法：");
        for (int i = 0; i < 3; ++i) {
            std::printf("信标 %d (%.17g, %.17g)%s", i, golden.positions[i].x, golden.positions[i].z,
                        i == 2 ? "\n" : "；");
        }
        std::printf("[量] 位模式：");
        for (int i = 0; i < 6; ++i) {
            std::printf("0x%016llx%s", static_cast<unsigned long long>(goldenBits[static_cast<size_t>(i)]),
                        i == 5 ? "\n" : ", ");
        }
        CHECK(goldenBits == kGolden1, "布局：种子 1 的摆法和钉住的数逐位相同");

        CHECK(throws([&] { game::layoutForSeed(0, game::Rules{ .beaconCount = 0 }); }), "布局：没有信标不行");
        game::Rules inverted = rules;
        inverted.beaconMinDistance = 50.0;
        CHECK(throws([&] { game::layoutForSeed(0, inverted); }), "布局：最小距离大于最大距离不行");
    }

    // ---- 2. 信号计 ----
    {
        game::Game g(7, kTwo);
        g.start(at(0, 0, 0), 100.0);
        const game::Observation& o = g.update(at(0, 0, 0), {}, 100.0);
        CHECK(near(o.signal, 0.5) && o.signalBars == 4, "信号：离最近的信标 30 u，s 是 0.5，4 格");
        CHECK(near(g.update(at(0, 10, 0), {}, 100.02).signal, 1.0 - 20.0 / 60.0) && g.observation().signalBars == 5,
              "信号：20 u 是 0.667，5 格");
        CHECK(near(g.update(at(0, 30, 0), {}, 100.04).signal, 1.0) && g.observation().signalBars == 8,
              "信号：站在信标上是 1，满格 8");
        g.update(at(0, 30, 0), { true }, 100.06);
        CHECK(g.observation().beacons[0].fixed, "信号：甲定位了");
        CHECK(near(g.observation().signal, 1.0 - 50.0 / 60.0) && g.observation().signalBars == 1,
              "信号：只看没定位的，乙在 50 u 外是 0.167，1 格");
        CHECK(g.update(at(0, 30, 0), { false }, 100.08).beacons[1].bearingDeg > 0.0, "信号：乙在视线的右边");

        // 四舍五入：52.5 u 是 0.125，乘 8 是 1.0，1 格；56.25 u 是 0.0625，乘 8 是 0.5，也进成 1 格；再远一点是 0
        game::Game f(7, kOne);
        f.start(at(0, 0, 0), 100.0);          // 从原点开局：信标是按地图坐标摆的，落点一挪它们跟着挪
        CHECK(f.update(at(0, -22.5, 0), {}, 100.0).signalBars == 1, "信号：s × 8 = 1.0 是 1 格");
        CHECK(f.update(at(0, -26.25, 0), {}, 100.02).signalBars == 1, "信号：s × 8 = 0.5 四舍五入成 1 格");
        CHECK(f.update(at(0, -26.3, 0), {}, 100.04).signalBars == 0, "信号：s × 8 = 0.49 是 0 格");
        const game::Observation& far = f.update(at(0, -100, 0), {}, 100.06);
        CHECK(far.signal == 0.0 && far.signalBars == 0, "信号：出了信号半径是 0");
    }

    // ---- 3. 显形 ----
    {
        game::Game g(7, kOne);
        const game::Observation& armed = g.update(at(0, 14, 0), {}, 100.0);
        CHECK(armed.phase == game::Phase::Armed && armed.beacons[0].alpha == 0.0, "显形：没开始不显形");
        g.start(at(0, 0, 0), 100.0);
        CHECK(g.update(at(0, 14, 0), {}, 100.0).beacons[0].alpha == 1.0, "显形：16 u 以内是 1");
        CHECK(near(g.update(at(0, 12, 0), {}, 100.02).beacons[0].alpha, 0.5), "显形：18 u 是 0.5");
        CHECK(near(g.update(at(0, 11, 0), {}, 100.04).beacons[0].alpha, 0.25), "显形：19 u 是 0.25");
        CHECK(g.update(at(0, 10, 0), {}, 100.06).beacons[0].alpha == 0.0, "显形：正好 20 u 不显形（要小于）");
        CHECK(g.update(at(0, 9, 0), {}, 100.08).beacons[0].alpha == 0.0, "显形：20 u 以外不显形");
        const game::Observation& lost = g.update(at(0, 9, 0), {}, 251.0);
        CHECK(lost.phase == game::Phase::Lost && lost.beacons[0].alpha == 1.0, "显形：结束以后全部显形");
    }

    // ---- 4. 定位 ----
    {
        game::Game g(7, kOne);
        g.update(at(0, 27.5, 0), { true }, 100.0);
        CHECK(!g.observation().beacons[0].fixed, "定位：没开始不能定位");
        g.start(at(0, 0, 0), 100.0);
        g.update(at(0, 27.5, 0), { false }, 100.0);
        const game::Observation& ready = g.update(at(0, 27.5, 0), {}, 100.02);
        CHECK(ready.beacons[0].canFix && ready.fixPrompt, "定位：2.5 u 以内、正对着，能定位");
        CHECK(!ready.beacons[0].fixed && ready.beacons[0].color == game::kBeaconColor, "定位：没按 F 就没定位");
        const game::Observation& done = g.update(at(0, 27.5, 0), { true }, 100.04);
        CHECK(done.beacons[0].fixed && near(done.beacons[0].fixedAfter, 0.04), "定位：按 F 的那一拍定位，记下用时");
        CHECK(done.beacons[0].color == game::kFixedColor && !done.beacons[0].canFix && !done.fixPrompt,
              "定位：换了颜色，不能再定位");
        CHECK(done.signal == 0.0 && done.signalBars == 0 && done.allFixed, "定位：都定位了就没有信号");
        g.update(at(0, 27.5, 0), { true }, 100.06);
        CHECK(near(g.observation().beacons[0].fixedAfter, 0.04), "定位：按住不放只算一次");

        game::Game a(7, kOne);
        a.start(at(0, 0, 0), 200.0);
        CHECK(!a.update(at(0, 26, 0), {}, 200.0).beacons[0].canFix, "定位：正好 4 u 不算（要小于）");
        CHECK(a.update(at(0, 26.01, 0), {}, 200.02).beacons[0].canFix, "定位：3.99 u 可以");
        CHECK(a.update(at(0, 27, 39.5), {}, 200.04).beacons[0].canFix, "定位：偏 39.5 度可以");
        CHECK(!a.update(at(0, 27, 40.5), {}, 200.06).beacons[0].canFix, "定位：偏 40.5 度不行");
        CHECK(!a.update(at(0, 27, 90.0), {}, 200.08).beacons[0].canFix, "定位：偏 90 度不行");
        CHECK(!a.update(at(0, 27, 180.0), {}, 200.10).beacons[0].canFix, "定位：背对着不行");
        CHECK(!a.observation().beacons[0].fixed, "定位：条件不满足时一直没定位");

        game::Game p(7, kPair);
        p.start(at(0, 0, 0), 300.0);
        const game::Observation& both = p.update(at(0, 27, 0), {}, 300.0);
        CHECK(both.beacons[0].canFix && both.beacons[1].canFix, "定位：两个都在跟前");
        const game::Observation& one = p.update(at(0, 27, 0), { true }, 300.02);
        CHECK(one.beacons[0].fixed && !one.beacons[1].fixed, "定位：一拍只定位一个");
        p.update(at(0, 27, 0), { false }, 300.04);
        CHECK(p.update(at(0, 27, 0), { true }, 300.06).beacons[1].fixed, "定位：再按一次定位下一个");
    }

    // ---- 5. 赢和输 ----
    {
        game::Game g(7, kThree);
        g.start(at(0, 0, 0), 100.0);
        double now = fixBeacon(g, 0, 110.0);
        now = fixBeacon(g, 1, now + 10.0);
        const game::Observation& two = g.update(at(0, 0, 0), {}, now + 10.0);
        CHECK(two.phase == game::Phase::Playing && two.atHome && !two.allFixed, "赢：只定位了两个，回到落点也不赢");
        now = fixBeacon(g, 2, now + 20.0);
        CHECK(g.observation().allFixed, "赢：三个都定位了");
        CHECK(g.update(at(0, 10, 0), {}, now + 1.0).phase == game::Phase::Playing, "赢：三个都定位了，还没回来");
        CHECK(g.update(at(0, 6.0, 0), {}, now + 2.0).phase == game::Phase::Playing, "赢：正好 6 u 不算回来（要小于）");
        const game::Observation& won = g.update(at(0, 5.9, 0), {}, now + 3.0);
        CHECK(won.phase == game::Phase::Won && near(won.elapsed, now + 3.0 - 100.0), "赢：回到落点 6 u 以内，记下赢的时刻");
        CHECK(won.remaining > 0.0 && won.distanceWalked > 0.0, "赢：剩下的时间和走过的路都记着");
        const game::Observation& after = g.update(at(0, -20, 0), { true }, now + 60.0);
        CHECK(after.phase == game::Phase::Won && near(after.elapsed, won.elapsed) &&
                  near(after.distanceWalked, won.distanceWalked),
              "赢：结束以后走动、按 F 都不改用时和走过的路");
        CHECK(after.beacons[0].alpha == 1.0 && after.beacons[1].alpha == 1.0 && after.beacons[2].alpha == 1.0 &&
                  !after.fixPrompt,
              "赢：结束以后全部信标显形");

        game::Game l(7, kOne);
        l.start(at(0, 0, 0), 100.0);
        const game::Observation& almost = l.update(at(0, 27, 0), {}, 249.9);
        CHECK(almost.phase == game::Phase::Playing && near(almost.remaining, 0.1), "输：149.9 秒还在进行，剩 0.1 秒");
        CHECK(l.update(at(0, 27, 0), {}, 250.0).phase == game::Phase::Playing, "输：正好 150 秒还没输（要“过了”）");
        const game::Observation& lost = l.update(at(0, 27, 0), { true }, 250.01);
        CHECK(lost.phase == game::Phase::Lost && lost.remaining == 0.0 && !lost.beacons[0].fixed,
              "输：过了 150 秒就输，那一拍的 F 不算");
        CHECK(near(lost.elapsed, 150.01), "输：输的时刻");
    }

    // ---- 6. 重开 ----
    {
        game::Game g(99);
        g.start(at(0, 0, 0), 100.0);
        g.update(at(1, 1, 0), {}, 101.0);
        g.restart(5);
        const game::Observation& o = g.observation();
        CHECK(o.phase == game::Phase::Armed && o.elapsed == 0.0 && o.distanceWalked == 0.0 && g.trail().empty(),
              "重开：回到没开始，轨迹和距离清零");
        CHECK(o.beacons.size() == 3, "重开：信标的个数不变");
        for (const game::BeaconView& v : o.beacons) {
            CHECK(!v.fixed, "重开：定位清零");
        }
        CHECK(g.seed() == 5 && bitsOf(g.layout()) == bitsOf(game::layoutForSeed(5, game::Rules{})),
              "重开：换种子重新摆");

        game::Game h(7);
        h.start(at(0, 0, 0), 100.0);
        const glm::dvec3 b0 = h.layout().positions[0];
        const double len0 = std::sqrt(b0.x * b0.x + b0.z * b0.z);
        const game::View stand0 = at(b0.x - 2.0 * b0.x / len0, b0.z - 2.0 * b0.z / len0,
                                     headingTo(b0.x - 2.0 * b0.x / len0, b0.z - 2.0 * b0.z / len0, b0.x, b0.z));
        CHECK(h.update(stand0, { true }, 110.0).beacons[0].fixed, "重开：第一局定位了");
        h.update(stand0, { false }, 110.02);
        h.restart(7);                                    // 同一个种子：摆法不变
        h.start(at(0, 0, 0), 200.0);
        CHECK(h.update(stand0, { true }, 200.02).beacons[0].fixed, "重开：F 一直按着，新的一局里算新的一次按下");

        game::Game e(7, kOne);
        CHECK(e.layout().positions.size() == 1, "自己给的摆法：只有一个信标");
        e.restart(7);
        CHECK(bitsOf(e.layout()) == bitsOf(game::layoutForSeed(7, game::Rules{})), "自己给的摆法：restart 以后换回按种子摆");
        CHECK(throws([&] { game::Game bad(1, Positions{}); }), "自己给的摆法：没有信标不行");
        CHECK(throws([&] { game::Game bad(1, game::Rules{ .signalBars = 0 }); }), "信号计的格数是 0 不行");
    }

    // ---- 7. 轨迹 ----
    {
        game::Game g(7, kOne);
        g.update(at(5, 5, 0), {}, 100.0);
        CHECK(g.trail().empty() && g.observation().distanceWalked == 0.0, "轨迹：没开始不记");
        g.start(at(0, 0, 0), 100.0);
        CHECK(g.trail().size() == 1 && near(g.trail()[0].signal, 0.5f), "轨迹：出发点是第一个点，带着出发时的信号");
        g.update(at(0, 0.3, 0), {}, 100.02);
        CHECK(g.trail().size() == 1 && near(g.observation().distanceWalked, 0.3), "轨迹：走出不到 0.5 u 不落点，距离照记");
        g.update(at(0, 0.6, 0), {}, 100.04);
        CHECK(g.trail().size() == 2 && near(g.trail()[1].z, 0.6f) &&
                  near(g.trail()[1].signal, static_cast<float>(1.0 - 29.4 / 60.0)),
              "轨迹：走出 0.5 u 落一个点，带着那一刻的信号");
        g.update(at(0.5, 0.6, 0), {}, 100.06);
        CHECK(g.trail().size() == 3 && near(g.trail()[2].x, 0.5f) && near(g.observation().distanceWalked, 1.1),
              "轨迹：正好 0.5 u 也落点，走过的距离累加");

        game::Game f(7, kOne);
        f.start(at(0, 0, 0), 100.0);
        f.update(at(0, 27, 0), { true }, 100.02);
        f.update(at(0, 27.6, 0), { false }, 100.04);
        CHECK(f.trail().size() == 3 && near(f.trail()[1].signal, static_cast<float>(1.0 - 3.0 / 60.0)) &&
                  f.trail().back().signal == 0.0f,
              "轨迹：定位以前落的点带着信号，都定位了以后新的点上信号是 0");
    }

    // ---- 8. 重放 ----
    {
        const Digest a = runScript();
        const Digest b = runScript();
        CHECK(a.phase == game::Phase::Won, "脚本的一局：赢了");
        CHECK(a.beacons.size() == 3 && a.beacons[0][1] == 1 && a.beacons[1][1] == 1 && a.beacons[2][1] == 1,
              "脚本的一局：三个都定位了");
        CHECK(a.elapsed > 0.0 && a.elapsed < 150.0 && a.trail.size() > 10, "脚本的一局：用时、轨迹都记着");
        std::printf("[量] 脚本的一局：赢，用时 %.2f 秒，走了 %.1f u，轨迹 %zu 个点\n", a.elapsed, a.distanceWalked,
                    a.trail.size());
        CHECK(sameDigest(a, b), "重放：同一条脚本喂两遍，结果逐位相同");
    }

    // ---- 9. 坐标换算 ----
    {
        game::Game g(7, kThree);
        g.start(at(0, 0, 0), 100.0);
        const game::Observation& n = g.update(at(0, 0, 0), {}, 100.0);
        CHECK(near(n.headingDeg, 0.0) && near(n.beacons[0].bearingDeg, 0.0), "方位：朝北，北边的信标在正前");
        CHECK(near(n.beacons[1].bearingDeg, 90.0), "方位：东边的信标在视线右边 90 度");
        CHECK(near(std::abs(n.beacons[2].bearingDeg), 180.0), "方位：南边的信标在正后方");
        CHECK(near(n.homeBearingDeg, 0.0) && n.atHome, "指南针：在落点上");
        const game::Observation& e = g.update(at(10, 0, 0), {}, 100.02);
        CHECK(near(e.homeBearingDeg, -90.0) && !e.atHome, "指南针：落点在视线左边 90 度");
        const game::Observation& ne = g.update(at(10, 0, 45.0), {}, 100.04);
        CHECK(near(ne.headingDeg, 45.0) && near(ne.homeBearingDeg, -135.0), "方位：朝东北 45 度，落点在左后");
        CHECK(near(g.update(at(10, 0, 90.0), {}, 100.06).headingDeg, 90.0), "方位：朝东是 90 度");
        CHECK(near(g.update(at(10, 0, 180.0), {}, 100.08).headingDeg, 180.0), "方位：朝南是 180 度");
        CHECK(near(g.update(at(10, 0, 270.0), {}, 100.10).headingDeg, 270.0), "方位：朝西是 270 度");
        CHECK(near(g.update(at(10, 0, 359.5), {}, 100.12).headingDeg, 359.5), "方位：朝向折在 0 到 360 里");
        CHECK(g.update(at(3, 0, 0), {}, 100.14).atHome && !g.update(at(6.0, 0, 0), {}, 100.16).atHome,
              "落点：3 u 以内算回来，正好 6 u 不算");
        game::View scaled{ 0.0, 0.0, 2.0, 2.0 };          // 视线向量不必是单位向量
        CHECK(near(g.update(scaled, {}, 100.18).headingDeg, 45.0), "方位：视线的模长不要紧");

        game::Game t(7, kThree);
        t.start(at(100, 50, 90.0), 200.0);                // 落点在客户端坐标 (100, 50)，出发朝东
        const glm::dvec3 a = t.beaconWorld(0);
        CHECK(near(a.x, 130.0) && near(a.z, 50.0) && a.y == 0.0,
              "换算：地图北 30 u 的信标，在客户端坐标里是落点往东 30 u");
        const glm::dvec3 b = t.beaconWorld(1);
        CHECK(near(b.x, 100.0) && near(b.z, 10.0), "换算：地图东 40 u 的信标，在客户端坐标里是落点往南 40 u");
        const game::Observation& onA = t.update(at(130, 50, 90.0), {}, 200.02);
        CHECK(near(onA.mapX, 0.0) && near(onA.mapZ, 30.0) && near(onA.beacons[0].distance, 0.0) &&
                  near(onA.headingDeg, 0.0),
              "换算：站在那个信标上，地图坐标是 (0, 30)，出发的朝向是北");
        const glm::dvec2 m = t.mapOf(100.0, 10.0);
        CHECK(near(m.x, 40.0) && near(m.y, 0.0), "换算：客户端坐标 (100, 10) 是地图的 (40, 0)");
    }

    // ---- 10. 视野按画面的朝向算 ----
    {
        // 站在信标跟前 2 u，视线朝北对着它；画面还朝着东（刚从东边转过来，画面比视线慢）：信标没画在画面里，
        // 这会儿按 F 不算
        game::Game g(7, kOne);
        g.start(at(0, 0, 0), 100.0);
        game::View v = at(0, 28, 0);
        v.hasViewForward = true;
        v.viewForwardX = 1.0;
        v.viewForwardZ = 0.0;
        const game::Observation& lagging = g.update(v, { true }, 100.02);
        CHECK(!lagging.fixPrompt && !lagging.beacons[0].canFix && !lagging.beacons[0].fixed,
              "视野：视线对着信标、画面还朝着别处，按 F 不算");
        CHECK(near(lagging.beacons[0].bearingDeg, 0.0) && near(lagging.beacons[0].seenBearingDeg, -90.0),
              "视野：相对视线是 0，相对画面是左边 90 度");
        CHECK(near(lagging.headingDeg, 0.0), "视野：指南针照旧按视线");
        const auto facing = [&](double headingDeg) {
            const double r = headingDeg * kPi / 180.0;
            v.viewForwardX = std::sin(r);
            v.viewForwardZ = std::cos(r);
        };
        facing(41.0);
        g.update(v, { false }, 100.04);
        CHECK(!g.update(v, { true }, 100.06).beacons[0].canFix && !g.observation().beacons[0].fixed,
              "视野：画面的朝向离信标 41 度，还在画面外");
        g.update(v, { false }, 100.07);                   // 松开，下一次按下才算
        facing(39.0);
        const game::Observation& caughtUp = g.update(v, { true }, 100.08);
        CHECK(caughtUp.beacons[0].fixed && !caughtUp.beacons[0].canFix &&
                  near(caughtUp.beacons[0].seenBearingDeg, -39.0),
              "视野：画面的朝向离信标 39 度，进了画面，定位了");

        // 反过来：视线已经转开了 60 度，画面还对着信标。信标还画在画面里，能定位
        game::Game h(7, kOne);
        h.start(at(0, 0, 0), 100.0);
        game::View w = at(0, 28, 60.0);
        w.hasViewForward = true;
        w.viewForwardX = 0.0;
        w.viewForwardZ = 1.0;
        const game::Observation& still = h.update(w, { true }, 100.02);
        CHECK(still.beacons[0].fixed && near(still.beacons[0].bearingDeg, -60.0) &&
                  near(still.beacons[0].seenBearingDeg, 0.0),
              "视野：视线转开了、画面还对着信标，能定位");

        // 不给画面的朝向：按视线，和一直以来的测试一样
        game::Game p(7, kOne);
        p.start(at(0, 0, 0), 100.0);
        const game::Observation& plain = p.update(at(0, 28, 0), { true }, 100.02);
        CHECK(plain.beacons[0].fixed && near(plain.beacons[0].seenBearingDeg, plain.beacons[0].bearingDeg),
              "视野：不给画面的朝向，按视线算");
    }

    // ---- 11. 望远镜远距显形、信号趋势与定位脉冲 ----
    {
        game::Game g(7, kOne);                              // 信标在 (0, 30)
        g.start(at(0, 0, 0), 100.0);
        // 距离 28 u：裸眼（20 u）不可见；望远镜开镜且对准（< 22°）时在 32 u 内隐约显形，偏出 22° 不可见
        const game::Observation& naked = g.update(at(0, 2, 0), { false, false }, 100.0);
        CHECK(near(naked.beacons[0].alpha, 0.0), "28 u 裸眼不可见");
        const game::Observation& scoped = g.update(at(0, 2, 0), { false, true }, 100.05);
        CHECK(near(scoped.beacons[0].alpha, 0.5), "28 u 开望远镜且对准：alpha=(32-28)/8=0.5");
        const game::Observation& offAxis = g.update(at(0, 2, 30.0), { false, true }, 100.10);
        CHECK(near(offAxis.beacons[0].alpha, 0.0), "28 u 开望远镜但偏出 22° 锥角：仍不可见");

        // 信号趋势：向信标走 0.5 s（走 2 u）应报 +1；背离走 0.5 s 应报 -1
        for (int i = 1; i <= 10; ++i) {
            g.update(at(0, 2.0 + i * 0.2, 0), {}, 100.10 + i * 0.05);
        }
        CHECK(g.observation().signalTrend == 1, "朝信标走：信号趋势为 +1（逼近）");
        for (int i = 1; i <= 15; ++i) {
            g.update(at(0, 4.0 - i * 0.2, 0), {}, 100.60 + i * 0.05);
        }
        CHECK(g.observation().signalTrend == -1, "远离信标走：信号趋势为 -1（远离）");

        // 定位提示距离与定位脉冲年龄
        const game::Observation& nearB = g.update(at(0, 27.5, 0), { false }, 102.0);
        CHECK(nearB.fixPrompt && near(nearB.nearestPromptDist, 2.5) && nearB.fixPulseAge < 0.0,
              "可定位时给出最近可定位信标的距离，未定位前脉冲年龄 < 0");
        const game::Observation& fixed = g.update(at(0, 27.5, 0), { true }, 102.5);
        CHECK(fixed.beacons[0].fixed && near(fixed.fixPulseAge, 0.0) && fixed.signalTrend == 0,
              "定位瞬间 fixPulseAge=0，信号趋势清零");
        const game::Observation& later = g.update(at(0, 27.5, 0), { false }, 102.9);
        CHECK(near(later.fixPulseAge, 0.4), "定位后 0.4 秒 fixPulseAge=0.4（驱动 C2 扫描波）");
        const game::Observation& won = g.update(at(0, 0, 0), { false }, 103.5);
        CHECK(won.phase == game::Phase::Won && near(won.winPulseAge, 0.0), "交图胜利瞬间 winPulseAge=0");
        const game::Observation& wonAfter = g.update(at(0, 0, 0), { false }, 104.2);
        CHECK(near(wonAfter.winPulseAge, 0.7) && near(wonAfter.fixPulseAge, 1.7),
              "胜利后脉冲年龄继续走，供后处理动画收尾");
    }

    if (g_failures == 0) {
        std::printf("[PASS] game: %d checks\n", g_checks);
    } else {
        std::fprintf(stderr, "[FAIL] game: %d of %d checks failed\n", g_failures, g_checks);
    }
    return g_failures == 0 ? 0 : 1;
}
