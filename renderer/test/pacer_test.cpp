// pacer_test：节拍器的单元测试。不开窗口、不用 GPU，时间由测试给。
//
//   1. 稳态：16 fps 的流放到 60 Hz 的刷新上，每一帧在它的名义时刻之后的第一拍上屏，不早也不拖；
//      相邻两次换帧隔 3 拍或 4 拍
//   2. 欠载和恢复：帧流断了，缓冲里余下的帧放完，宽限期之后判欠载；攒够目标深度才继续，
//      继续时深度正好是目标
//   3. 宽限期内迟到的帧照常显示，不算欠载
//   4. 过载：一次涌进来很多帧，跳到正好剩目标深度，跳过的计为丢弃
//   5. 暂停（B1：两边都停）：不出帧，恢复后从停下的那一帧接着放，暂停里在途的一个 chunk 不算积压；
//      积压放不下时照过载的规则跳
//   8. 起步那一段暂停：恢复以后从第 0 帧放起，起点是恢复的时刻
//   6. 起步：帧不够时最多等 startTimeout，然后用现有的起步；reset() 回到等待
//   7. 缓冲里留着比已显示更旧的帧时，照样能判出欠载
//   10. B3b 起步：按真引擎的节奏（16 帧的剩块、重开的首块 13 帧晚 1.5 秒、以后每块 1.0 秒）建模，
//       老规则（startFrames 0）欠载，新规则不欠载，上屏的第一帧是新一轮首块的第一帧；
//       不丢剩帧时从剩块放起也不欠载；超时的路照旧
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <cstdint>
#include <cstdio>
#include <optional>
#include <set>
#include <vector>

#include "Clock.h"
#include "video/Pacer.h"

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

constexpr int64_t kRefreshNs = (kNsPerSecond + 59) / 60;   // 60 Hz 的显示刷新，向上取整，15 拍不少于 250 毫秒
constexpr int64_t kFrameNs = kNsPerSecond / 16;         // 16 fps 的一帧，62.5 毫秒
constexpr int64_t kStartNs = 10 * kNsPerSecond;         // 不从 0 开始，免得 0 被当成“没有”

// 假缓冲。节拍器只通过 look() 看它。
struct FakeBuffer {
    std::set<uint64_t> frames;

    FrameBuffer::View look(uint64_t due) const {
        FrameBuffer::View view;
        view.empty = frames.empty();
        view.count = frames.size();
        if (view.empty) {
            return view;
        }
        view.oldest = *frames.begin();
        view.newest = *frames.rbegin();
        for (auto it = frames.rbegin(); it != frames.rend(); ++it) {
            if (*it <= due) {
                view.latestDue = *it;
                break;
            }
        }
        return view;
    }

    // 把 first 到 last 放进去。这个假缓冲没有上限。
    void add(uint64_t first, uint64_t last) {
        for (uint64_t id = first; id <= last; ++id) {
            frames.insert(id);
        }
    }

    // 按实时的流补帧：名义时刻已经到了的，再加 8 帧提前量。只放比“已显示”新的。
    void feed(const Pacer& pacer, int64_t nowNs) {
        const uint64_t dueNow = static_cast<uint64_t>((nowNs - kStartNs) / kFrameNs);
        add(pacer.shown() == Pacer::kNoFrame ? 0 : pacer.shown() + 1, dueNow + 8);
    }
};

// 一拍：节拍器说换哪一帧，就从缓冲里取走它。返回取走的帧号。
std::optional<uint64_t> tick(Pacer& pacer, FakeBuffer& buffer, int64_t& nowNs) {
    const std::optional<uint64_t> id =
        pacer.tick(nowNs, [&buffer](uint64_t due) { return buffer.look(due); });
    if (id) {
        buffer.frames.erase(buffer.frames.begin(), buffer.frames.upper_bound(*id));   // 和真缓冲一样，更旧的一并清掉
    }
    nowNs += kRefreshNs;
    return id;
}

// 新的节拍器和一个放了目标深度 8 帧的缓冲。老规则（startFrames 0）：这些测的是别的规则，起步按
// 12 月 16 日以前的来；新规则起步的测试在下面 10、11、12
Pacer started(FakeBuffer& buffer, int64_t& nowNs) {
    Pacer pacer;
    Pacer::Config cfg;
    cfg.startFrames = 0;
    pacer.configure(cfg);
    pacer.reset(kStartNs);
    buffer.add(0, 7);
    nowNs = kStartNs;
    return pacer;
}

} // namespace

int main() {
    // ---- 1. 稳态 ----
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        std::vector<std::pair<uint64_t, int64_t>> shown;     // 帧号、上屏的时刻
        std::vector<int> changeTicks;                        // 换帧的那些拍
        for (int i = 0; i < 180; ++i) {                      // 3 秒
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            if (const auto id = tick(pacer, buffer, now)) {
                shown.emplace_back(*id, now - kRefreshNs);
                changeTicks.push_back(i);
            }
        }
        CHECK(shown.size() >= 47 && shown.size() <= 49, "3 秒里上屏约 48 帧（16 fps）");
        for (size_t i = 1; i < shown.size(); ++i) {
            check(shown[i].first == shown[i - 1].first + 1, "按顺序上屏，没有跳帧", __LINE__);
        }
        for (const auto& [id, at] : shown) {
            const int64_t nominal = kStartNs + static_cast<int64_t>(id) * kFrameNs;
            check(at >= nominal, "不早于名义时刻", __LINE__);
            check(at - nominal < kRefreshNs + kNsPerMs, "名义时刻之后的第一拍就上屏，不拖", __LINE__);
        }
        // 每个神经帧占 3.75 拍：相邻两次换帧隔 3 拍或 4 拍，每 4 次合计 15 拍
        for (size_t i = 1; i < changeTicks.size(); ++i) {
            const int gap = changeTicks[i] - changeTicks[i - 1];
            check(gap == 3 || gap == 4, "换帧的间隔是 3 拍或 4 拍", __LINE__);
            if (i + 3 < changeTicks.size()) {
                check(changeTicks[i + 3] - changeTicks[i - 1] == 15, "每 4 个神经帧合计 15 拍", __LINE__);
            }
        }
        CHECK(pacer.state() == Pacer::State::Running, "稳态下一直在运行");
        CHECK(pacer.stats().underruns == 0, "稳态下没有欠载");
        CHECK(pacer.stats().repeats == 0, "稳态下没有重复显示");
        CHECK(pacer.stats().dropped == 0, "稳态下没有丢弃");
    }

    // ---- 2. 欠载和恢复 ----
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        for (int i = 0; i < 60; ++i) {
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.shown() == 15, "第 1 秒末上屏的是第 15 帧");
        // 流在这里断了。缓冲里提前到的 8 帧还够放半秒，放完才轮到判欠载。
        for (int i = 0; i < 120 && pacer.state() != Pacer::State::Starved; ++i) {
            tick(pacer, buffer, now);
        }
        CHECK(pacer.state() == Pacer::State::Starved, "帧流断了，过了宽限期判欠载");
        CHECK(pacer.shown() == 23, "缓冲里余下的帧都放完了才判欠载");
        CHECK(pacer.stats().underruns == 1, "欠载计一次");
        CHECK(pacer.stats().dropped == 0, "帧流断了不丢帧，一帧没少地放到了第 23 帧");
        // 第 24 帧的名义时刻是 1500 毫秒。它到了却不在，宽限期 50 毫秒，再加最多三拍。
        CHECK(now - kStartNs < 1500 * kNsPerMs + pacer.config().graceNs + 3 * kRefreshNs,
              "缺的帧一到宽限期满就判欠载");
        CHECK(pacer.stats().repeats >= 1, "判欠载的那一拍就算重复显示");
        const uint64_t repeatsAtStarve = pacer.stats().repeats;
        buffer.add(24, 28);                            // 来了 5 帧，不够目标深度 8
        for (int i = 0; i < 10; ++i) {
            CHECK(!tick(pacer, buffer, now).has_value(), "没攒够目标深度不出帧");
        }
        CHECK(pacer.stats().repeats == repeatsAtStarve + 10, "欠载期间每一拍都算重复显示");
        CHECK(pacer.shown() == 23, "欠载期间停在上一帧");
        buffer.add(29, 31);                            // 一共 8 帧
        CHECK(tick(pacer, buffer, now) == 24, "攒够目标深度，从最旧的那一帧继续");
        CHECK(pacer.state() == Pacer::State::Running, "继续播放");
        CHECK(buffer.frames.size() == 7, "继续之后缓冲里剩 7 帧，加上刚取走的是目标深度 8");
        CHECK(pacer.stats().underruns == 1, "恢复不改变欠载次数");
    }

    // ---- 3. 宽限期内迟到 ----
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        for (int i = 0; i < 150; ++i) {                // 2.5 秒
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            // 名义时刻到了的帧先压着，迟 40 毫秒才还给缓冲：在 50 毫秒的宽限期内
            for (auto it = buffer.frames.begin(); it != buffer.frames.end();) {
                const int64_t sinceNominal = now - (kStartNs + static_cast<int64_t>(*it) * kFrameNs);
                if (sinceNominal >= 0 && sinceNominal < 40 * kNsPerMs) {
                    it = buffer.frames.erase(it);
                } else {
                    ++it;
                }
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.stats().underruns == 0, "迟到 40 毫秒的帧不算欠载");
        CHECK(pacer.stats().repeats == 0, "宽限期内等的拍数不算重复显示");
        CHECK(pacer.stats().dropped == 0, "迟到 40 毫秒的帧一帧不丢");
        CHECK(pacer.shown() >= 38, "帧都在，一帧没少地放到了第 39 帧左右");
    }

    // ---- 4. 过载 ----
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        for (int i = 0; i < 60; ++i) {
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.stats().dropped == 0, "过载之前没有丢弃");
        buffer.add(pacer.shown() + 1, 60);            // 一次涌进来很多帧
        const std::optional<uint64_t> id = tick(pacer, buffer, now);
        CHECK(id == 52, "跳到让缓冲正好剩目标深度 8 帧：最新是 60，取走第 52 帧之后剩 53 到 60");
        CHECK(buffer.frames.size() == 8, "缓冲里剩 8 帧");
        CHECK(pacer.stats().dropped == 52 - 15 - 1, "第 16 到 51 帧，一共 36 帧，计为丢弃，只计一遍");
        CHECK(pacer.state() == Pacer::State::Running, "过载不算欠载");
    }

    // ---- 5. 暂停 ----
    // 暂停的是两边（B1：桥接让引擎也停下），播放的时钟也停。恢复以后从停下的那一帧接着放；暂停里在途的
    // 那一个 chunk（16 帧）到了缓冲里，不算积压，一帧不丢。
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        for (int i = 0; i < 60; ++i) {
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.shown() == 15, "暂停前上屏到第 15 帧");
        const size_t before = buffer.frames.size();
        pacer.setPaused(true);
        for (int i = 0; i < 60; ++i) {                 // 暂停 1 秒：只有开头在途的那一个 chunk 到了，其余不来
            if (i == 0) {
                buffer.add(*buffer.frames.rbegin() + 1, *buffer.frames.rbegin() + 16);   // 在途的那一个 chunk
            }
            CHECK(!tick(pacer, buffer, now).has_value(), "暂停时不出帧");
        }
        CHECK(pacer.shown() == 15, "暂停期间停在同一帧上");
        CHECK(pacer.stats().underruns == 0, "暂停不算欠载");
        pacer.setPaused(false);
        const uint64_t droppedBefore = pacer.stats().dropped;
        const std::optional<uint64_t> first = tick(pacer, buffer, now);
        CHECK(first.has_value() && *first == 16, "恢复后的第一拍换到停下的那一帧的下一张（第 16 帧），不跳");
        for (int i = 1; i < 16; ++i) {                 // 再过 16 拍（0.27 秒）：按 16 fps 放了四帧上下
            tick(pacer, buffer, now);
        }
        CHECK(pacer.shown() == 20, "恢复以后按原来的节拍接着放：16 拍放到第 20 帧（和没暂停过时一样是 62.5 毫秒一帧）");
        CHECK(pacer.stats().dropped == droppedBefore, "缓冲里已有的 24 帧（比目标深 16 帧）一帧不丢");
        CHECK(pacer.stats().underruns == 0, "恢复不算欠载");
        CHECK(pacer.state() == Pacer::State::Running, "恢复以后照常在放");
        CHECK(buffer.frames.size() == before + 16 - 5, "缓冲里少掉的正是放了的 5 帧");
    }
    {
        // 暂停里涌进来得太多（老桥接不停引擎）：积压放不下，照过载的规则跳
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        for (int i = 0; i < 60; ++i) {
            if (i > 0) {
                buffer.feed(pacer, now);
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.shown() == 15, "暂停前上屏到第 15 帧");
        pacer.setPaused(true);
        buffer.add(16, 115);                           // 暂停里来了 100 帧
        for (int i = 0; i < 60; ++i) {
            CHECK(!tick(pacer, buffer, now).has_value(), "暂停时不出帧");
        }
        pacer.setPaused(false);
        const std::optional<uint64_t> id = tick(pacer, buffer, now);
        CHECK(id.has_value() && *id == 107, "积压太多：跳到让缓冲正好剩目标深度 8 帧（最新 115）");
        CHECK(pacer.stats().underruns == 0, "跳过积压不算欠载");
    }

    // ---- 8. 起步那一段暂停（老规则：起步深度就是目标深度）----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.startFrames = 0;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        pacer.setPaused(true);
        buffer.add(0, 15);                             // 帧够了，可是玩家按着暂停
        for (int i = 0; i < 30; ++i) {
            CHECK(!tick(pacer, buffer, now).has_value(), "起步的时候暂停：不出帧");
        }
        pacer.setPaused(false);
        const std::optional<uint64_t> first = tick(pacer, buffer, now);
        CHECK(first.has_value() && *first == 8, "恢复以后从起步该放的那一帧（第 8 帧，后面留着目标深度 8 帧）放起：时钟从恢复的时刻算");
        CHECK(pacer.stats().dropped == 0, "一帧不丢");
        CHECK(pacer.stats().underruns == 0, "不算欠载");
    }

    // ---- 6. 起步和 reset（超时给 2 秒：默认是 5 秒，测试跑不了那么久）----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.startTimeoutNs = 2 * kNsPerSecond;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        CHECK(pacer.state() == Pacer::State::Waiting, "一开始在等待");
        for (int i = 0; i < 30; ++i) {
            CHECK(!tick(pacer, buffer, now).has_value(), "没有帧时不出帧");
        }
        buffer.add(0, 2);                              // 3 帧，不到目标深度 8
        for (int i = 0; i < 60; ++i) {                 // 再等 1 秒，离 startTimeout 还远
            CHECK(!tick(pacer, buffer, now).has_value(), "没攒够也没超时就等着");
        }
        CHECK(pacer.state() == Pacer::State::Waiting, "还在等待");
        for (int i = 0; i < 90 && pacer.state() == Pacer::State::Waiting; ++i) {
            tick(pacer, buffer, now);
        }
        CHECK(pacer.state() == Pacer::State::Running, "过了 startTimeout 用现有的起步");
        CHECK(pacer.shown() == 0, "从最旧的那一帧放起");

        pacer.reset(now);
        CHECK(pacer.state() == Pacer::State::Waiting, "reset() 回到等待");
        CHECK(pacer.shown() == Pacer::kNoFrame, "reset() 之后没有画面");
    }

    // ---- 7. 缓冲里留着旧帧 ----
    // 取帧的时候本该把比已显示更旧的帧一并清掉。没清干净也不该让节拍器漏判欠载。
    {
        FakeBuffer buffer;
        int64_t now = 0;
        Pacer pacer = started(buffer, now);
        buffer.add(0, 3);                              // 0 到 3 已经放过了，还留在缓冲里
        for (int i = 0; i < 120 && pacer.state() != Pacer::State::Starved; ++i) {
            tick(pacer, buffer, now);
        }
        CHECK(pacer.state() == Pacer::State::Starved, "只剩已经放过的旧帧，照样判欠载");
        CHECK(pacer.shown() == 7, "放到了第 7 帧");
    }

    // ---- 8. B3 成簇到达（模拟 manual_wall_1：每 0.982 秒一个 16 帧 chunk，4 组在 0.375 秒内到齐，空档 0.607 秒） ----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.targetFrames = 12;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        // 按真实引擎节奏（s_per_chunk = 982 ms，4 组分别在 +0/+125/+250/+375 ms 到达，每组 4 帧）运行 60 秒
        constexpr int64_t kChunkPeriodNs = 982 * kNsPerMs;
        constexpr int64_t kGroupOffsets[4] = { 0, 125 * kNsPerMs, 250 * kNsPerMs, 375 * kNsPerMs };
        uint64_t nextChunk = 0;
        uint64_t nextGroup = 0;
        uint64_t nextFrameId = 0;
        for (int i = 0; i < 60 * 60; ++i) {
            while (nextChunk < 100) {
                const int64_t arriveNs = kStartNs + static_cast<int64_t>(nextChunk) * kChunkPeriodNs +
                                         kGroupOffsets[nextGroup];
                if (arriveNs > now) {
                    break;
                }
                buffer.add(nextFrameId, nextFrameId + 3);
                nextFrameId += 4;
                if (++nextGroup == 4) {
                    nextGroup = 0;
                    ++nextChunk;
                }
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.state() == Pacer::State::Running, "成簇 0.982 s/chunk 跑 60 秒始终稳定运行");
        CHECK(pacer.stats().underruns == 0, "B3 自适应速率下成簇到达 60 秒零欠载");
        CHECK(pacer.stats().dropped == 0, "B3 容忍单 chunk 突发并平滑追赶，60 秒零误丢帧");
        CHECK(buffer.frames.size() >= 3 && buffer.frames.size() <= 22, "缓冲深度稳态收敛在安全区间内");
    }

    // ---- 9. B3 浅缓冲渐进蓄水恢复（模拟 pacer_depth.txt：起步/重开后缓冲偏浅，自动慢放蓄回目标深度） ----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.targetFrames = 12;
        cfg.startFrames = 0;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        // 先放 12 帧起步，然后立刻模拟一次断流（把深度削到只剩 4 帧），随后按精确 16 fps 均匀来帧 25 秒
        buffer.add(0, 11);
        tick(pacer, buffer, now);
        buffer.frames.erase(buffer.frames.find(5), buffer.frames.end()); // 缓冲只剩 1..4（4 帧），远低于目标 12
        uint64_t nextId = 5;
        int64_t nextArrive = now + kFrameNs;
        for (int i = 0; i < 25 * 60; ++i) {
            while (nextArrive <= now) {
                buffer.add(nextId, nextId);
                ++nextId;
                nextArrive += kFrameNs;
            }
            tick(pacer, buffer, now);
        }
        CHECK(pacer.stats().underruns == 0, "浅缓冲恢复期间不欠载");
        CHECK(pacer.stats().dropped == 0, "浅缓冲恢复期间不丢帧");
        CHECK(buffer.frames.size() >= 10, "浅缓冲（4 帧）经自适应慢放自动蓄水回到目标深度（>=10 帧）");
    }

    // ---- 10. B3b 起步：真引擎的节奏 ----
    // 按 B1 12 月 16 日量到的建模（时间从剩块的第一帧到齐算起，60 Hz 的拍）：
    //   剩块 A：16 帧，4 组在 +0/50/100/150 毫秒到齐（隧道快的时候）；
    //   渲染器一连上发 RESET；带 FIRST 的 ACK（新一轮首块 B 的号）在 +0.9 秒到，剩帧从此不看；
    //   B：13 帧，生成起点 +1.5 秒（比正常节奏晚 0.5 秒），4 组在 +2.0/2.125/2.25/2.375 秒；
    //   C、D：每块 1.0 秒，4 组在生成起点 +0.5/0.625/0.75/0.875 秒。
    // 老规则（攒到目标深度 12 帧就放）：A 放完，B 还要 1 秒才来 → 欠载，恢复再攒 12 帧，多冻 0.3 秒；
    // 新规则（攒到 17 帧：B 的 13 帧加 C 的头一组 4 帧）：不欠载，上屏的第一帧是 B 的第一帧。
    {
        struct Stream {
            // 每一组：时刻（纳秒，从 A 的第一帧算）、帧号区间
            std::vector<std::pair<int64_t, std::pair<uint64_t, uint64_t>>> groups;
        };
        auto plan = []() {
            Stream st;
            uint64_t id = 0;
            auto add = [&st, &id](int64_t atMs, int n) {
                st.groups.emplace_back(atMs * kNsPerMs, std::make_pair(id, id + n - 1));
                id += n;
            };
            for (int g = 0; g < 4; ++g) {          // 剩块 A：16 帧
                add(g * 50, 4);
            }
            const uint64_t firstOfB = id;          // 16：新一轮首块的第一帧
            add(2000, 1);                          // B 的生成起点 +1.5 秒，组在 +0.5/0.625/0.75/0.875
            add(2125, 4);
            add(2250, 4);
            add(2375, 4);
            for (int chunk = 0; chunk < 16; ++chunk) {  // C 以后的 16 块：生成起点从 B 起每块 1.0 秒（B 在 1.5），比运行长
                const int64_t gen = (2500 + chunk * 1000) * kNsPerMs;
                for (int g = 0; g < 4; ++g) {
                    st.groups.emplace_back(gen + (500 + g * 125) * kNsPerMs, std::make_pair(id, id + 3));
                    id += 4;
                }
            }
            return std::make_pair(st, firstOfB);
        };
        // 两遍：新规则（丢剩帧）和老规则（对照）
        for (const bool legacy : {false, true}) {
            auto [st, firstOfB] = plan();
            Pacer pacer;
            Pacer::Config cfg;
            cfg.targetFrames = 12;
            if (legacy) {
                cfg.startFrames = 0;
            }
            pacer.configure(cfg);
            pacer.reset(kStartNs);
            FakeBuffer buffer;
            int64_t now = kStartNs;
            size_t nextGroup = 0;
            bool purged = false;
            std::optional<uint64_t> firstShown;
            for (int i = 0; i < 8 * 60; ++i) {
                const int64_t t = now - kStartNs;
                while (nextGroup < st.groups.size() && st.groups[nextGroup].first <= t) {
                    buffer.add(st.groups[nextGroup].second.first, st.groups[nextGroup].second.second);
                    ++nextGroup;
                }
                if (!legacy && !purged && t >= 900 * kNsPerMs) {   // 带 FIRST 的 ACK 到了：上一轮的剩帧不看
                    for (auto it = buffer.frames.begin(); it != buffer.frames.end() && *it < firstOfB;) {
                        it = buffer.frames.erase(it);
                    }
                    purged = true;
                }
                const auto shown = tick(pacer, buffer, now);
                if (shown && !firstShown) {
                    firstShown = shown;
                }
            }
            if (legacy) {
                CHECK(pacer.stats().underruns >= 1, "老规则：B 还没来 A 就放完了，欠载");
                CHECK(pacer.stats().repeats > 0, "老规则：起步有重复显示的拍");
                CHECK(firstShown.has_value() && *firstShown == 0, "老规则：从剩块的第一帧放起");
            } else {
                CHECK(pacer.stats().underruns == 0, "新规则：起步不欠载");
                CHECK(pacer.stats().repeats == 0, "新规则：起步没有重复显示");
                CHECK(firstShown.has_value() && *firstShown == firstOfB, "新规则：上屏的第一帧是新一轮首块的第一帧");
            }
        }
    }

    // ---- 11. B3b：不丢剩帧（--no-stale-drop）时新规则从剩块放起，也不欠载 ----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.targetFrames = 12;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        // A：16 帧在 +0/50/100/150 毫秒；B：13 帧在 +2.0 到 2.375 秒；C 起来按每块 1.0 秒
        uint64_t id = 0;
        std::vector<std::pair<int64_t, std::pair<uint64_t, uint64_t>>> groups;
        auto add = [&groups, &id](int64_t atMs, int n) {
            groups.emplace_back(atMs * kNsPerMs, std::make_pair(id, id + n - 1));
            id += n;
        };
        for (int g = 0; g < 4; ++g) {
            add(g * 50, 4);
        }
        add(2000, 1);
        add(2125, 4);
        add(2250, 4);
        add(2375, 4);
        for (int chunk = 0; chunk < 16; ++chunk) {  // C 以后的 16 块：生成起点从 B 起每块 1.0 秒（B 在 1.5），比运行长
            const int64_t gen = (2500 + chunk * 1000) * kNsPerMs;
            for (int g = 0; g < 4; ++g) {
                groups.emplace_back(gen + (500 + g * 125) * kNsPerMs, std::make_pair(id, id + 3));
                id += 4;
            }
        }
        size_t nextGroup = 0;
        std::optional<uint64_t> firstShown;
        for (int i = 0; i < 8 * 60; ++i) {
            const int64_t t = now - kStartNs;
            while (nextGroup < groups.size() && groups[nextGroup].first <= t) {
                buffer.add(groups[nextGroup].second.first, groups[nextGroup].second.second);
                ++nextGroup;
            }
            const auto shown = tick(pacer, buffer, now);
            if (shown && !firstShown) {
                firstShown = shown;
            }
        }
        CHECK(pacer.stats().underruns == 0, "不丢剩帧：从剩块放起也不欠载（剩块 16 帧加首块 13 帧够 17）");
        CHECK(firstShown.has_value() && *firstShown == 0, "不丢剩帧：从剩块的第一帧放起");
    }

    // ---- 12. B3b：超时的路照旧（流只来了一块，等到 startTimeout 用现有的起步；超时给 2 秒）----
    {
        Pacer pacer;
        Pacer::Config cfg;
        cfg.targetFrames = 12;
        cfg.startTimeoutNs = 2 * kNsPerSecond;
        pacer.configure(cfg);
        pacer.reset(kStartNs);
        FakeBuffer buffer;
        int64_t now = kStartNs;
        buffer.add(0, 12);                 // 13 帧：不到起步深度 17
        bool ran = false;
        for (int i = 0; i < 3 * 60 && !ran; ++i) {
            const auto shown = tick(pacer, buffer, now);
            ran = shown.has_value();
        }
        CHECK(ran, "攒不够 17 帧，过了 startTimeout 用现有的起步");
        CHECK(pacer.shown() == 0, "从最旧的那一帧放起");
    }

    if (g_failures == 0) {
        std::printf("[PASS] pacer_test: %d checks\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
