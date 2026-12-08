#pragma once

// 节拍器：每个显示刷新决定一次，这一拍要不要换神经帧、换成哪一帧。
//
// 第 k 帧的名义显示时刻是 t0 + (k − k0) / fps：t0 是播放起点的时刻，k0 是起点上那一帧。
// 每一拍取名义时刻已经到了的最新一帧。四条规则：
//   起步和重开  攒够目标深度的帧再起步，最多等 startTimeoutNs；从最旧的那一帧放起。
//   欠载        名义时刻到了的帧不在缓冲里，等过 graceNs 还没有：判为欠载，继续显示上一帧。
//   欠载恢复    缓冲重新攒够目标深度：丢掉多出来的，只留目标深度，以最新的一帧为基准重新起步。
//   过载        缓冲比目标深出 overDepthMargin 以上：把播放位置往前挪，正好剩目标深度，跳过的算丢弃。
//
// 欠载恢复这一条是为真模型加的。G1 实测重开时帧流断 0.68 到 0.74 秒，之后的内容比墙上时钟晚这么多，
// 客户端不重新对齐的话，第一次重开以后每一帧都迟到。
//
// 细策略（自适应播放速率、渐进的追赶、按缓冲深度节流）是 B3 的事，换规则时这个接口不变。

#include <cstdint>
#include <functional>
#include <optional>

#include "Clock.h"
#include "video/FrameBuffer.h"

class Pacer {
public:
    // 问缓冲：帧号不超过 due 的最新一帧是哪一帧。due 给 kNoFrame 就只问 newest 和 count。
    using Probe = std::function<FrameBuffer::View(uint64_t due)>;
    static constexpr uint64_t kNoFrame = FrameBuffer::kNoFrame;

    struct Config {
        double fps = 16.0;                        // HELLO 给的流帧率
        uint32_t targetFrames = 8;                // 目标深度，帧数
        int64_t graceNs = 50 * kNsPerMs;          // 该到的帧迟到多久算欠载
        uint32_t overDepthMargin = 2;             // 比目标深出这么多帧才追赶
        int64_t startTimeoutNs = 2 * kNsPerSecond;   // 起步最多等这么久
    };

    enum class State { Waiting, Running, Starved };

    struct Stats {
        uint64_t underruns = 0;   // 判为欠载的次数
        uint64_t repeats = 0;     // 欠载后重复显示上一帧的拍数
        uint64_t dropped = 0;     // 过时而主动跳过的帧数
    };

    void configure(const Config& config);

    // 回到起步：刚连上，或者按了重开。统计不清零，它们是整次会话的。
    void reset(int64_t nowNs);
    void setPaused(bool paused);

    // 每个显示刷新调一次。返回这一拍要显示的帧号，由调用方从缓冲里取走；不换帧时没有值。
    std::optional<uint64_t> tick(int64_t nowNs, const Probe& probe);

    State state(void) const { return m_state; }
    bool paused(void) const { return m_paused; }
    uint64_t shown(void) const { return m_shown; }   // 上一帧显示的；kNoFrame 表示还没有画面
    uint64_t due(void) const { return m_due; }       // 这一拍的名义帧号
    const Stats& stats(void) const { return m_stats; }
    const Config& config(void) const { return m_config; }

private:
    Config m_config;
    State m_state = State::Waiting;
    bool m_paused = false;
    uint64_t m_k0 = 0;             // 播放起点上的帧号
    int64_t m_t0 = 0;              // 播放起点的时刻
    uint64_t m_due = kNoFrame;
    uint64_t m_shown = kNoFrame;
    int64_t m_waitingSinceNs = 0;
    int64_t m_missingSinceNs = -1; // 第一次发现该到的帧没到的时刻；-1 表示没有缺帧
    Stats m_stats;
};
