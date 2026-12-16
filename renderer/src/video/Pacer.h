#pragma once

// 节拍器：每个显示刷新决定一次，这一拍要不要换神经帧、换成哪一帧。
//
// 第 k 帧的名义显示时刻是 t0 + (k − k0) / fps：t0 是播放起点的时刻，k0 是起点上那一帧。
// 四条规则（B3 补上自适应播放速率；B3b 改起步深度和起步的放法）：
//   起步和重开  攒够起步深度的帧再起步（max(目标深度, startFrames)，默认 17：一轮的首块 13 帧加下一块的
//               头一组 4 帧——每轮的首块比正常节奏晚 0.37 到 0.8 秒，攒到目标深度 12 帧就在那里欠载，
//               B1 12 月 16 日量到），从最旧的那一帧放起；最多等 startTimeoutNs，等到头用现有的。
//   自适应速率  用时间常数 ~2 秒的指数滑动平均跟踪缓冲深度（平滑掉 1 Hz 成簇到达锯齿）；
//               偏离目标深度超过死区时，播放速率在 ±6% 内平滑微调（缺帧温和蓄水、略超温和追赶），
//               既不硬跳丢帧也不易欠载。在死区内速率严格为 1.0，与名义时刻逐位一致。
//   欠载与恢复  名义时刻到了的帧不在缓冲里，等过 graceNs 还没有：判为欠载，继续显示上一帧；
//               重新攒够目标深度后以最新帧为基准重新起步。
//   过载        缓冲比目标深出 overDepthMargin 以上（真正积压，非单 chunk 成簇峰值）：
//               往前跳到正好剩目标深度，跳过的算丢弃。
//
// 欠载恢复这一条是为真模型加的。G1 实测重开时帧流断 0.68 到 0.74 秒，之后的内容比墙上时钟晚这么多，
// 客户端不重新对齐的话，第一次重开以后每一帧都迟到。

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
        // 过载线在目标之上这么多帧。容忍一个 chunk 16 帧成簇到了（引擎比实时快时 0.3 秒里就到，桥接按“目标加
        // 4 帧”挡，峰是目标加 20 帧：12 月 15 日 B1 量到的），真正积压超出它才硬跳丢帧。原先是 10
        uint32_t overDepthMargin = 20;
        // 起步最多等这么久。B3b 以前是 2 秒：新的起步深度（17 帧）在真引擎的节奏下最慢约 3.8 秒才攒够
        // （重开的首块晚 0.37 到 0.8 秒，再加下一块），2 秒会先到，把起步深度整个绕过去
        int64_t startTimeoutNs = 5 * kNsPerSecond;
        // 起步深度（B3b，12 月 16 日）：攒够 max(目标深度, 这个数) 再起步，从最旧的一帧放起。17 = 一轮的
        // 首块 13 帧加下一块的头一组 4 帧。给 0 是 12 月 16 日以前的规则：只看目标深度，从“最新往回数目标
        // 深度”的那一帧放起（--start-frames 0 做对照，真模型上复现 B1 量到的起步欠载）
        uint32_t startFrames = 17;
        bool adaptiveRate = true;                 // B3：按平滑缓冲深度做 ±10% 自适应速率微调（盖住 5090 16.95 fps 稳态流）
        double rateDeadbandFrames = 1.5;          // 离目标深度在此帧数内不调速，保持精确 1.0×
        double rateGainPerFrame = 0.025;          // 超出死区每帧调节的比例（2.5%/帧）
        double rateMaxDelta = 0.10;               // 速率微调上限（±10%）
        double depthTauSeconds = 2.0;             // 深度低通滤波时间常数（平滑 1 Hz 成簇到达锯齿）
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
    // 暂停的是两边（B1：桥接让引擎也停下）。播放的时钟跟着停：解除以后从停下的那一帧接着放。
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
    int64_t m_lastTickNs = 0;      // 上一次 tick 的时刻（算 dt 供自适应速率与 EMA 用）
    double m_rateOffsetFrames = 0.0; // 自适应微调相对名义相位的累计偏移（帧）
    double m_emaDepth = 0.0;       // 指数平滑后的缓冲深度（帧）
    uint64_t m_due = kNoFrame;
    uint64_t m_shown = kNoFrame;
    int64_t m_waitingSinceNs = 0;
    int64_t m_missingSinceNs = -1; // 第一次发现该到的帧没到的时刻；-1 表示没有缺帧
    int64_t m_pauseSinceNs = -1;  // 暂停开始后的第一拍；-1 表示没有在暂停
    bool m_freshResume = false;   // 解除暂停以后的第一拍还没过：那时记下缓冲里已有的帧
    int64_t m_resumeDue = -1;     // 解除暂停时缓冲里已有的帧到这一号为止，不算积压；-1 表示没有
    Stats m_stats;
};
