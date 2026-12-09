#pragma once

// 桥接在客户端这边的状态汇合点：收线程往这里写（HELLO、帧、STATS、ACK、PONG、LOG），
// 主线程从这里等 HELLO、查最新状态、取统计样本。帧本身直接交给 DecodeLoop，不经过主线程的锁。

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "net/NetClient.h"
#include "net/Wire.h"

class DecodeLoop;

class Bridge : public NetEvents {
public:
    // HUD 和指标要用到的那一份只读快照。
    struct Snapshot {
        bool disconnected = false;
        std::optional<wire::Stats> latestStats;
        std::optional<wire::Ack> latestAck;
        std::optional<int64_t> bestRttNs;
        int64_t offsetNs = 0;
        uint32_t offsetSamples = 0;
        uint64_t framesReceived = 0;
        uint64_t statsReceived = 0;
        uint64_t acksReceived = 0;
        std::vector<float> recentChunkSec;      // 最近若干个 chunk 的 s_per_chunk，给 HUD 画曲线
        std::vector<double> recentRttMs;        // 最近的往返时间，用来算 p50
        std::vector<std::string> recentLogs;
    };

    // 等到对端发来 HELLO，最多等 timeoutMs 毫秒。连断了或者超时都抛 std::runtime_error。
    wire::Hello waitForHello(int timeoutMs = 5000);

    // 接上或摘掉解码线程。接上之前已经先到的帧会在这里顺次交进去，不丢开头的几帧。
    // 析构 DecodeLoop 之前要么先停掉 NetClient，要么调 attachDecodeLoop(nullptr)。
    void attachDecodeLoop(DecodeLoop* decode);

    // 发 PING 之前先记下来，收到对应的 PONG 时才能算往返时间和时钟偏移。
    void recordPing(const wire::Ping& ping);

    bool disconnected(void) const { return m_disconnected; }
    Snapshot snapshot(void) const;
    // 取走上次调用之后新到的 STATS，给写 engine_chunks.csv 用。
    std::vector<wire::Stats> takePendingStats(void);
    // 取走新到的往返时间样本（纳秒），给写 client_session.csv 用。
    std::vector<int64_t> takePendingRttNs(void);
    // 取走上次调用之后新到的 ACK，给引擎相机的记录用（camera/EngineTrack）。
    std::vector<wire::Ack> takePendingAcks(void);

    void onHello(const wire::Hello& hello) override;
    void onFrame(wire::Frame&& frame) override;
    void onStats(const wire::Stats& stats) override;
    void onAck(const wire::Ack& ack) override;
    void onLog(const wire::Log& log) override;
    void onPong(const wire::Pong& pong, int64_t tNowNs) override;
    void onDisconnected(void) override;

private:
    static constexpr size_t kMaxChunkHistory = 120;
    static constexpr size_t kMaxRttHistory = 64;
    static constexpr size_t kMaxPendingPings = 32;
    static constexpr size_t kMaxPendingAcks = 64;
    static constexpr size_t kMaxLogHistory = 8;

    mutable std::mutex m_mutex;
    std::condition_variable m_helloReady;
    std::optional<wire::Hello> m_hello;
    std::atomic<bool> m_disconnected{ false };

    std::mutex m_decodeMutex;
    DecodeLoop* m_decode = nullptr;
    std::deque<wire::Frame> m_earlyFrames;

    std::optional<wire::Stats> m_latestStats;
    std::optional<wire::Ack> m_latestAck;
    std::vector<wire::Stats> m_pendingStats;
    std::deque<wire::Ack> m_pendingAcks;
    std::deque<float> m_recentChunkSec;

    std::deque<wire::Ping> m_pendingPings;
    wire::OffsetEstimator m_offset;
    std::deque<double> m_recentRttMs;
    std::vector<int64_t> m_pendingRttNs;

    std::deque<std::string> m_recentLogs;
    uint64_t m_framesReceived = 0;
    uint64_t m_statsReceived = 0;
    uint64_t m_acksReceived = 0;
};
