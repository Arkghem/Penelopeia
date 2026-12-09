#include "net/Bridge.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "Clock.h"
#include "video/DecodeLoop.h"

wire::Hello Bridge::waitForHello(int timeoutMs) {
    std::unique_lock lock(m_mutex);
    const bool ok = m_helloReady.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                                          [&] { return m_hello.has_value() || m_disconnected.load(); });
    if (m_hello.has_value()) {
        return *m_hello;
    }
    if (m_disconnected) {
        throw std::runtime_error("还没收到 HELLO 连接就断了");
    }
    if (!ok) {
        throw std::runtime_error("等了 " + std::to_string(timeoutMs) + " 毫秒还没有收到 HELLO");
    }
    throw std::runtime_error("等 HELLO 失败");
}

void Bridge::attachDecodeLoop(DecodeLoop* decode) {
    const std::lock_guard lock(m_decodeMutex);
    m_decode = decode;
    if (m_decode != nullptr) {
        while (!m_earlyFrames.empty()) {
            m_decode->submit(std::move(m_earlyFrames.front()));
            m_earlyFrames.pop_front();
        }
    }
}

void Bridge::recordPing(const wire::Ping& ping) {
    const std::lock_guard lock(m_mutex);
    while (m_pendingPings.size() >= kMaxPendingPings) {
        m_pendingPings.pop_front();
    }
    m_pendingPings.push_back(ping);
}

Bridge::Snapshot Bridge::snapshot(void) const {
    const std::lock_guard lock(m_mutex);
    Snapshot out;
    out.disconnected = m_disconnected.load();
    out.latestStats = m_latestStats;
    out.latestAck = m_latestAck;
    out.bestRttNs = m_offset.bestRttNs();
    out.offsetNs = m_offset.offsetNs();
    out.offsetSamples = m_offset.samples();
    out.framesReceived = m_framesReceived;
    out.statsReceived = m_statsReceived;
    out.acksReceived = m_acksReceived;
    out.recentChunkSec.assign(m_recentChunkSec.begin(), m_recentChunkSec.end());
    out.recentRttMs.assign(m_recentRttMs.begin(), m_recentRttMs.end());
    out.recentLogs.assign(m_recentLogs.begin(), m_recentLogs.end());
    return out;
}

std::vector<wire::Stats> Bridge::takePendingStats(void) {
    const std::lock_guard lock(m_mutex);
    std::vector<wire::Stats> out;
    out.swap(m_pendingStats);
    return out;
}

std::vector<int64_t> Bridge::takePendingRttNs(void) {
    const std::lock_guard lock(m_mutex);
    std::vector<int64_t> out;
    out.swap(m_pendingRttNs);
    return out;
}

std::vector<wire::Ack> Bridge::takePendingAcks(void) {
    const std::lock_guard lock(m_mutex);
    std::vector<wire::Ack> out(m_pendingAcks.begin(), m_pendingAcks.end());
    m_pendingAcks.clear();
    return out;
}

void Bridge::onHello(const wire::Hello& hello) {
    {
        const std::lock_guard lock(m_mutex);
        m_hello = hello;
    }
    m_helloReady.notify_all();
}

void Bridge::onFrame(wire::Frame&& frame) {
    {
        const std::lock_guard lock(m_mutex);
        ++m_framesReceived;
    }
    const std::lock_guard decodeLock(m_decodeMutex);
    if (m_decode != nullptr) {
        m_decode->submit(std::move(frame));
        return;
    }
    while (m_earlyFrames.size() >= DecodeLoop::kQueueLimit) {
        m_earlyFrames.pop_front();
    }
    m_earlyFrames.push_back(std::move(frame));
}

void Bridge::onStats(const wire::Stats& stats) {
    const std::lock_guard lock(m_mutex);
    m_latestStats = stats;
    ++m_statsReceived;
    m_pendingStats.push_back(stats);
    if (std::isfinite(stats.sPerChunk)) {
        if (m_recentChunkSec.size() >= kMaxChunkHistory) {
            m_recentChunkSec.pop_front();
        }
        m_recentChunkSec.push_back(stats.sPerChunk);
    }
}

void Bridge::onAck(const wire::Ack& ack) {
    const std::lock_guard lock(m_mutex);
    m_latestAck = ack;
    ++m_acksReceived;
    // 主循环每一拍都取走。它要是很久不来（窗口被挡住），只留最近的：引擎相机的记录只按顺序用
    if (m_pendingAcks.size() >= kMaxPendingAcks) {
        m_pendingAcks.pop_front();
    }
    m_pendingAcks.push_back(ack);
}

void Bridge::onLog(const wire::Log& log) {
    fprintf(stderr, "[桥接] %s\n", log.text.c_str());
    const std::lock_guard lock(m_mutex);
    if (m_recentLogs.size() >= kMaxLogHistory) {
        m_recentLogs.pop_front();
    }
    m_recentLogs.push_back(log.text);
}

void Bridge::onPong(const wire::Pong& pong, int64_t tNowNs) {
    const std::lock_guard lock(m_mutex);
    for (auto it = m_pendingPings.begin(); it != m_pendingPings.end(); ++it) {
        if (it->id == pong.id) {
            const wire::Ping ping = *it;
            m_pendingPings.erase(it);
            try {
                const auto [rttNs, _] = m_offset.add(ping, pong, tNowNs);
                if (m_recentRttMs.size() >= kMaxRttHistory) {
                    m_recentRttMs.pop_front();
                }
                m_recentRttMs.push_back(static_cast<double>(rttNs) / kNsPerMs);
                m_pendingRttNs.push_back(rttNs);
            } catch (const std::exception& e) {
                fprintf(stderr, "忽略异常的 PONG：%s\n", e.what());
            }
            return;
        }
    }
}

void Bridge::onDisconnected(void) {
    m_disconnected = true;
    m_helloReady.notify_all();
}
