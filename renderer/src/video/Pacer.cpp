#include "video/Pacer.h"

#include <algorithm>

void Pacer::configure(const Config& config) {
    m_config = config;
    m_config.targetFrames = std::max(1u, m_config.targetFrames);
}

void Pacer::reset(int64_t nowNs) {
    m_state = State::Waiting;
    m_waitingSinceNs = nowNs;
    m_missingSinceNs = -1;
    m_shown = kNoFrame;
    m_due = kNoFrame;
}

void Pacer::setPaused(bool paused) {
    m_paused = paused;
}

std::optional<uint64_t> Pacer::tick(int64_t nowNs, const Probe& probe) {
    const FrameBuffer::View all = probe(kNoFrame);

    if (m_state == State::Waiting) {
        const bool enough = all.count >= m_config.targetFrames;
        const bool waitedLong = all.count > 0 && nowNs - m_waitingSinceNs >= m_config.startTimeoutNs;
        if (!enough && !waitedLong) {
            return std::nullopt;
        }
        // 从最旧的那一帧放起，深度最多是目标
        const size_t span = std::min<size_t>(all.count, m_config.targetFrames) - 1;
        m_k0 = all.newest >= span ? all.newest - span : 0;
        m_t0 = nowNs;
        m_state = State::Running;
    }
    if (m_paused) {
        return std::nullopt;
    }

    // 名义帧号：起点那一帧，加上走过的整帧数
    m_due = m_k0 + static_cast<uint64_t>(static_cast<double>(nowNs - m_t0) / kNsPerSecond * m_config.fps);

    // 过载：缓冲比目标深出余量以上，播放位置往前挪，正好剩目标深度。
    // 越过去的帧在下面换帧的时候一起记，这里不另记。
    if (!all.empty && m_due <= all.newest &&
        all.newest - m_due > m_config.targetFrames + m_config.overDepthMargin) {
        m_k0 = all.newest - m_config.targetFrames;
        m_t0 = nowNs;
        m_due = m_k0;
    }

    FrameBuffer::View ready = probe(m_due);

    if (m_state == State::Starved) {
        // 欠载恢复：攒够目标深度再继续，多出来的丢掉，以最新的一帧为基准重新起步
        if (all.count < m_config.targetFrames) {
            ++m_stats.repeats;
            return std::nullopt;
        }
        m_k0 = all.newest + 1 >= m_config.targetFrames ? all.newest - m_config.targetFrames + 1 : 0;
        m_t0 = nowNs;
        m_due = m_k0;
        m_state = State::Running;
        m_missingSinceNs = -1;
        ready = probe(m_due);
    }

    // 没有可显示的新帧：不超过 due 的只有已经放过的，或者一个都没有。下一帧还不到时候，或者它迟到了。
    if (ready.latestDue == kNoFrame || (m_shown != kNoFrame && ready.latestDue <= m_shown)) {
        if (m_shown != kNoFrame && m_due <= m_shown) {
            return std::nullopt;
        }
        if (m_missingSinceNs < 0) {
            m_missingSinceNs = nowNs;
        }
        if (nowNs - m_missingSinceNs >= m_config.graceNs) {
            if (m_state != State::Starved) {
                m_state = State::Starved;
                ++m_stats.underruns;
            }
            ++m_stats.repeats;
        }
        return std::nullopt;
    }

    // 换到这一帧。中间被越过去的帧是过时的，记为丢弃。
    if (m_shown != kNoFrame) {
        m_stats.dropped += ready.latestDue - m_shown - 1;
    }
    m_missingSinceNs = -1;
    m_shown = ready.latestDue;
    return m_shown;
}
