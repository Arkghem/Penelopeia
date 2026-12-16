#include "video/Pacer.h"

#include <algorithm>
#include <cmath>

void Pacer::configure(const Config& config) {
    m_config = config;
    m_config.targetFrames = std::max(1u, m_config.targetFrames);
}

void Pacer::reset(int64_t nowNs) {
    m_state = State::Waiting;
    m_waitingSinceNs = nowNs;
    m_lastTickNs = nowNs;
    m_rateOffsetFrames = 0.0;
    m_emaDepth = static_cast<double>(m_config.targetFrames);
    m_missingSinceNs = -1;
    m_pauseSinceNs = -1;
    m_freshResume = false;
    m_resumeDue = -1;
    m_shown = kNoFrame;
    m_due = kNoFrame;
}

void Pacer::setPaused(bool paused) {
    if (paused == m_paused) {
        return;
    }
    m_paused = paused;
    if (paused) {
        m_pauseSinceNs = m_lastTickNs;      // 上一拍（准到一拍以内）；起步落在暂停里时 tick 另记
        return;
    }
    // 解除：播放的时钟停了多久，起点就往后挪多久，名义帧号从停下的地方接着走
    if (m_pauseSinceNs >= 0 && m_state == State::Running) {
        m_t0 += m_lastTickNs - m_pauseSinceNs;
    }
    m_pauseSinceNs = -1;
    m_freshResume = true;
    m_missingSinceNs = -1;
}

std::optional<uint64_t> Pacer::tick(int64_t nowNs, const Probe& probe) {
    const FrameBuffer::View all = probe(kNoFrame);
    const double dt = (m_lastTickNs > 0 && nowNs > m_lastTickNs)
        ? std::clamp(static_cast<double>(nowNs - m_lastTickNs) / static_cast<double>(kNsPerSecond), 0.0, 0.25)
        : 0.0;
    m_lastTickNs = nowNs;

    if (m_state == State::Waiting) {
        // B3b：攒够起步深度再放（重开一轮的首块比正常节奏晚，攒到目标深度会在那里欠载，见 Pacer.h）。
        // startFrames 是 0 时的老规则留作对照（--start-frames 0）
        const bool legacy = m_config.startFrames == 0;
        const uint32_t startDepth = legacy ? m_config.targetFrames
                                           : std::max(m_config.targetFrames, m_config.startFrames);
        const bool enough = all.count >= startDepth;
        const bool waitedLong = all.count > 0 && nowNs - m_waitingSinceNs >= m_config.startTimeoutNs;
        if (!enough && !waitedLong) {
            return std::nullopt;
        }
        if (legacy) {
            // 从“最新往回数目标深度”的那一帧放起，深度最多是目标
            const size_t span = std::min<size_t>(all.count, m_config.targetFrames) - 1;
            m_k0 = all.newest >= span ? all.newest - span : 0;
        } else {
            m_k0 = all.oldest;      // 从最旧的一帧放起：上一轮的剩帧丢掉了的话，这就是新一轮的首帧。
                                    // 攒得多的时候（按着暂停起步）过载规则下一拍会跳
        }
        m_t0 = nowNs;
        m_rateOffsetFrames = 0.0;
        m_emaDepth = static_cast<double>(std::min<size_t>(all.count, m_config.targetFrames));
        m_state = State::Running;
        if (m_paused) {
            m_pauseSinceNs = nowNs;        // 起步落在暂停里：从这一拍起算停了多久
        }
    }
    if (m_paused) {
        return std::nullopt;
    }

    // B3 自适应播放速率：仅在 Running 且开启 adaptiveRate 时，按滤波后的缓冲深度做 ±6% 柔和调节。
    // 死区内 rateScale 严格等于 1.0，不改动 m_rateOffsetFrames，与名义公式逐位一致。
    double rateScale = 1.0;
    if (m_config.adaptiveRate && m_state == State::Running && dt > 0.0) {
        const double tau = std::max(m_config.depthTauSeconds, 0.1);
        const double alpha = 1.0 - std::exp(-dt / tau);
        m_emaDepth += (static_cast<double>(all.count) - m_emaDepth) * alpha;
        const double err = m_emaDepth - static_cast<double>(m_config.targetFrames);
        const double deadband = std::max(0.0, m_config.rateDeadbandFrames);
        if (std::abs(err) > deadband) {
            const double excess = err > 0.0 ? (err - deadband) : (err + deadband);
            const double delta = std::clamp(excess * m_config.rateGainPerFrame,
                                            -m_config.rateMaxDelta, m_config.rateMaxDelta);
            rateScale = 1.0 + delta;
        }
        if (rateScale != 1.0) {
            m_rateOffsetFrames += (rateScale - 1.0) * dt * m_config.fps;
        }
    }

    // 名义帧号：起点那一帧，加上走过的整帧数（叠加自适应速率的平滑相位偏移）
    const double nominal = static_cast<double>(nowNs - m_t0) / kNsPerSecond * m_config.fps;
    const double phase = std::max(0.0, nominal + m_rateOffsetFrames);
    m_due = m_k0 + static_cast<uint64_t>(phase);

    // 解除暂停以后的第一拍（B1）：引擎在暂停里最多还送来在途的那一个 chunk。缓冲里已有的帧照顺序放完，不算积压；
    // 多到“目标加桥接的余量（4 帧，--throttle-margin 的默认值）再加一个 chunk”还放不下（老桥接不停引擎、或者
    // 停得太久）就不放行，照下面的过载规则跳：两秒的 v0 暂停会攒下 40 帧上下，跳掉。
    if (m_freshResume) {
        m_freshResume = false;
        const uint64_t room = m_config.targetFrames + 4 + 16;
        m_resumeDue = (!all.empty && all.newest - std::min(m_due, all.newest) <= room) ? static_cast<int64_t>(all.newest) : -1;
    }

    // 过载：真实缓冲帧数和帧号跨度都比目标深出余量以上（排除 13 帧首块 stride 空洞造成的虚高），
    // 播放位置往前挪到正好剩目标深度。越过去的帧在下面换帧的时候一起记，这里不另记。
    if (!all.empty && m_due <= all.newest && static_cast<int64_t>(m_due) > m_resumeDue &&
        all.count > m_config.targetFrames + m_config.overDepthMargin &&
        all.newest - m_due > m_config.targetFrames + m_config.overDepthMargin) {
        m_k0 = all.newest - m_config.targetFrames;
        m_t0 = nowNs;
        m_rateOffsetFrames = 0.0;
        m_emaDepth = static_cast<double>(m_config.targetFrames);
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
        m_rateOffsetFrames = 0.0;
        m_emaDepth = static_cast<double>(m_config.targetFrames);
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
