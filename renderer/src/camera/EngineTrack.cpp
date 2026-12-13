#include "camera/EngineTrack.h"

#include <algorithm>

namespace cam {

int slotOfFrame(uint16_t idx, bool first) {
    if (first) {
        if (idx == 0) {
            return 0;       // 锚点那个隐帧只解出一帧
        }
        return idx <= 12 ? (idx - 1) / 4 + 1 : -1;
    }
    return idx < 16 ? idx / 4 : -1;
}

int frameInSlot(uint16_t idx, bool first) {
    if (first) {
        return idx == 0 ? kSlots - 1 : (idx <= 12 ? (idx - 1) % 4 : -1);
    }
    return idx < 16 ? idx % 4 : -1;
}

namespace {

// 协议里的位姿是 16 个 float，行主序。
glm::dmat4 matOf(const float* rowMajor) {
    glm::dmat4 m(1.0);
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m[col][row] = rowMajor[row * 4 + col];
        }
    }
    return m;
}

} // namespace

void EngineTrack::applyAck(const wire::Ack& ack) {
    const bool first = (ack.flags & wire::ack::kFirst) != 0;
    if (!first && (ack.flags & wire::ack::kReset)) {
        return;             // 这一下重开中止了当时在生成的 chunk：它没有帧，位姿也无从谈起
    }
    const bool echoed = ack.poses.size() == static_cast<size_t>(kSlots) * 16;
    if (first) {
        ++m_rollouts;
        m_base = glm::dmat4(1.0);
        m_baseKnown = echoed;
    }
    Chunk c;
    c.first = first;
    c.rollout = m_rollouts > 0 ? m_rollouts - 1 : 0;   // 还没见过 FIRST 时只是占位，位姿未知
    c.known = m_baseKnown && echoed;
    glm::dmat4 p = m_base;
    if (c.known) {
        for (int i = 0; i < kSlots; ++i) {
            c.before[static_cast<size_t>(i)] = p;
            p = p * matOf(ack.poses.data() + static_cast<size_t>(i) * 16);
            c.after[static_cast<size_t>(i)] = p;
        }
    } else {
        c.before.fill(p);
        c.after.fill(p);
    }
    // 中间有一个 chunk 没带回显，它之后相机的位置就不知道了，直到下一轮从头开始
    m_base = p;
    m_baseKnown = c.known;
    m_chunks[ack.chunk] = c;
    if (m_chunks.size() > kMaxChunks) {
        uint32_t oldest = ack.chunk;
        for (const auto& [chunk, unused] : m_chunks) {
            oldest = std::min(oldest, chunk);
        }
        m_chunks.erase(oldest);
    }
}

std::optional<glm::dmat4> EngineTrack::poseOf(uint32_t chunk, uint16_t idx) const {
    const auto it = m_chunks.find(chunk);
    if (it == m_chunks.end() || !it->second.known) {
        return std::nullopt;
    }
    const int slot = slotOfFrame(idx, it->second.first);
    if (slot < 0) {
        return std::nullopt;
    }
    return it->second.after[static_cast<size_t>(slot)];
}

std::optional<glm::dmat4> EngineTrack::poseOfFrame(uint32_t chunk, uint16_t idx, double* progress) const {
    const auto it = m_chunks.find(chunk);
    if (it == m_chunks.end() || !it->second.known) {
        return std::nullopt;
    }
    const Chunk& c = it->second;
    const int slot = slotOfFrame(idx, c.first);
    const int frame = frameInSlot(idx, c.first);
    if (slot < 0 || frame < 0) {
        return std::nullopt;
    }
    const size_t i = static_cast<size_t>(slot);
    const double t = m_lerp ? kFrameProgress[static_cast<size_t>(frame)] : 1.0;
    if (progress != nullptr) {
        *progress = t;
    }
    // 隐帧自己的位姿（t 是 1）原样给回：关着插值时和以前逐位相同
    return blendPoses(c.before[i], c.after[i], t);
}

std::optional<uint32_t> EngineTrack::rolloutOf(uint32_t chunk) const {
    const auto it = m_chunks.find(chunk);
    if (it == m_chunks.end()) {
        return std::nullopt;
    }
    return it->second.rollout;
}

std::optional<glm::dmat4> EngineTrack::latestPose(uint32_t rollout) const {
    if (!m_baseKnown || m_rollouts == 0 || m_rollouts - 1 != rollout) {
        return std::nullopt;
    }
    return m_base;
}

PoseView poseView(const ClientCamera& camera, const EngineTrack& track, uint32_t chunk, uint16_t idx) {
    PoseView v;
    v.camera = camera.look();
    v.cameraPos = camera.position();
    const std::optional<glm::dmat4> latent = track.poseOf(chunk, idx);
    double progress = 1.0;
    const std::optional<glm::dmat4> pose = track.poseOfFrame(chunk, idx, &progress);
    const std::optional<uint32_t> rollout = track.rolloutOf(chunk);
    if (pose.has_value() && latent.has_value() && rollout.has_value()) {
        v.frame = lookOf(*pose);
        v.framePos = glm::dvec3((*pose)[3]);
        v.latent = lookOf(*latent);
        v.frameProgress = progress;
        // 这一帧可能来自上一轮：相机要先换回那一轮的基准
        const glm::dmat4 cameraInBase = camera.poseInBase(*rollout);
        v.deltaDeg = rotationBetweenDeg(*pose, cameraInBase);
        v.frameC2w = *pose;
        v.cameraInBase = cameraInBase;
    }
    return v;
}

} // namespace cam
