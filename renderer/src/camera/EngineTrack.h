#pragma once

// 引擎相机的记录：每个 chunk 生成时相机在哪，每个隐帧之后又在哪。
//
// 数据来自 ACK 末尾的回显（PROTOCOL.md）：云端每个 chunk 回显它实际用的 4 个相对位姿。一轮生成的
// 第一个 chunk（ACK 带 FIRST）从单位矩阵起算，之后的 chunk 在上一个 chunk 结束时的位姿上累乘。
// 帧号对到隐帧的规则和引擎的 slot_first_frame 一样：一轮的第一个 chunk 是 1+4+4+4，其余 4+4+4+4。
//
// 渲染器不开 --poses 时 ACK 不带回显，位姿未知：poseOf 返回空。重投影要知道“上屏的这一帧是按哪个
// 相机位姿生成的”，靠的就是这里。

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include <glm/glm.hpp>

#include "camera/Camera.h"
#include "net/Wire.h"

namespace cam {

class EngineTrack {
public:
    // 收到一个 ACK。主线程按到达的顺序喂进来，一条一个 chunk。
    void applyAck(const wire::Ack& ack);

    // 第 chunk 个 chunk 的第 idx 帧生成时引擎相机的位姿（c2w）。未知时为空。
    std::optional<glm::dmat4> poseOf(uint32_t chunk, uint16_t idx) const;

    // 这个 chunk 属于第几轮生成，从 0 数。没见过它的 ACK 时为空。
    std::optional<uint32_t> rolloutOf(uint32_t chunk) const;

    // 到目前为止开始过几轮。
    uint32_t rollouts(void) const { return m_rollouts; }

private:
    struct Chunk {
        bool first = false;                     // 一轮生成的第一个 chunk
        bool known = false;                     // 位姿来自回显
        uint32_t rollout = 0;
        std::array<glm::dmat4, kSlots> after{}; // 每个隐帧之后相机的位姿；第一个 chunk 的第 0 个是锚点
    };

    static constexpr size_t kMaxChunks = 64;

    std::unordered_map<uint32_t, Chunk> m_chunks;
    glm::dmat4 m_base{ 1.0 };       // 上一个 chunk 结束时相机的位姿
    bool m_baseKnown = false;       // 还没有回到过一轮的开头、或者中间有 chunk 没带回显时是 false
    uint32_t m_rollouts = 0;        // 已经开始过的轮数
};

// 一个 chunk 里的第 idx 帧是从第几个隐帧解出来的，和引擎的 slot_first_frame 一样。
// 超出这个 chunk 的帧时返回 -1。
int slotOfFrame(uint16_t idx, bool first);

// 玩家此刻的相机，和上屏的这一帧生成时的相机，放在同一套基准里。HUD 和 client_frames.csv 用。
struct PoseView {
    Look camera;                        // 玩家此刻的朝向
    glm::dvec3 cameraPos{ 0.0 };
    std::optional<Look> frame;          // 上屏的这一帧生成时的朝向；位姿未知时为空
    glm::dvec3 framePos{ 0.0 };
    double deltaDeg = 0.0;              // 两者之间的转角，也就是重投影要盖住的角度
    // 同样的两个位姿，原样留给重投影（Reproject.h）：4×4 才拿得到完整的旋转。位姿未知时都是空
    std::optional<glm::dmat4> frameC2w;
    std::optional<glm::dmat4> cameraInBase;   // 玩家此刻的相机，换到这一帧所属那一轮的基准里
};

PoseView poseView(const ClientCamera& camera, const EngineTrack& track, uint32_t chunk, uint16_t idx);

} // namespace cam
