#pragma once

// 引擎相机的记录：每个 chunk 生成时相机在哪，每个隐帧之后又在哪。
//
// 数据来自 ACK 末尾的回显（PROTOCOL.md）：云端每个 chunk 回显它实际用的 4 个相对位姿。一轮生成的
// 第一个 chunk（ACK 带 FIRST）从单位矩阵起算，之后的 chunk 在上一个 chunk 结束时的位姿上累乘。
// 帧号对到隐帧的规则和引擎的 slot_first_frame 一样：一轮的第一个 chunk 是 1+4+4+4，其余 4+4+4+4。
//
// 渲染器不开 --poses 时 ACK 不带回显，位姿未知：poseOf 返回空。重投影要知道“上屏的这一帧是按哪个
// 相机位姿生成的”，靠的就是这里。
//
// 一个隐帧解出 4 张视频帧，这 4 张不是一个朝向：画面从上一个隐帧的朝向走到这一个的，第 j 张在
// (j+1)/4 处（C15，2026-12-13 在真模型上量的：data/metrics/2026-12-14_C15_frame_pose/RESULTS.md）。
// poseOf 给隐帧自己的位姿，poseOfFrame 给记在视频帧上的那一个；重投影用后者。

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include <glm/glm.hpp>

#include "camera/Camera.h"
#include "net/Wire.h"

namespace cam {

// 视频帧在一个隐帧里走到哪：第 j 张是 (j+1)/4。
constexpr std::array<double, kSlots> kFrameProgress{ 0.25, 0.5, 0.75, 1.0 };

class EngineTrack {
public:
    // 收到一个 ACK。主线程按到达的顺序喂进来，一条一个 chunk。
    void applyAck(const wire::Ack& ack);

    // 第 chunk 个 chunk 的第 idx 帧所属的隐帧生成完时引擎相机的位姿（c2w）：ACK 回显的那一个。未知时为空。
    std::optional<glm::dmat4> poseOf(uint32_t chunk, uint16_t idx) const;

    // 记在第 idx 帧上的位姿（c2w）：这个隐帧的 4 张视频帧从上一个隐帧的位姿走到它自己的，这一张在
    // kFrameProgress 处。关着插值（setFrameLerp(false)）时和 poseOf 相同。未知时为空。
    // progress 不是空指针时，把这一帧在隐帧里的位置写进去。
    std::optional<glm::dmat4> poseOfFrame(uint32_t chunk, uint16_t idx, double* progress = nullptr) const;

    // 这个 chunk 属于第几轮生成，从 0 数。没见过它的 ACK 时为空。
    std::optional<uint32_t> rolloutOf(uint32_t chunk) const;

    // 到目前为止开始过几轮。
    uint32_t rollouts(void) const { return m_rollouts; }

    // 第 rollout 轮目前最后一个已确认 chunk 结束时的引擎位姿（也就是下一个 chunk 的起点）；
    // 还没收到这一轮的 FIRST ACK、中间断过回显、或轮次对不上时返回空。给 ClientCamera::windowPoses 闭环追赶用。
    std::optional<glm::dmat4> latestPose(uint32_t rollout) const;

    // 按视频帧插值位姿开着还是关着。默认开着；关着时每个隐帧的 4 帧都用隐帧自己的位姿（--no-pose-lerp）。
    void setFrameLerp(bool on) { m_lerp = on; }
    bool frameLerp(void) const { return m_lerp; }

private:
    struct Chunk {
        bool first = false;                     // 一轮生成的第一个 chunk
        bool known = false;                     // 位姿来自回显
        uint32_t rollout = 0;
        std::array<glm::dmat4, kSlots> before{}; // 每个隐帧之前相机的位姿；第 0 个是上一个 chunk 结束时的
        std::array<glm::dmat4, kSlots> after{};  // 每个隐帧之后相机的位姿；第一个 chunk 的第 0 个是锚点
    };

    static constexpr size_t kMaxChunks = 64;

    std::unordered_map<uint32_t, Chunk> m_chunks;
    glm::dmat4 m_base{ 1.0 };       // 上一个 chunk 结束时相机的位姿
    bool m_baseKnown = false;       // 还没有回到过一轮的开头、或者中间有 chunk 没带回显时是 false
    uint32_t m_rollouts = 0;        // 已经开始过的轮数
    bool m_lerp = true;
};

// 一个 chunk 里的第 idx 帧是从第几个隐帧解出来的，和引擎的 slot_first_frame 一样。
// 超出这个 chunk 的帧时返回 -1。
int slotOfFrame(uint16_t idx, bool first);

// 第 idx 帧是它那个隐帧的第几张视频帧，0 到 3。一轮的第一个 chunk 的第 0 帧是锚点，只解出这一张，
// 算第 3 张。超出这个 chunk 的帧时返回 -1。
int frameInSlot(uint16_t idx, bool first);

// 玩家此刻的相机，和记在上屏的这一帧上的相机，放在同一套基准里。HUD 和 client_frames.csv 用。
struct PoseView {
    Look camera;                        // 玩家此刻的朝向
    glm::dvec3 cameraPos{ 0.0 };
    std::optional<Look> frame;          // 记在上屏的这一帧上的朝向（按视频帧插值以后的）；位姿未知时为空
    glm::dvec3 framePos{ 0.0 };
    double deltaDeg = 0.0;              // 两者之间的转角，也就是重投影要盖住的角度
    // 同样的两个位姿，原样留给重投影（Reproject.h）：4×4 才拿得到完整的旋转。位姿未知时都是空
    std::optional<glm::dmat4> frameC2w;
    std::optional<glm::dmat4> cameraInBase;   // 玩家此刻的相机，换到这一帧所属那一轮的基准里
    std::optional<Look> latent;         // 这一帧所属隐帧自己的朝向（ACK 回显的那个）；位姿未知时为空
    double frameProgress = 1.0;         // 这一帧在隐帧里的位置，kFrameProgress 的一格；关着插值时是 1
};

PoseView poseView(const ClientCamera& camera, const EngineTrack& track, uint32_t chunk, uint16_t idx);

} // namespace cam
