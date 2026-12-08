#pragma once

// 抖动缓冲：解码完、还没显示的帧，按帧号排好。解码线程往里放，主线程照节拍器的决定取。
// 收下来的帧只有三种去向：上屏；缓冲满了被挤掉；云端重开时清空。
// 这一侧的缓冲在 CPU 的内存里，GPU 一侧还有纹理环（TextureRing），两边的环数互不相干。

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

struct VideoFrame {
    uint64_t frameId = 0;         // 播放序号：同一轮内连续递增（首个 13 帧 chunk 后不留空洞；跳 chunk 时才留空）
    uint32_t chunk = 0;
    uint16_t idx = 0;
    uint16_t stride = 0;
    int64_t tRecvNs = 0;          // 下面三个是 Mac 的单调时钟
    int64_t tDecodedNs = 0;
    int64_t tEnqueueNs = 0;
    int64_t tGenStartSrvNs = 0;   // 下面三个是云端的单调时钟，原样保存，没有换算
    int64_t tReadySrvNs = 0;
    int64_t tSendSrvNs = 0;
    size_t depthAtEnqueue = 0;    // 放进去的时候缓冲里有几帧
    bool firstOfChunk = false;
    std::vector<uint8_t> rgba;    // 每行 rowPitch 字节，见 Decoder
};

class FrameBuffer {
public:
    static constexpr uint64_t kNoFrame = UINT64_MAX;

    // 给节拍器看的一眼
    struct View {
        bool empty = true;
        uint64_t oldest = kNoFrame;      // 最小的帧号
        uint64_t newest = kNoFrame;      // 最大的帧号
        size_t count = 0;                // 帧数
        uint64_t latestDue = kNoFrame;   // 帧号不超过 due 的最新一帧
    };

    explicit FrameBuffer(size_t capacity);

    FrameBuffer(const FrameBuffer&) = delete;
    FrameBuffer& operator=(const FrameBuffer&) = delete;

    // 解码线程：放进去。放不下就丢最旧的，返回丢掉的帧数。nowNs 记成 tEnqueueNs。
    size_t push(VideoFrame&& frame, int64_t nowNs);
    // 解码线程：帧号倒退说明云端重开了，清空。返回丢掉的帧数。
    size_t clear(void);
    void setCapacity(size_t capacity);

    // 主线程：看一眼。look(kNoFrame) 给出 newest 和 count；look(due) 另外给出 latestDue。
    View look(uint64_t due) const;
    // 主线程：取走 frameId 这一帧，比它旧的都丢掉，那是节拍器已经跳过的，由节拍器计数。
    std::optional<VideoFrame> take(uint64_t frameId);

    size_t overflowed(void) const;     // 因为缓冲满丢掉的总数
    size_t capacity(void) const;

private:
    mutable std::mutex m_mutex;
    std::deque<VideoFrame> m_frames;   // 帧号递增
    size_t m_capacity;
    size_t m_overflowed = 0;
};
