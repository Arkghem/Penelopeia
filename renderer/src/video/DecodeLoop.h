#pragma once

// 解码线程：收线程把帧的字节交进来，解完放进抖动缓冲。
// 收线程只做 recv，解码放到这里，t_recv 不受解码耗时的影响。

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>

#include "net/Wire.h"
#include "video/Decoder.h"
#include "video/FrameBuffer.h"

class DecodeLoop {
public:
    // 队列里最多攒这么多条没解的帧，再多的挤掉最旧的。16 fps 下 32 条是两秒。
    static constexpr size_t kQueueLimit = 32;

    DecodeLoop(uint32_t width, uint32_t height, FrameCodec codec, FrameBuffer& buffer);
    ~DecodeLoop();

    DecodeLoop(const DecodeLoop&) = delete;
    DecodeLoop& operator=(const DecodeLoop&) = delete;

    // 收线程调用：交进来一条。返回因此挤掉的条数。
    size_t submit(wire::Frame&& frame);

    uint64_t decoded(void) const { return m_decoded; }      // 解完放进缓冲的帧数
    uint64_t failed(void) const { return m_failed; }        // 解不开的帧数
    size_t queueDropped(void) const { return m_queueDropped; }
    // 帧号倒退的次数，说明云端重开了。主线程看到它变了就重置节拍器。
    uint64_t restarts(void) const { return m_restarts; }
    // B3b：重开换来的新一轮首块到了（带 FIRST 的 ACK），chunk 号比它小的都是上一轮的剩帧，解码线程里
    // 直接丢掉，不接进缓冲；门槛以后的第一个帧来的时候把缓冲清掉、播放序号从它重新数。可以重复调（按 R
    // 以后再来一次），每次都重新武装一次清理。只往大调门槛。
    void dropFramesBefore(uint32_t chunk);
    // 上面丢掉的剩帧的总数（会话的 stale_frames_dropped 用）
    uint64_t staleDropped(void) const { return m_staleDropped; }
    // B3b：重开请求发出（连上、按 R）到带 FIRST 的 ACK 之间，帧先不接进缓冲：上一轮的剩帧和重开换来的
    // 首块之间隔着老块的帧，接进去会让节拍器在老帧上起步（门槛设下以前的竞态）。都记进 staleDropped
    void holdFrames(bool on);


private:
    void run(void);

    Decoder m_decoder;
    FrameBuffer& m_buffer;

    std::thread m_thread;       // 在构造函数的函数体里起（成员都构造完以后），别挪回初始化列表
    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::deque<wire::Frame> m_queue;
    bool m_stop = false;
    size_t m_queueDropped = 0;
    bool m_hasLast = false;
    uint32_t m_lastChunk = 0;
    uint16_t m_lastIdx = 0;
    uint64_t m_lastPlaySeq = 0;

    std::atomic<uint64_t> m_decoded{ 0 };
    std::atomic<uint64_t> m_failed{ 0 };
    std::atomic<uint64_t> m_restarts{ 0 };
    std::atomic<uint32_t> m_dropBeforeChunk{ 0 };   // B3b：chunk 号比它小的帧不接进缓冲
    std::atomic<uint64_t> m_staleDropped{ 0 };
    std::atomic<bool> m_purgePending{ false };      // 解码线程里：武装了还没做的那一次清理
    std::atomic<bool> m_holdFrames{ false };        // B3b：重开请求和带 FIRST 的 ACK 之间不接帧
};
