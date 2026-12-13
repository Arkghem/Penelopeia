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
};
