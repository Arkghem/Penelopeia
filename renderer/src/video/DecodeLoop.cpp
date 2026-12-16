#include "video/DecodeLoop.h"

#include <cstdio>
#include <thread>

#include "Clock.h"

DecodeLoop::DecodeLoop(uint32_t width, uint32_t height, FrameCodec codec, FrameBuffer& buffer)
    : m_decoder(width, height, codec), m_buffer(buffer) {
    // 线程在函数体里起，不在初始化列表里：初始化列表按成员声明的顺序跑，m_thread 声明在互斥量、条件变量和
    // 队列的前面，在列表里起线程的话，新线程可能在它们构造好以前就跑进 run() 去锁互斥量。2026-12-14 在负载
    // 高的机器上撞到一次：解码线程一起来就 “mutex lock failed: Invalid argument”，渲染器启动时退出。
    m_thread = std::thread(&DecodeLoop::run, this);
}

DecodeLoop::~DecodeLoop() {
    {
        const std::lock_guard lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_all();
    m_thread.join();
}

size_t DecodeLoop::submit(wire::Frame&& frame) {
    const std::lock_guard lock(m_mutex);
    size_t dropped = 0;
    while (m_queue.size() >= kQueueLimit) {
        m_queue.pop_front();
        ++dropped;
    }
    m_queueDropped += dropped;
    m_queue.push_back(std::move(frame));
    m_wake.notify_one();
    return dropped;
}

void DecodeLoop::run(void) {
    while (true) {
        wire::Frame frame;
        {
            std::unique_lock lock(m_mutex);
            m_wake.wait(lock, [&] { return m_stop || !m_queue.empty(); });
            if (m_queue.empty()) {
                return;
            }
            frame = std::move(m_queue.front());
            m_queue.pop_front();
        }

        // B3b：重开请求发出以后、门槛设下以前，帧不接进缓冲（老块和新一轮首块之间的帧都丢，免得节拍器在
        // 老帧上起步）
        if (m_holdFrames.load(std::memory_order_relaxed)) {
            ++m_staleDropped;
            continue;
        }
        // B3b：重开换来的新一轮首块的门槛设了以后，chunk 号比它小的帧是上一轮的剩帧，在解码以前就丢；
        // 武装了清理的时候（门槛设下的第一帧，或按 R 以后的第一帧）把缓冲清掉、播放序号从新的一帧重新数
        //（--until-frame 的“第 N 个神经帧”从新一轮的首帧数）
        if (const uint32_t dropBefore = m_dropBeforeChunk.load(std::memory_order_relaxed); dropBefore > 0) {
            const bool armed = m_purgePending.load(std::memory_order_relaxed);
            if (armed) {
                m_staleDropped += m_buffer.clear();
                m_hasLast = false;
                m_purgePending.store(false, std::memory_order_relaxed);
            }
            if (frame.chunk < dropBefore) {
                ++m_staleDropped;
                continue;
            }
        }

        VideoFrame out;
        out.chunk = frame.chunk;
        out.idx = frame.idx;
        out.stride = frame.stride;
        out.tRecvNs = frame.tRecvNs;
        out.tGenStartSrvNs = frame.tGenStart;
        out.tReadySrvNs = frame.tReady;
        out.tSendSrvNs = frame.tSend;
        out.firstOfChunk = frame.firstOfChunk();

        // chunk 编号倒退或同 chunk 内序号倒退：云端重开了，缓冲里剩的都是上一轮的画面，清掉。
        // 播放序号（frameId）按连续帧号递增，而不是 chunk * stride + idx：一轮生成的第一个 chunk
        // 只有 13 帧（0..12），下一个 chunk 从 (chunk+1, 0) 开始，中间并没有缺帧；只有真正跳过
        // 整个 chunk（chunk 差值 > 1）时才把缺掉的帧数空出来。
        const bool regressed = m_hasLast &&
            (frame.chunk < m_lastChunk || (frame.chunk == m_lastChunk && frame.idx <= m_lastIdx));
        if (regressed) {
            m_buffer.clear();
            ++m_restarts;
            m_hasLast = false;
        }
        if (!m_hasLast) {
            out.frameId = 0;
        } else if (frame.chunk == m_lastChunk) {
            out.frameId = m_lastPlaySeq + static_cast<uint64_t>(frame.idx - m_lastIdx);
        } else {
            const uint64_t skippedChunks = static_cast<uint64_t>(frame.chunk - m_lastChunk - 1);
            out.frameId = m_lastPlaySeq + 1 + skippedChunks * frame.stride + frame.idx;
        }
        m_hasLast = true;
        m_lastChunk = frame.chunk;
        m_lastIdx = frame.idx;
        m_lastPlaySeq = out.frameId;

        out.rgba.resize(m_decoder.imageBytes());
        try {
            m_decoder.decode(frame.data.data(), frame.data.size(), out.rgba.data());
        } catch (const std::exception& e) {
            ++m_failed;
            // 解码失败只报前几次和之后的每一百次，免得刷屏
            if (m_failed <= 3 || m_failed % 100 == 0) {
                fprintf(stderr, "第 %llu 帧（chunk %u 的第 %u 帧）解不开：%s\n",
                        static_cast<unsigned long long>(out.frameId), out.chunk, unsigned(out.idx), e.what());
            }
            continue;
        }
        out.tDecodedNs = nowNs();
        m_buffer.push(std::move(out), nowNs());
        ++m_decoded;
    }
}

void DecodeLoop::dropFramesBefore(uint32_t chunk) {
    uint32_t current = m_dropBeforeChunk.load(std::memory_order_relaxed);
    while (chunk > current && !m_dropBeforeChunk.compare_exchange_weak(current, chunk,
                                                                      std::memory_order_relaxed)) {
    }
    m_purgePending.store(true, std::memory_order_relaxed);      // 每次都重新武装（按 R 以后也要清一次）
}

void DecodeLoop::holdFrames(bool on) {
    m_holdFrames.store(on, std::memory_order_relaxed);
}
