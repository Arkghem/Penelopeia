#include "video/DecodeLoop.h"

#include <cstdio>

#include "Clock.h"

DecodeLoop::DecodeLoop(uint32_t width, uint32_t height, FrameCodec codec, FrameBuffer& buffer)
    : m_decoder(width, height, codec), m_buffer(buffer), m_thread(&DecodeLoop::run, this) {}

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

        VideoFrame out;
        out.frameId = frame.frameId();
        out.chunk = frame.chunk;
        out.idx = frame.idx;
        out.stride = frame.stride;
        out.tRecvNs = frame.tRecvNs;
        out.tGenStartSrvNs = frame.tGenStart;
        out.tReadySrvNs = frame.tReady;
        out.tSendSrvNs = frame.tSend;
        out.firstOfChunk = frame.firstOfChunk();

        // 帧号倒退：云端重开了，缓冲里剩的都是上一轮的画面，清掉
        if (m_lastFrameId != FrameBuffer::kNoFrame && out.frameId < m_lastFrameId) {
            m_buffer.clear();
            ++m_restarts;
        }
        m_lastFrameId = out.frameId;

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
