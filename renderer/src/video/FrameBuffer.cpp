#include "video/FrameBuffer.h"

FrameBuffer::FrameBuffer(size_t capacity) : m_capacity(capacity == 0 ? 1 : capacity) {}

size_t FrameBuffer::push(VideoFrame&& frame, int64_t nowNs) {
    const std::lock_guard lock(m_mutex);
    size_t dropped = 0;
    while (m_frames.size() >= m_capacity && !m_frames.empty()) {
        m_frames.pop_front();
        ++dropped;
    }
    frame.tEnqueueNs = nowNs;
    frame.depthAtEnqueue = m_frames.size() + 1;
    m_frames.push_back(std::move(frame));
    m_overflowed += dropped;
    return dropped;
}

size_t FrameBuffer::clear(void) {
    const std::lock_guard lock(m_mutex);
    const size_t dropped = m_frames.size();
    m_frames.clear();
    return dropped;
}

void FrameBuffer::setCapacity(size_t capacity) {
    const std::lock_guard lock(m_mutex);
    m_capacity = capacity == 0 ? 1 : capacity;
    while (m_frames.size() > m_capacity) {
        m_frames.pop_front();
        ++m_overflowed;
    }
}

FrameBuffer::View FrameBuffer::look(uint64_t due) const {
    const std::lock_guard lock(m_mutex);
    View view;
    view.empty = m_frames.empty();
    view.count = m_frames.size();
    if (view.empty) {
        return view;
    }
    view.oldest = m_frames.front().frameId;
    view.newest = m_frames.back().frameId;
    for (auto it = m_frames.rbegin(); it != m_frames.rend(); ++it) {
        if (it->frameId <= due) {
            view.latestDue = it->frameId;
            break;
        }
    }
    return view;
}

std::optional<VideoFrame> FrameBuffer::take(uint64_t frameId) {
    if (frameId == kNoFrame) {
        return std::nullopt;
    }
    const std::lock_guard lock(m_mutex);
    while (!m_frames.empty() && m_frames.front().frameId < frameId) {
        m_frames.pop_front();
    }
    if (m_frames.empty() || m_frames.front().frameId != frameId) {
        return std::nullopt;
    }
    VideoFrame frame = std::move(m_frames.front());
    m_frames.pop_front();
    return frame;
}

size_t FrameBuffer::overflowed(void) const {
    const std::lock_guard lock(m_mutex);
    return m_overflowed;
}

size_t FrameBuffer::capacity(void) const {
    const std::lock_guard lock(m_mutex);
    return m_capacity;
}
