#include "net/Wire.h"

#include <cmath>

namespace wire {
namespace {

// 协议是小端。这台 Mac 也是，所以字段直接按字节拷贝；换到大端机器上这里编不过。
static_assert(std::endian::native == std::endian::little, "the protocol is little-endian");

template <typename T>
T load(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

template <typename T>
void push(std::vector<uint8_t>& out, T value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

// 带上长度前缀和头的一条完整消息。
std::vector<uint8_t> message(Type type, std::vector<uint8_t>&& body) {
    std::vector<uint8_t> out;
    out.reserve(kLengthSize + kHeadSize + body.size());
    push<uint32_t>(out, static_cast<uint32_t>(kHeadSize + body.size()));
    push<uint8_t>(out, kVersion);
    push<uint8_t>(out, static_cast<uint8_t>(type));
    push<uint16_t>(out, 0);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

// 按字段往前走。内容比字段短就报错，报出是哪种消息。
class Cursor {
public:
    Cursor(const uint8_t* data, size_t size, const char* what) : m_p(data), m_left(size), m_what(what) {}

    template <typename T>
    T take(void) {
        if (m_left < sizeof(T)) {
            throw ProtocolError(std::string(m_what) + " is shorter than its fields");
        }
        const T value = load<T>(m_p);
        m_p += sizeof(T);
        m_left -= sizeof(T);
        return value;
    }

    std::vector<uint8_t> takeBytes(size_t count) {
        if (m_left < count) {
            throw ProtocolError(std::string(m_what) + " is shorter than its fields");
        }
        std::vector<uint8_t> out(m_p, m_p + count);
        m_p += count;
        m_left -= count;
        return out;
    }

    // 固定部分后面还剩多少字节
    size_t left(void) const { return m_left; }

private:
    const uint8_t* m_p;
    size_t m_left;
    const char* m_what;
};

const char* nameOf(uint8_t type) {
    switch (type) {
        case kHello: return "HELLO";
        case kFrame: return "FRAME";
        case kStats: return "STATS";
        case kAck: return "ACK";
        case kControl: return "CONTROL";
        case kPing: return "PING";
        case kPong: return "PONG";
        case kLog: return "LOG";
        default: return "message";
    }
}

std::optional<uint8_t> orNone(uint8_t value) {
    if (value == kNoneU8) {
        return std::nullopt;
    }
    return value;
}

} // namespace

Message decode(const uint8_t* payload, size_t size) {
    if (size < kHeadSize) {
        throw ProtocolError("payload shorter than the " + std::to_string(kHeadSize) + "-byte header");
    }
    const uint8_t version = payload[0];
    const uint8_t type = payload[1];
    if (version != kVersion) {
        throw ProtocolError("unsupported protocol version " + std::to_string(version) +
                            " (this build speaks " + std::to_string(kVersion) + ")");
    }
    Cursor c(payload + kHeadSize, size - kHeadSize, nameOf(type));

    switch (type) {
        case kHello: {
            Hello m;
            m.protocolVersion = c.take<uint16_t>();
            m.width = c.take<uint16_t>();
            m.height = c.take<uint16_t>();
            m.fps = c.take<float>();
            m.framesPerChunk = c.take<uint16_t>();
            m.codec = c.take<uint8_t>();
            m.flags = c.take<uint8_t>();
            m.tSend = c.take<int64_t>();
            m.unixMs = c.take<int64_t>();
            const uint16_t sceneLen = c.take<uint16_t>();
            const uint16_t promptLen = c.take<uint16_t>();
            const std::vector<uint8_t> scene = c.takeBytes(sceneLen);
            const std::vector<uint8_t> prompt = c.takeBytes(promptLen);
            m.scene.assign(scene.begin(), scene.end());
            m.prompt.assign(prompt.begin(), prompt.end());
            if (m.flags & hello::kIntrinsics) {
                std::array<float, 4> k{};
                for (float& v : k) {
                    v = c.take<float>();
                }
                m.intrinsics = k;
            }
            return m;
        }
        case kFrame: {
            Frame m;
            m.chunk = c.take<uint32_t>();
            m.idx = c.take<uint16_t>();
            m.stride = c.take<uint16_t>();
            m.width = c.take<uint16_t>();
            m.height = c.take<uint16_t>();
            m.codec = c.take<uint8_t>();
            m.flags = c.take<uint8_t>();
            m.tGenStart = c.take<int64_t>();
            m.tReady = c.take<int64_t>();
            m.tSend = c.take<int64_t>();
            const uint32_t payloadLen = c.take<uint32_t>();
            m.data = c.takeBytes(payloadLen);
            return m;
        }
        case kStats: {
            Stats m;
            m.chunk = c.take<uint32_t>();
            m.tGenStart = c.take<int64_t>();
            m.tDitEnd = c.take<int64_t>();
            m.tDecodeEnd = c.take<int64_t>();
            m.tSend = c.take<int64_t>();
            m.sPerChunk = c.take<float>();
            m.frames = c.take<uint32_t>();
            m.droppedChunks = c.take<uint32_t>();
            m.queueChunks = c.take<uint32_t>();
            m.vramUsedMb = c.take<uint32_t>();
            m.vramTotalMb = c.take<uint32_t>();
            return m;
        }
        case kAck: {
            Ack m;
            m.chunk = c.take<uint32_t>();
            m.onsetSeq = c.take<uint32_t>();
            m.flags = c.take<uint8_t>();
            const uint8_t slot = c.take<uint8_t>();
            const uint8_t slotVis = c.take<uint8_t>();
            const uint8_t idx = c.take<uint8_t>();
            const uint8_t idxVis = c.take<uint8_t>();
            m.tSample = c.take<int64_t>();
            m.slotMs = c.take<float>();
            for (float& axis : m.axes) {
                axis = c.take<float>();
            }
            m.timeScale = c.take<float>();
            // 没有 onset 时四个字段都不看，和 wire.decode 一样
            if (m.onsetSeq != kNoneU32) {
                m.onsetSlot = orNone(slot);
                m.onsetSlotVis = orNone(slotVis);
                m.onsetIdx = orNone(idx);
                m.onsetIdxVis = orNone(idxVis);
            }
            // 固定部分后面还有字节就是回显：这个 chunk 用的是客户端 CONTROL 里的位姿。
            // 有没有按长度判断，和 wire.decode 一样。
            if (c.left() > 0) {
                m.appliedTClient = c.take<int64_t>();
                const uint8_t nPoses = c.take<uint8_t>();
                m.poses.resize(static_cast<size_t>(nPoses) * 16);
                for (float& value : m.poses) {
                    value = c.take<float>();
                }
            }
            return m;
        }
        case kControl: {
            Control m;
            m.seq = c.take<uint32_t>();
            m.tClient = c.take<int64_t>();
            m.keys = c.take<uint16_t>();
            m.bufferDepth = c.take<uint16_t>();
            m.dx = c.take<float>();
            m.dy = c.take<float>();
            m.flags = c.take<uint8_t>();
            const uint8_t nPoses = c.take<uint8_t>();
            m.bufferTarget = c.take<uint16_t>();
            m.poses.resize(static_cast<size_t>(nPoses) * 16);
            for (float& value : m.poses) {
                value = c.take<float>();
            }
            return m;
        }
        case kPing: {
            Ping m;
            m.tSend = c.take<int64_t>();
            m.id = c.take<uint32_t>();
            return m;
        }
        case kPong: {
            Pong m;
            m.tEcho = c.take<int64_t>();
            m.tRecv = c.take<int64_t>();
            m.id = c.take<uint32_t>();
            return m;
        }
        case kLog: {
            Log m;
            m.level = c.take<uint8_t>();
            const uint16_t length = c.take<uint16_t>();
            const std::vector<uint8_t> text = c.takeBytes(length);
            m.text.assign(text.begin(), text.end());
            return m;
        }
        default: {
            Unknown m;
            m.type = type;
            m.raw.assign(payload + kHeadSize, payload + size);
            return m;
        }
    }
}

std::vector<uint8_t> encode(const Control& control) {
    std::vector<uint8_t> body;
    push<uint32_t>(body, control.seq);
    push<int64_t>(body, control.tClient);
    push<uint16_t>(body, control.keys);
    push<uint16_t>(body, control.bufferDepth);
    push<float>(body, control.dx);
    push<float>(body, control.dy);
    uint8_t flags = control.flags;
    if (!control.poses.empty()) {
        flags |= ctrl::kPoses;
    }
    push<uint8_t>(body, flags);
    push<uint8_t>(body, static_cast<uint8_t>(control.poses.size() / 16));
    push<uint16_t>(body, control.bufferTarget);
    for (float value : control.poses) {
        push<float>(body, value);
    }
    return message(kControl, std::move(body));
}

std::vector<uint8_t> encode(const Ping& ping) {
    std::vector<uint8_t> body;
    push<int64_t>(body, ping.tSend);
    push<uint32_t>(body, ping.id);
    return message(kPing, std::move(body));
}

std::vector<uint8_t> encode(const Log& log) {
    std::vector<uint8_t> body;
    push<uint8_t>(body, log.level);
    push<uint16_t>(body, static_cast<uint16_t>(log.text.size()));
    body.insert(body.end(), log.text.begin(), log.text.end());
    return message(kLog, std::move(body));
}

std::pair<int64_t, int64_t> OffsetEstimator::add(const Ping& ping, const Pong& pong, int64_t tNowNs) {
    if (pong.id != ping.id || pong.tEcho != ping.tSend) {
        throw ProtocolError("pong does not match the ping");
    }
    const int64_t rtt = tNowNs - ping.tSend;
    const int64_t offset = pong.tRecv - (ping.tSend + rtt / 2);
    ++m_samples;
    if (!m_bestRttNs || rtt < *m_bestRttNs) {
        m_bestRttNs = rtt;
        m_offsetNs = offset;
    }
    return { rtt, offset };
}

} // namespace wire
