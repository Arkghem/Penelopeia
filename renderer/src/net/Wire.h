#pragma once

// 协议在 C++ 这一侧的实现。字节布局以 protocol/wire.py 为准，这里是照它写的；
// test/wire_test.cpp 和 mock/test_wire_cpp.py 让两边对拍，改协议时三处一起改。

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace wire {

constexpr uint8_t kVersion = 1;
constexpr uint32_t kMaxPayload = 8u * 1024u * 1024u;   // 一张 832x464 的原始 RGB 帧是 1.16 MB
constexpr size_t kLengthSize = 4;                       // 每条消息前面的 u32 长度
constexpr size_t kHeadSize = 4;                         // version u8、type u8、reserved u16

enum Type : uint8_t {
    kHello = 0x01,     // 云端到 Mac，连接上的第一条
    kFrame = 0x02,     // 云端到 Mac，一帧
    kStats = 0x03,     // 云端到 Mac，每个 chunk 一条
    kAck = 0x04,       // 云端到 Mac，每个 chunk 一条：这个 chunk 消费的是哪次输入
    kLog = 0x05,       // 双向
    kControl = 0x10,   // Mac 到云端：按键、鼠标、位姿、缓冲深度
    kPing = 0x20,
    kPong = 0x21,
};

enum Codec : uint8_t { kRaw = 0, kJpeg = 1 };

namespace frame {
constexpr uint8_t kFirstOfChunk = 1 << 0;
}
namespace hello {
constexpr uint8_t kIntrinsics = 1 << 0;   // 场景和提示词后面还带着 4 个 float32 的内参
}
namespace ctrl {
constexpr uint8_t kReset = 1 << 0;
constexpr uint8_t kQuit = 1 << 1;
constexpr uint8_t kPoses = 1 << 2;    // CONTROL 的固定部分后面跟着 nPoses 个矩阵
constexpr uint8_t kPause = 1 << 3;
}
namespace ack {
constexpr uint8_t kReset = 1 << 0;    // 消费了一次重开，这个 chunk 开始新的一轮
constexpr uint8_t kFirst = 1 << 1;    // 一轮生成的第一个 chunk
}
// CONTROL 的 keys 位，和 wire.py 的 KEY_BITS 一致。两个 Shift 共用一位。
namespace keys {
constexpr uint16_t kW = 1 << 0;
constexpr uint16_t kA = 1 << 1;
constexpr uint16_t kS = 1 << 2;
constexpr uint16_t kD = 1 << 3;
constexpr uint16_t kQ = 1 << 4;
constexpr uint16_t kE = 1 << 5;
constexpr uint16_t kUp = 1 << 6;
constexpr uint16_t kDown = 1 << 7;
constexpr uint16_t kLeft = 1 << 8;
constexpr uint16_t kRight = 1 << 9;
constexpr uint16_t kShift = 1 << 10;
}

constexpr uint8_t kNoneU8 = 0xFF;
constexpr uint32_t kNoneU32 = 0xFFFFFFFF;

struct ProtocolError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Hello {
    uint16_t protocolVersion = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    float fps = 0.0f;
    uint16_t framesPerChunk = 0;
    uint8_t codec = 0;
    uint8_t flags = 0;
    int64_t tSend = 0;        // 云端的单调时钟
    int64_t unixMs = 0;
    std::string scene;
    std::string prompt;
    // 场景的内参 fx, fy, cx, cy，按 width x height 的像素。引擎的六个示例场景内参不一样（湖和长城 fx 415.5，
    // 城堡、小巷、龙 502.9，巨石阵 476.9），桥接按引擎的规则从场景的 intrinsics.npy 换算了带来；flags 的
    // 第 0 位是 1 时有。重投影用它。
    std::optional<std::array<float, 4>> intrinsics;
};

struct Frame {
    uint32_t chunk = 0;
    uint16_t idx = 0;
    uint16_t stride = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint8_t codec = 0;
    uint8_t flags = 0;
    int64_t tGenStart = 0;    // 以下是云端的单调时钟
    int64_t tReady = 0;
    int64_t tSend = 0;
    int64_t tRecvNs = 0;      // Mac 收到的时刻，收线程填，不在线上传
    std::vector<uint8_t> data;

    uint64_t frameId(void) const { return static_cast<uint64_t>(chunk) * stride + idx; }
    bool firstOfChunk(void) const { return (flags & frame::kFirstOfChunk) != 0; }
};

struct Stats {
    uint32_t chunk = 0;
    int64_t tGenStart = 0;
    int64_t tDitEnd = 0;
    int64_t tDecodeEnd = 0;
    int64_t tSend = 0;
    float sPerChunk = 0.0f;   // 第一个 chunk 是 NaN
    uint32_t frames = 0;
    uint32_t droppedChunks = 0;
    uint32_t queueChunks = 0;
    uint32_t vramUsedMb = 0;
    uint32_t vramTotalMb = 0;
};

struct Ack {
    uint32_t chunk = 0;
    uint32_t onsetSeq = kNoneU32;
    uint8_t flags = 0;
    std::optional<uint8_t> onsetSlot;
    std::optional<uint8_t> onsetSlotVis;
    std::optional<uint8_t> onsetIdx;
    std::optional<uint8_t> onsetIdxVis;
    int64_t tSample = 0;
    float slotMs = 0.0f;
    std::array<float, 6> axes{};   // forward、strafe、vertical、pitch、yaw、roll
    float timeScale = 1.0f;
    // 回显：这个 chunk 用的是客户端 CONTROL 里的位姿时才有，客户端只发按键时是空的。
    std::optional<int64_t> appliedTClient;   // 那条 CONTROL 的 t_client，客户端时钟
    std::vector<float> poses;                // 引擎实际用的相对位姿，每个 latent 16 个数，和 Control 一样是平的
};

struct Control {
    uint32_t seq = 0;
    int64_t tClient = 0;      // Mac 的单调时钟
    uint16_t keys = 0;
    uint16_t bufferDepth = 0; // 抖动缓冲里排队的帧数
    uint16_t bufferTarget = 0; // 抖动缓冲的目标深度（帧数）。B1：桥接按它和 bufferDepth 节流；老版本这里是保留的 0
    float dx = 0.0f;
    float dy = 0.0f;
    uint8_t flags = 0;
    std::vector<float> poses; // 每个 latent 16 个数，4x4，行主序
};

struct Ping {
    int64_t tSend = 0;
    uint32_t id = 0;
};

struct Pong {
    int64_t tEcho = 0;
    int64_t tRecv = 0;
    uint32_t id = 0;
};

struct Log {
    uint8_t level = 0;
    std::string text;
};

struct Unknown {
    uint8_t type = 0;
    std::vector<uint8_t> raw;
};

using Message = std::variant<Hello, Frame, Stats, Ack, Control, Ping, Pong, Log, Unknown>;

// 解一条已经去掉长度前缀的消息。版本不对、内容比字段短时抛 ProtocolError。
// 不认识的类型解成 Unknown，字段之后的字节不看，和 wire.decode 一样。
Message decode(const uint8_t* payload, size_t size);

// 以下三样是 Mac 发的，其余的 Mac 不发。返回值带长度前缀，可以直接写进 socket。
std::vector<uint8_t> encode(const Control& control);
std::vector<uint8_t> encode(const Ping& ping);
std::vector<uint8_t> encode(const Log& log);

// TCP 字节流的增量切分：喂进去的字节攒着，每攒够一条就交出去。
class Reader {
public:
    // 对每条完整的消息调用 fn(payload, 长度)。长度超过上限时抛 ProtocolError。
    template <typename Fn>
    void feed(const uint8_t* data, size_t size, Fn&& fn) {
        m_buffer.insert(m_buffer.end(), data, data + size);
        size_t offset = 0;
        while (m_buffer.size() - offset >= kLengthSize) {
            const uint32_t length = load<uint32_t>(m_buffer.data() + offset);
            if (length > kMaxPayload) {
                throw ProtocolError("message of " + std::to_string(length) + " bytes exceeds MAX_PAYLOAD " +
                                    std::to_string(kMaxPayload));
            }
            if (m_buffer.size() - offset < kLengthSize + length) {
                break;
            }
            fn(m_buffer.data() + offset + kLengthSize, static_cast<size_t>(length));
            offset += kLengthSize + length;
        }
        m_buffer.erase(m_buffer.begin(), m_buffer.begin() + static_cast<std::ptrdiff_t>(offset));
    }

private:
    template <typename T>
    static T load(const uint8_t* p) {
        T value;
        std::memcpy(&value, p, sizeof(T));
        return value;
    }
    std::vector<uint8_t> m_buffer;
};

// 对面机器单调时钟的偏移，由 PING 和 PONG 估：offset = t_recv − (t_send + rtt / 2)，
// 留下往返最小的那一次。算法和 wire.py 的 OffsetEstimator 相同。
class OffsetEstimator {
public:
    // 这一对的 (rtt, offset)。id 或回显的时间对不上时抛 ProtocolError。
    std::pair<int64_t, int64_t> add(const Ping& ping, const Pong& pong, int64_t tNowNs);
    std::optional<int64_t> bestRttNs(void) const { return m_bestRttNs; }
    int64_t offsetNs(void) const { return m_offsetNs; }
    uint32_t samples(void) const { return m_samples; }

private:
    std::optional<int64_t> m_bestRttNs;
    int64_t m_offsetNs = 0;
    uint32_t m_samples = 0;
};

} // namespace wire
