// wire_test：协议的 C++ 编解码和 wire.py 对拍用的程序，由 mock/test_wire_cpp.py 驱动。
//
//   wire_test decode <文件> [每次喂的字节数]   读一个 TCP 字节流文件，切出消息、解码，每条印一行 JSON
//   wire_test emit <文件>                     把 C++ 这边编的 CONTROL、PING、LOG 写成字节流
//
// JSON 里 float 用 9 位有效数字印，NaN 印成字符串 "nan"；数据的字节印成十六进制；
// 字段名和 wire.py 的 _*_F 一致。
// 退出码：0 正常；3 是协议错误（信息在 stderr）；1 是别的异常。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "net/Wire.h"

namespace {

std::string jsonString(const std::string& s) {
    static const char* digits = "0123456789abcdef";
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += std::string("\\u00") + digits[c >> 4] + digits[c & 15];
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

std::string jsonFloat(float value) {
    if (std::isnan(value)) return "\"nan\"";
    if (std::isinf(value)) return value > 0 ? "\"inf\"" : "\"-inf\"";
    char buffer[64];
    snprintf(buffer, sizeof buffer, "%.9g", static_cast<double>(value));
    return buffer;
}

std::string hex(const std::vector<uint8_t>& bytes) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    for (uint8_t b : bytes) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

// 一行一个 JSON 对象。field() 把值写成 JSON（字符串转义加引号，数字原样）；
// raw() 把已经拼好的 JSON 片段原样接上去，比如数组。
class Line {
public:
    Line& field(const char* name, const std::string& value) { return raw(name, jsonString(value)); }
    // long long 和 long 各要一份：macOS 上 int64_t 是 long long，glibc 上是 long，
    // 只有前两个重载时另一个平台上报二义
    Line& field(const char* name, long long value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, unsigned long long value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, long value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, unsigned long value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, int value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, unsigned value) { return raw(name, std::to_string(value)); }
    Line& field(const char* name, float value) { return raw(name, jsonFloat(value)); }
    Line& raw(const std::string& name, const std::string& json) {
        if (m_out.size() > 1) m_out += ",";
        m_out += "\"" + name + "\":" + json;
        return *this;
    }
    std::string str(void) const { return m_out + "}"; }
private:
    std::string m_out = "{";
};

using wire::kAck;
using wire::kControl;
using wire::kFrame;
using wire::kHello;
using wire::kLog;
using wire::kPing;
using wire::kPong;
using wire::kStats;

void fields(const wire::Hello& m, Line& line) {
    line.field("type", unsigned(kHello))
        .field("protocol_version", m.protocolVersion).field("width", m.width).field("height", m.height)
        .field("fps", m.fps).field("frames_per_chunk", m.framesPerChunk).field("codec", m.codec)
        .field("flags", m.flags).field("t_send", m.tSend).field("unix_ms", m.unixMs)
        .field("scene_len", static_cast<unsigned>(m.scene.size()))
        .field("prompt_len", static_cast<unsigned>(m.prompt.size()))
        .field("scene", m.scene).field("prompt", m.prompt);
    if (m.intrinsics.has_value()) {
        std::string k = "[";
        for (size_t i = 0; i < 4; ++i) {
            if (i) k += ",";
            k += jsonFloat((*m.intrinsics)[i]);
        }
        line.raw("intrinsics", k + "]");
    } else {
        line.raw("intrinsics", "null");
    }
}

void fields(const wire::Frame& m, Line& line) {
    line.field("type", unsigned(kFrame))
        .field("chunk", m.chunk).field("idx", m.idx).field("stride", m.stride).field("width", m.width)
        .field("height", m.height).field("codec", m.codec).field("flags", m.flags)
        .field("t_gen_start", m.tGenStart).field("t_ready", m.tReady).field("t_send", m.tSend)
        .field("payload_len", static_cast<unsigned>(m.data.size())).field("data_hex", hex(m.data));
}

void fields(const wire::Stats& m, Line& line) {
    line.field("type", unsigned(kStats))
        .field("chunk", m.chunk).field("t_gen_start", m.tGenStart).field("t_dit_end", m.tDitEnd)
        .field("t_decode_end", m.tDecodeEnd).field("t_send", m.tSend).field("s_per_chunk", m.sPerChunk)
        .field("frames", m.frames).field("dropped_chunks", m.droppedChunks)
        .field("queue_chunks", m.queueChunks).field("vram_used_mb", m.vramUsedMb)
        .field("vram_total_mb", m.vramTotalMb);
}

void fields(const wire::Ack& m, Line& line) {
    // Python 那边没有值是 None，比较时都当成 255（NONE_U8）
    const std::optional<uint8_t> values[4] = { m.onsetSlot, m.onsetSlotVis, m.onsetIdx, m.onsetIdxVis };
    line.field("type", unsigned(kAck))
        .field("chunk", m.chunk).field("onset_seq", m.onsetSeq).field("flags", m.flags);
    static const char* names[4] = { "onset_slot", "onset_slot_vis", "onset_idx", "onset_idx_vis" };
    for (int i = 0; i < 4; ++i) {
        line.field(names[i], static_cast<unsigned>(values[i].value_or(wire::kNoneU8)));
    }
    line.field("t_sample", m.tSample).field("slot_ms", m.slotMs);
    static const char* axes[6] = { "forward", "strafe", "vertical", "pitch", "yaw", "roll" };
    for (int i = 0; i < 6; ++i) {
        line.field(axes[i], m.axes[static_cast<size_t>(i)]);
    }
    line.field("time_scale", m.timeScale);
    // 回显：位姿像 CONTROL 一样印成平的；没有回显时 applied_t_client 是 null、poses 是空数组
    line.raw("applied_t_client", m.appliedTClient ? std::to_string(*m.appliedTClient) : "null");
    std::string poses = "[";
    for (size_t i = 0; i < m.poses.size(); ++i) {
        if (i) poses += ",";
        poses += jsonFloat(m.poses[i]);
    }
    line.field("n_poses", static_cast<unsigned long long>(m.poses.size() / 16)).raw("poses", poses + "]");
}

void fields(const wire::Control& m, Line& line) {
    std::string poses = "[";
    for (size_t i = 0; i < m.poses.size(); ++i) {
        if (i) poses += ",";
        poses += jsonFloat(m.poses[i]);
    }
    line.field("type", unsigned(kControl))
        .field("seq", m.seq).field("t_client", m.tClient).field("keys", m.keys)
        .field("buffer_depth", m.bufferDepth).field("dx", m.dx).field("dy", m.dy)
        .field("flags", m.flags).field("n_poses", static_cast<unsigned long long>(m.poses.size() / 16))
        .field("buffer_target", m.bufferTarget)
        .raw("poses", poses + "]");
}

void fields(const wire::Ping& m, Line& line) {
    line.field("type", unsigned(kPing)).field("t_send", m.tSend).field("id", m.id);
}

void fields(const wire::Pong& m, Line& line) {
    line.field("type", unsigned(kPong)).field("t_echo", m.tEcho).field("t_recv", m.tRecv).field("id", m.id);
}

void fields(const wire::Log& m, Line& line) {
    line.field("type", unsigned(kLog)).field("level", m.level).field("text", m.text);
}

void fields(const wire::Unknown& m, Line& line) {
    line.field("type", static_cast<unsigned>(m.type)).field("raw_hex", hex(m.raw));
}

std::string toJson(const wire::Message& message) {
    Line line;
    std::visit([&line](const auto& m) { fields(m, line); }, message);
    return line.str();
}

std::vector<uint8_t> readFile(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(std::string("打不开 ") + path);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int decode(const char* path, size_t chunk) {
    const std::vector<uint8_t> bytes = readFile(path);
    wire::Reader reader;
    for (size_t offset = 0; offset < bytes.size();) {
        const size_t n = chunk ? std::min(chunk, bytes.size() - offset) : bytes.size() - offset;
        reader.feed(bytes.data() + offset, n, [](const uint8_t* payload, size_t size) {
            printf("%s\n", toJson(wire::decode(payload, size)).c_str());
        });
        offset += n;
    }
    return 0;
}

int emit(const char* path) {
    std::vector<uint8_t> stream;
    const auto append = [&stream](const std::vector<uint8_t>& message) {
        stream.insert(stream.end(), message.begin(), message.end());
    };

    wire::Control control;
    control.seq = 5;
    control.tClient = 123456789;
    control.keys = wire::keys::kW | wire::keys::kD | wire::keys::kShift;
    control.bufferDepth = 8;
    control.bufferTarget = 12;
    control.dx = 1.5f;
    control.dy = -2.25f;
    control.flags = wire::ctrl::kReset;
    append(wire::encode(control));

    wire::Control withPoses = control;
    withPoses.seq = 6;
    withPoses.flags = 0;
    withPoses.poses.resize(32);
    for (size_t i = 0; i < withPoses.poses.size(); ++i) {
        withPoses.poses[i] = static_cast<float>(i) * 0.5f;
    }
    append(wire::encode(withPoses));

    append(wire::encode(wire::Ping{ .tSend = 99, .id = 7 }));

    wire::Log log;
    log.level = 3;
    log.text = "渲染器 启动 \"ok\"\n第二行";
    append(wire::encode(log));

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(stream.data()), static_cast<std::streamsize>(stream.size()));
    return out ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "emit") {
            return emit(argv[2]);
        }
        if ((argc == 3 || argc == 4) && std::string(argv[1]) == "decode") {
            const size_t chunk = argc == 4 ? std::stoul(argv[3]) : 0;
            return decode(argv[2], chunk);
        }
        fprintf(stderr, "用法见文件开头的注释\n");
        return 2;
    } catch (const wire::ProtocolError& e) {
        fprintf(stderr, "协议错误：%s\n", e.what());
        return 3;
    } catch (const std::exception& e) {
        fprintf(stderr, "wire_test：%s\n", e.what());
        return 1;
    }
}
