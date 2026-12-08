#pragma once

// 把一帧的字节解成 RGBA8：JPEG 走 TurboJPEG，原始 RGB 展开成 RGBA。
// 输出的每行是 rowPitch() 字节，补齐到 256 的倍数，上传到 GPU 时不用管对齐。

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <turbojpeg.h>

enum class FrameCodec : uint8_t { Raw = 0, Jpeg = 1 };

class Decoder {
public:
    Decoder(uint32_t width, uint32_t height, FrameCodec codec);
    ~Decoder();

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    // 解到 dst，要有 imageBytes() 这么多字节。data 的长短或尺寸不对时抛 std::runtime_error。
    // 只在一个线程上用：TurboJPEG 的句柄不保证线程安全。
    void decode(const uint8_t* data, size_t size, uint8_t* dst) const;

    static uint32_t pitchedRowBytes(uint32_t width) { return (width * 4 + 255) & ~255u; }
    uint32_t rowPitch(void) const { return m_pitch; }
    size_t imageBytes(void) const { return static_cast<size_t>(m_pitch) * m_height; }
    uint32_t width(void) const { return m_width; }
    uint32_t height(void) const { return m_height; }
    FrameCodec codec(void) const { return m_codec; }

private:
    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_pitch;
    FrameCodec m_codec;
    tjhandle m_handle = nullptr;
};

// 一帧解坏了的时候抛的，信息里带原因
struct DecodeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
