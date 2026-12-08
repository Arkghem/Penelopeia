#include "video/Decoder.h"

#include <cstring>

Decoder::Decoder(uint32_t width, uint32_t height, FrameCodec codec)
    : m_width(width), m_height(height), m_pitch(pitchedRowBytes(width)), m_codec(codec) {
    if (m_width == 0 || m_height == 0) {
        throw std::invalid_argument("Decoder：画面的宽高不能是 0");
    }
    if (m_codec == FrameCodec::Jpeg) {
        m_handle = tj3Init(TJINIT_DECOMPRESS);
        if (m_handle == nullptr) {
            throw std::runtime_error(std::string("TurboJPEG 初始化失败：") + tj3GetErrorStr(nullptr));
        }
    }
}

Decoder::~Decoder() {
    if (m_handle != nullptr) {
        tj3Destroy(m_handle);
    }
}

void Decoder::decode(const uint8_t* data, size_t size, uint8_t* dst) const {
    if (m_codec == FrameCodec::Jpeg) {
        // 尺寸从 JPEG 头里读，要和 HELLO 说的一致
        if (tj3DecompressHeader(m_handle, data, size) < 0) {
            throw DecodeError(std::string("JPEG 头读不出来：") + tj3GetErrorStr(m_handle));
        }
        const int width = tj3Get(m_handle, TJPARAM_JPEGWIDTH);
        const int height = tj3Get(m_handle, TJPARAM_JPEGHEIGHT);
        if (width != static_cast<int>(m_width) || height != static_cast<int>(m_height)) {
            throw DecodeError("JPEG 是 " + std::to_string(width) + "x" + std::to_string(height) + "，HELLO 说的是 " +
                              std::to_string(m_width) + "x" + std::to_string(m_height));
        }
        if (tj3Get(m_handle, TJPARAM_PRECISION) != 8) {
            throw DecodeError("JPEG 每个样本不是 8 位");
        }
        if (tj3Decompress8(m_handle, data, size, dst, static_cast<int>(m_pitch), TJPF_RGBA) < 0) {
            throw DecodeError(std::string("JPEG 解不开：") + tj3GetErrorStr(m_handle));
        }
        return;
    }

    // 原始 RGB：每像素 3 个字节，一行紧挨着一行
    const size_t needed = static_cast<size_t>(m_width) * m_height * 3;
    if (size < needed) {
        throw DecodeError("原始帧只有 " + std::to_string(size) + " 个字节，" + std::to_string(m_width) + "x" +
                          std::to_string(m_height) + " 的 RGB 要 " + std::to_string(needed) + " 个");
    }
    for (uint32_t y = 0; y < m_height; ++y) {
        const uint8_t* src = data + static_cast<size_t>(y) * m_width * 3;
        uint8_t* row = dst + static_cast<size_t>(y) * m_pitch;
        for (uint32_t x = 0; x < m_width; ++x) {
            row[0] = src[0];
            row[1] = src[1];
            row[2] = src[2];
            row[3] = 255;
            src += 3;
            row += 4;
        }
        // 行尾补齐的字节写 0，读回来比对时不留下上一帧的东西
        std::memset(row, 0, m_pitch - m_width * 4);
    }
}
