// decoder_test：JPEG 和原始 RGB 两种解码，对照 mock/fixtures/decoder/ 里的参考图。
// 参考图由 mock/make_decoder_fixtures.py 用 Pillow 生成，在 git 里，所以这个测试不要 Python。
//
//   decoder_test <参考图目录> [录制目录]
//
//   1. 原始 RGB 展开成 RGBA，逐字节相同；行尾补齐的字节是 0
//   2. JPEG 解出来和 Pillow 解出来的比，每个通道最多差 1
//   3. 坏输入要报错：太短的原始帧、截断的 JPEG、尺寸和 HELLO 不符的 JPEG
// 给了录制目录就再解 32 帧真帧，印出耗时的中位数。那是给人看的数，不参与判定。
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "Clock.h"
#include "video/Decoder.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 36;

std::vector<uint8_t> readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("打不开 " + path.string());
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// 坏输入：decode 要抛 DecodeError
bool rejects(const Decoder& decoder, const std::vector<uint8_t>& data, std::string& message) {
    try {
        std::vector<uint8_t> scratch(decoder.imageBytes());
        decoder.decode(data.data(), data.size(), scratch.data());
    } catch (const DecodeError& e) {
        message = e.what();
        return true;
    } catch (const std::exception& e) {
        message = std::string("抛的不是 DecodeError：") + e.what();
    }
    return false;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "用法：decoder_test <参考图目录> [录制目录]\n");
        return 2;
    }
    const std::filesystem::path fixtures = argv[1];
    try {
        // ---- 1. 原始 RGB ----
        {
            const std::vector<uint8_t> rgb = readFile(fixtures / "shapes.rgb");
            const std::vector<uint8_t> want = readFile(fixtures / "shapes.rgba");
            CHECK(rgb.size() == kWidth * kHeight * 3, "参考图是 64x36 的 RGB");
            CHECK(want.size() == kWidth * kHeight * 4, "参考的 RGBA 比 RGB 多一个全是 255 的通道");

            const Decoder decoder(kWidth, kHeight, FrameCodec::Raw);
            CHECK(decoder.rowPitch() == 256, "64 像素的 RGBA 一行正好 256 字节，不用补齐");
            std::vector<uint8_t> got(decoder.imageBytes(), 0xEE);
            decoder.decode(rgb.data(), rgb.size(), got.data());
            CHECK(got == want, "解出来和参考逐字节相同");

            std::string message;
            CHECK(rejects(decoder, std::vector<uint8_t>(rgb.begin(), rgb.end() - 1), message),
                  "少一个字节的原始帧要报错");
            CHECK(message.find("原始帧只有") != std::string::npos, "报错说明原因");

            // 行尾要补齐的宽度：100 像素一行 400 字节，补到 512
            const Decoder padded(100, 36, FrameCodec::Raw);
            CHECK(padded.rowPitch() == 512, "100 像素的一行 400 字节，补齐到 512");
            std::vector<uint8_t> input(100 * 36 * 3);
            for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>(i);
            std::vector<uint8_t> out(padded.imageBytes(), 0xEE);
            padded.decode(input.data(), input.size(), out.data());
            bool pixels = true, padding = true;
            for (uint32_t y = 0; y < 36; ++y) {
                for (uint32_t x = 0; x < 100; ++x) {
                    const uint8_t* g = &out[y * 512 + x * 4];
                    const uint8_t* w = &input[(y * 100 + x) * 3];
                    pixels = pixels && g[0] == w[0] && g[1] == w[1] && g[2] == w[2] && g[3] == 255;
                }
                for (uint32_t b = 400; b < 512; ++b) padding = padding && out[y * 512 + b] == 0;
            }
            CHECK(pixels, "像素都对");
            CHECK(padding, "行尾补齐的字节是 0，不留上一帧的东西");
            std::printf("[ok] raw: %ux%u, pitch %u\n", padded.width(), padded.height(), padded.rowPitch());
        }

        // ---- 2. JPEG ----
        int maxDiff = 255;
        {
            const std::vector<uint8_t> jpg = readFile(fixtures / "shapes.jpg");
            const std::vector<uint8_t> want = readFile(fixtures / "shapes.pil.rgb");
            CHECK(want.size() == kWidth * kHeight * 3, "Pillow 的参考图是 64x36 的 RGB");

            const Decoder decoder(kWidth, kHeight, FrameCodec::Jpeg);
            CHECK(decoder.rowPitch() == 256, "JPEG 也解成补齐过的 RGBA");
            std::vector<uint8_t> got(decoder.imageBytes(), 0xEE);
            const int64_t t0 = nowNs();
            decoder.decode(jpg.data(), jpg.size(), got.data());
            const int64_t firstNs = nowNs() - t0;
            maxDiff = 0;
            bool alpha = true;
            for (uint32_t p = 0; p < kWidth * kHeight; ++p) {
                for (uint32_t c = 0; c < 3; ++c) {
                    maxDiff = std::max(maxDiff, std::abs(static_cast<int>(got[p * 4 + c]) - want[p * 3 + c]));
                }
                alpha = alpha && got[p * 4 + 3] == 255;
            }
            CHECK(alpha, "alpha 通道全是 255");
            CHECK(maxDiff <= 1, "和 Pillow 解出来的比，每个通道最多差 1");
            std::printf("[ok] jpeg: %u 字节 -> %ux%u RGBA，和 Pillow 最多差 %d，第一次解 %.2f 毫秒\n",
                        unsigned(jpg.size()), decoder.width(), decoder.height(), maxDiff,
                        static_cast<double>(firstNs) / kNsPerMs);

            std::string message;
            CHECK(rejects(decoder, std::vector<uint8_t>(jpg.begin(), jpg.begin() + jpg.size() / 2), message),
                  "截断的 JPEG 要报错");
            const Decoder wrong(65, 36, FrameCodec::Jpeg);
            CHECK(rejects(wrong, jpg, message), "尺寸和 HELLO 不符的 JPEG 要报错");
            CHECK(message.find("64x36") != std::string::npos && message.find("65x36") != std::string::npos,
                  "报错里说了两边的尺寸");
        }

        // ---- 3. 真帧的耗时，只是给人看的 ----
        if (argc > 2) {
            const std::filesystem::path frames = std::filesystem::path(argv[2]) / "frames";
            std::vector<std::string> files;
            for (const auto& entry : std::filesystem::directory_iterator(frames)) {
                if (entry.path().extension() == ".jpg") files.push_back(entry.path().string());
            }
            std::sort(files.begin(), files.end());
            if (files.size() < 32) {
                std::printf("[跳过] %s 里没有 32 帧 JPEG\n", frames.string().c_str());
            } else {
                const uint32_t width = 832, height = 464;
                const Decoder decoder(width, height, FrameCodec::Jpeg);
                std::vector<uint8_t> scratch(decoder.imageBytes());
                std::vector<double> ms;
                double bytes = 0;
                for (size_t i = 0; i < 32; ++i) {
                    const std::vector<uint8_t> data = readFile(files[i]);
                    const int64_t t0 = nowNs();
                    decoder.decode(data.data(), data.size(), scratch.data());
                    ms.push_back(static_cast<double>(nowNs() - t0) / kNsPerMs);
                    bytes += static_cast<double>(data.size());
                }
                std::printf("[信息] %s 的前 32 帧，%ux%u：平均 %.1f KB，解一帧的中位数 %.2f 毫秒，最大 %.2f 毫秒\n",
                            argv[2], width, height, bytes / 32 / 1024, median(ms), *std::max_element(ms.begin(), ms.end()));
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] unexpected exception: %s\n", e.what());
        return 1;
    }

    if (g_failures == 0) {
        std::printf("[PASS] decoder_test: %d checks\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
