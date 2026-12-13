// beatdump_test：逐拍留图的写盘部分（render/BeatDump.h，G3 的第 6 步）。不开窗口，不用 GPU。
//
//   1. wants：起止两头都留，两头以外不留
//   2. 交来的每一张都写成完整的 PNG，尺寸对，内容逐字节等于拿同样的像素直接写出来的那一张（后台线程没有
//      串帧，也没有少写）；beats.csv 一行一张，字段对得上，位姿未知的那一格是空的
//   3. 攒的到了上限要等后台线程：上限很小、一下子交来很多张压起来慢的，一定会等上。几个线程一起写时
//      压得快得多
//   4. 像素的个数不对的那一张不写，记成失败，其余的照写
//   5. 目录里已经有留图就报错；finish 调两次没有事；没调 finish 时析构会写 beats.csv
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>     // mkdtemp（macOS 上在这里，Linux 上在 cstdlib 里）

#include <stb_image_write.h>

#include "render/BeatDump.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

namespace fs = std::filesystem;

// 一个空的临时目录，用完在析构里删掉
struct TempDir {
    fs::path path;

    explicit TempDir(const char* tag) {
        std::string pattern = (fs::temp_directory_path() / (std::string("penelopeia_beatdump_") + tag + "_XXXXXX")).string();
        path = mkdtemp(pattern.data());
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::vector<uint8_t> readBytes(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// 第 beat 张：渐变色，蓝通道里带着拍号，每张都不一样
std::vector<uint8_t> gradient(uint32_t width, uint32_t height, int64_t beat) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* px = &rgba[(static_cast<size_t>(y) * width + x) * 4];
            px[0] = static_cast<uint8_t>(x * 255 / (width - 1));
            px[1] = static_cast<uint8_t>(y * 255 / (height - 1));
            px[2] = static_cast<uint8_t>(beat * 37);
            px[3] = 255;
        }
    }
    return rgba;
}

// 压起来慢的：均匀的噪声（xorshift32，种了子的，每次一样）
std::vector<uint8_t> noise(uint32_t width, uint32_t height, uint32_t seed) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4);
    uint32_t state = seed;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        rgba[i] = static_cast<uint8_t>(state);
        rgba[i + 1] = static_cast<uint8_t>(state >> 8);
        rgba[i + 2] = static_cast<uint8_t>(state >> 16);
        rgba[i + 3] = 255;
    }
    return rgba;
}

// PNG 的签名、第一个块的长度和名字、宽、高、位深 8、颜色类型 6（RGBA）
void checkPngHeader(const std::vector<uint8_t>& bytes, uint32_t width, uint32_t height, int line) {
    static const uint8_t signature[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    const bool ok = bytes.size() > 33 && std::equal(signature, signature + 8, bytes.begin()) &&
                    bytes[8] == 0 && bytes[9] == 0 && bytes[10] == 0 && bytes[11] == 13 &&
                    bytes[12] == 'I' && bytes[13] == 'H' && bytes[14] == 'D' && bytes[15] == 'R' &&
                    (static_cast<uint32_t>(bytes[16]) << 24 | static_cast<uint32_t>(bytes[17]) << 16 |
                     static_cast<uint32_t>(bytes[18]) << 8 | bytes[19]) == width &&
                    (static_cast<uint32_t>(bytes[20]) << 24 | static_cast<uint32_t>(bytes[21]) << 16 |
                     static_cast<uint32_t>(bytes[22]) << 8 | bytes[23]) == height &&
                    bytes[24] == 8 && bytes[25] == 6;
    check(ok, "PNG 的头不对", line);
}

} // namespace

int main() {
    try {
        constexpr uint32_t kWidth = 320;
        constexpr uint32_t kHeight = 180;

        // 1. wants
        {
            TempDir tmp("wants");
            BeatDump dump(tmp.path.string(), 200, 420, kWidth, kHeight);
            CHECK(!dump.wants(199), "起的前一拍不留");
            CHECK(dump.wants(200), "起的这一拍留");
            CHECK(dump.wants(420), "止的这一拍留");
            CHECK(!dump.wants(421), "止的后一拍不留");
            dump.finish();
            CHECK(dump.written() == 0, "一张也没交来");
            CHECK(dump.pushed() == 0, "一张也没交来");
        }

        // 2. 写出来的 PNG 和 beats.csv
        {
            TempDir tmp("write");
            TempDir reference("reference");
            BeatDump dump(tmp.path.string(), 100, 139, kWidth, kHeight);
            std::vector<double> deltas = { 0.0, 12.5, std::numeric_limits<double>::quiet_NaN(), 3.25 };
            for (int64_t beat = 100; beat <= 139; ++beat) {
                BeatDump::Info info;
                info.beat = beat;
                info.submitNs = 1000000 + beat * 16666666;
                info.chunk = 5;
                info.idx = static_cast<uint32_t>(beat % 16);
                info.upload = beat % 4 == 0;
                info.poseDeltaDeg = deltas[static_cast<size_t>(beat) % deltas.size()];
                info.warpAppliedDeg = info.upload ? 0.0 : 3.5;
                std::vector<uint8_t> rgba = gradient(kWidth, kHeight, beat);
                // 参照：同样的像素直接写出来的 PNG
                const std::string expected = (reference.path / (std::to_string(beat) + ".png")).string();
                CHECK(stbi_write_png(expected.c_str(), static_cast<int>(kWidth), static_cast<int>(kHeight), 4,
                                     rgba.data(), static_cast<int>(kWidth) * 4) != 0, "参照的 PNG 写得出来");
                dump.push(info, std::move(rgba));
            }
            dump.finish();
            CHECK(dump.pushed() == 40, "交来 40 张");
            CHECK(dump.written() == 40, "写了 40 张");
            CHECK(dump.failed() == 0, "没有失败的");
            CHECK(dump.stalls() == 0, "默认的上限下没有等过");
            for (int64_t beat = 100; beat <= 139; beat += 7) {
                char name[64];
                std::snprintf(name, sizeof(name), "beat_%06lld.png", static_cast<long long>(beat));
                const std::vector<uint8_t> bytes = readBytes(tmp.path / name);
                checkPngHeader(bytes, kWidth, kHeight, __LINE__);
                CHECK(bytes == readBytes(reference.path / (std::to_string(beat) + ".png")), "和参照逐字节相同");
            }
            CHECK(!fs::exists(tmp.path / "beat_000099.png"), "起的前一拍没有文件");
            CHECK(!fs::exists(tmp.path / "beat_000140.png"), "止的后一拍没有文件");
            std::ifstream csv(tmp.path / "beats.csv");
            std::vector<std::string> lines;
            for (std::string line; std::getline(csv, line);) {
                lines.push_back(line);
            }
            CHECK(lines.size() == 41, "beats.csv 是表头加 40 行");
            CHECK(lines[0] == "beat,t_submit_ns,chunk,idx,upload,pose_delta_deg,warp_applied_deg,file", "表头");
            CHECK(lines[1] == "100,1667666600,5,4,1,0,0,beat_000100.png", "第 100 拍：换了神经帧、位姿差 0、没重投影");
            CHECK(lines[2] == "101,1684333266,5,5,0,12.5,3.5,beat_000101.png", "第 101 拍：没换帧、位姿差 12.5、转了 3.5");
            CHECK(lines[3] == "102,1700999932,5,6,0,,3.5,beat_000102.png", "第 102 拍：位姿未知，那一格是空的，重投影是 3.5");
            // finish 再调一次没有事，文件不变
            dump.finish();
            CHECK(lines.size() == 41 && readBytes(tmp.path / "beats.csv").size() > 0, "第二次 finish 没有动文件");
        }

        // 3. 攒的到了上限要等
        {
            TempDir tmp("stall");
            std::vector<std::vector<uint8_t>> frames;
            for (uint32_t i = 0; i < 8; ++i) {
                frames.push_back(noise(256, 256, i + 1));
            }
            BeatDump dump(tmp.path.string(), 0, 7, 256, 256, 2);
            for (int64_t beat = 0; beat < 8; ++beat) {
                BeatDump::Info info;
                info.beat = beat;
                dump.push(info, std::move(frames[static_cast<size_t>(beat)]));
            }
            dump.finish();
            CHECK(dump.stalls() >= 1, "上限 2 张、一下子交来 8 张压起来慢的，等过");
            CHECK(dump.written() == 8, "等归等，8 张都写了");
            for (int64_t beat = 0; beat < 8; ++beat) {
                char name[64];
                std::snprintf(name, sizeof(name), "beat_%06lld.png", static_cast<long long>(beat));
                checkPngHeader(readBytes(tmp.path / name), 256, 256, __LINE__);
            }
        }

        // 4. 像素的个数不对的那一张
        {
            TempDir tmp("bad");
            {
                BeatDump dump(tmp.path.string(), 0, 2, kWidth, kHeight);
                BeatDump::Info info;
                info.beat = 0;
                dump.push(info, gradient(kWidth, kHeight, 0));
                info.beat = 1;
                dump.push(info, std::vector<uint8_t>(100, 7));
                info.beat = 2;
                dump.push(info, gradient(kWidth, kHeight, 2));
                dump.finish();
                CHECK(dump.pushed() == 3, "交来 3 张");
                CHECK(dump.written() == 2, "写了 2 张");
                CHECK(dump.failed() == 1, "1 张失败");
            }
            CHECK(fs::exists(tmp.path / "beat_000000.png") && !fs::exists(tmp.path / "beat_000001.png") &&
                      fs::exists(tmp.path / "beat_000002.png"), "失败的没有文件，其余的有");
            std::ifstream csv(tmp.path / "beats.csv");
            std::string all((std::istreambuf_iterator<char>(csv)), std::istreambuf_iterator<char>());
            CHECK(all.find("beat_000001.png") == std::string::npos, "beats.csv 里没有失败的那一拍");
        }

        // 5. 目录里已经有留图；没调 finish 时析构会写
        {
            TempDir tmp("exists");
            {
                std::ofstream out(tmp.path / "beat_000000.png", std::ios::binary);
                out << "x";
            }
            bool threw = false;
            try {
                BeatDump dump(tmp.path.string(), 0, 1, kWidth, kHeight);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw, "目录里已经有留图就报错");
            TempDir fresh("fresh");
            {
                BeatDump dump(fresh.path.string(), 0, 1, kWidth, kHeight);
                BeatDump::Info info;
                dump.push(info, gradient(kWidth, kHeight, 0));
            }
            std::ifstream csv(fresh.path / "beats.csv");
            std::string all((std::istreambuf_iterator<char>(csv)), std::istreambuf_iterator<char>());
            CHECK(all.find("beat_000000.png") != std::string::npos, "析构写了 beats.csv");
            CHECK(fs::exists(fresh.path / "beat_000000.png"), "析构以前那张也写了");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] 抛了异常：%s\n", e.what());
        return 1;
    }

    std::printf("%s beatdump: %d checks, %d failures\n", g_failures == 0 ? "[PASS]" : "[FAIL]", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
