// png_bench.sh 用的：读一份 RGBA（832x464），拿 stb_image_write 在各个压缩级别上各压三遍，报字节数和毫秒。
// 在临时目录里跑，out.png 写在当前目录。

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
int main(int argc, char** argv) {
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<unsigned char> rgba((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const int w = 832, h = 464;
    for (int level : {1, 2, 3, 4, 6, 8}) {
        stbi_write_png_compression_level = level;
        double ms[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            stbi_write_png("out.png", w, h, 4, rgba.data(), w * 4);
            ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::printf("级别 %d：%zu 字节，%.1f / %.1f / %.1f 毫秒\n", level, (size_t)std::filesystem::file_size("out.png"), ms[0], ms[1], ms[2]);
    }
}
