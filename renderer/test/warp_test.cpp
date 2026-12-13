// warp_test：重投影通道（B4）的逐像素测试。离屏，要显卡，走真的 Composer::draw 加读回。
//
// 输入的神经帧按方向编码颜色：R、G、B 各是 127.5·(1 + x)、127.5·(1 + y)、127.5·(1 + z)，(x, y, z) 是
// 针孔相机（lake 的内参）下这个像素射线的单位方向，四舍五入到 8 位。颜色是方向的函数，所以
// “把按相机 A 生成的画面重投影到相机 B”的结果可以解析地算出来：按 B 的射线把颜色直接算一遍，
// 不经过采样。重投影只是换一个方向去问同一个环境。
//
//   1. 不重投影和旋转为单位矩阵的重投影输出一样：重投影的通道在单位旋转下就是原来的合成
//   2. 向右转 5°、向下看 3°、两者合成：读回的目标图和解析期望逐像素比，误差在双线性插值和 8 位
//      量化以内，三个通道都没有系统性的偏差；转出神经帧的一侧夹到边缘。
//      画面中心那一个像素另外用手算的公式核一次（向右转 θ 时取自 cx + fx·tan θ）
//   3. 钳制：要转 40° 时只转默认的上限（10°），和 10° 的解析期望对得上
//   4. 宽高比不同（1200x928）：黑边是黑的，黑边里的画面照样对得上
//   5. 时间戳（运行时支持时）：重投影的拍多了 kWarpEnd，重投影和合成各有时间
//
// 中间图的 alpha（有效位）在这里看不到：合成通道画到目标图时把它固定写成 1。
// 开验证层：PENELOPEIA_GPU_TEST_VALIDATE=1。
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "RHI/O5MInstance.h"
#include "camera/Camera.h"
#include "camera/Reproject.h"
#include "render/Composer.h"
#include "render/GpuTimer.h"
#include "render/Screenshot.h"
#include "render/WarpTarget.h"
#include "video/Decoder.h"
#include "video/TextureRing.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr uint32_t kWidth = 832;
constexpr uint32_t kHeight = 464;

void waitFence(const vk::raii::Device& device, const vk::Fence& fence) {
    if (device.waitForFences(fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("等 fence 失败");
    }
}

struct FrameSync {
    vk::raii::CommandBuffer command;
    vk::raii::Fence fence;
};

FrameSync makeFrameSync(const vk::raii::Device& device, const vk::raii::CommandPool& pool) {
    vk::raii::CommandBuffers commands(device, { *pool, vk::CommandBufferLevel::ePrimary, 1 });
    return FrameSync{
        .command = std::move(commands.front()),
        .fence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled)),
    };
}

// 一个方向在测试图案里的颜色
std::array<uint8_t, 3> colourOf(const glm::dvec3& direction) {
    std::array<uint8_t, 3> out{};
    for (int c = 0; c < 3; ++c) {
        out[static_cast<size_t>(c)] = static_cast<uint8_t>(std::clamp(
            std::lround(127.5 * (1.0 + direction[c])), 0L, 255L));
    }
    return out;
}

// 神经帧里连续坐标 (u, v) 上射线的方向（像素中心在 +0.5），不归一化
glm::dvec3 rayAt(const cam::Intrinsics& k, double u, double v) {
    return glm::dvec3((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0);
}

// 按朝向为 rotation 的相机直接算目标像素 (X, Y) 该有的颜色：目标像素 → 帧坐标 → 相机里的射线 →
// 换到生成神经帧的那台相机 → 取自神经帧的位置，出了神经帧就夹到边缘的像素中心 → 那个方向的颜色。
// 这是测试自己的参考实现，不走采样，所以和着色器的双线性插值只差一个插值误差。
std::array<uint8_t, 3> expectedColour(const glm::dmat3& rotation, uint32_t x, uint32_t y,
                                       const vk::Rect2D& rect, const cam::Intrinsics& k) {
    const double u = (static_cast<double>(x) + 0.5 - static_cast<double>(rect.offset.x)) * kWidth /
                     static_cast<double>(rect.extent.width);
    const double v = (static_cast<double>(y) + 0.5 - static_cast<double>(rect.offset.y)) * kHeight /
                     static_cast<double>(rect.extent.height);
    const glm::dvec3 inFrame = rotation * rayAt(k, u, v);
    const bool front = inFrame.z > 0.0;
    double su = front ? k.fx * inFrame.x / inFrame.z + k.cx : -1.0;
    double sv = front ? k.fy * inFrame.y / inFrame.z + k.cy : -1.0;
    su = std::clamp(su, 0.5, static_cast<double>(kWidth) - 0.5);
    sv = std::clamp(sv, 0.5, static_cast<double>(kHeight) - 0.5);
    return colourOf(glm::normalize(rayAt(k, su, sv)));
}

struct Compare {
    int maxDiff = 0;            // 绘制矩形里三个通道差的最大值（8 位的码值）
    double meanAbs = 0.0;       // 差的绝对值的平均
    glm::dvec3 bias{ 0.0 };     // 每个通道带符号的平均：有没有系统性地偏亮或偏暗
    size_t pixels = 0;
    size_t overOne = 0;         // 有一个通道差超过 1 的像素数
    size_t alphaBad = 0;
    size_t outsideBad = 0;      // 绘制矩形之外不是黑的像素数
};

Compare compare(const std::vector<uint8_t>& got, const glm::dmat3& rotation, const vk::Extent2D& extent,
                const cam::Intrinsics& k) {
    Compare c;
    const vk::Rect2D rect = Composer::fitRect(vk::Extent2D{ kWidth, kHeight }, extent);
    for (uint32_t y = 0; y < extent.height; ++y) {
        for (uint32_t x = 0; x < extent.width; ++x) {
            const uint8_t* px = &got[(static_cast<size_t>(y) * extent.width + x) * 4];
            if (px[3] != 255) {
                ++c.alphaBad;
            }
            const bool inside = x >= static_cast<uint32_t>(rect.offset.x) &&
                                x < static_cast<uint32_t>(rect.offset.x) + rect.extent.width &&
                                y >= static_cast<uint32_t>(rect.offset.y) &&
                                y < static_cast<uint32_t>(rect.offset.y) + rect.extent.height;
            if (!inside) {
                if (px[0] != 0 || px[1] != 0 || px[2] != 0) {
                    ++c.outsideBad;
                }
                continue;
            }
            const std::array<uint8_t, 3> want = expectedColour(rotation, x, y, rect, k);
            bool over = false;
            for (int channel = 0; channel < 3; ++channel) {
                const int diff = static_cast<int>(px[channel]) - static_cast<int>(want[static_cast<size_t>(channel)]);
                c.maxDiff = std::max(c.maxDiff, std::abs(diff));
                c.meanAbs += std::abs(diff);
                c.bias[channel] += diff;
                over = over || std::abs(diff) > 1;
            }
            c.overOne += over ? 1 : 0;
            ++c.pixels;
        }
    }
    if (c.pixels > 0) {
        c.meanAbs /= 3.0 * static_cast<double>(c.pixels);
        c.bias /= static_cast<double>(c.pixels);
    }
    return c;
}

void report(const char* what, const Compare& c) {
    std::cout << what << "：最大差 " << c.maxDiff << "，平均绝对差 " << c.meanAbs
              << "，带符号的平均 (" << c.bias.x << ", " << c.bias.y << ", " << c.bias.z << ")，差超过 1 的像素 "
              << c.overOne << " / " << c.pixels << "\n";
}

void expectMatch(const char* what, const Compare& c) {
    report(what, c);
    CHECK(c.maxDiff <= 2, "每个像素每个通道的差不超过 2");
    CHECK(c.meanAbs < 0.5, "平均绝对差不到半个灰阶");
    CHECK(std::abs(c.bias.x) < 0.2 && std::abs(c.bias.y) < 0.2 && std::abs(c.bias.z) < 0.2,
          "三个通道都没有系统性的偏差");
    CHECK(c.alphaBad == 0, "alpha 都是 255");
    CHECK(c.outsideBad == 0, "绘制矩形之外是黑的");
}

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_warp_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        std::cout << "设备：" << device.getPhysicalDevice().getProperties().deviceName << '\n';

        vk::raii::CommandPool commandPool(device.getDevice(),
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                      device.getQueueFamilyIndex()));
        std::vector<FrameSync> frames;
        for (uint32_t i = 0; i < 2; ++i) {
            frames.push_back(makeFrameSync(device.getDevice(), commandPool));
        }

        TextureRing ring(device, kWidth, kHeight);
        Composer composer(device, vk::Format::eB8G8R8A8Srgb, ring.setLayout());
        const cam::Intrinsics k = cam::kLakeIntrinsics;
        std::cout << "内参：fx " << k.fx << "，fy " << k.fy << "，cx " << k.cx << "，cy " << k.cy << '\n';

        // 输入帧：按方向编码颜色。神经帧是按单位朝向的相机生成的
        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
        for (uint32_t y = 0; y < kHeight; ++y) {
            uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
            for (uint32_t x = 0; x < kWidth; ++x) {
                const std::array<uint8_t, 3> colour = colourOf(
                    glm::normalize(rayAt(k, static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5)));
                row[x * 4 + 0] = colour[0];
                row[x * 4 + 1] = colour[1];
                row[x * 4 + 2] = colour[2];
                row[x * 4 + 3] = 255;
            }
        }

        const GpuTimer::Support support = GpuTimer::probe(device.getPhysicalDevice(), device.getQueueFamilyIndex());
        std::unique_ptr<GpuTimer> timer;
        if (support.supported) {
            timer = std::make_unique<GpuTimer>(device.getDevice(), support, 2);
        }

        struct Drawn {
            std::vector<uint8_t> pixels;
            std::optional<GpuTimer::Times> times;
        };
        uint32_t drawCounter = 0;
        size_t texSlot = 0;
        // 画一拍并读回。warp 非空时带重投影，画进 warped 的中间图；upload 为真时先上传测试图案
        const auto draw = [&](OffscreenTarget& target, WarpTarget* warped, const cam::Warp* warp, bool upload,
                              float zoom = 1.0f, float edgeFadePx = 0.0f) {
            const uint32_t slot = drawCounter % 2;
            ++drawCounter;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            if (upload) {
                texSlot = ring.stage(frame);
            }
            Composer::Warp params;
            const Composer::Warp* warpArg = nullptr;
            if (warp != nullptr && warped != nullptr) {
                const WarpTarget::Slot s = warped->slot(slot);
                params.image = s.image;
                params.view = s.view;
                params.set = s.set;
                params.extent = warped->extent();
                params.rotation = glm::mat3(warp->rotation);
                params.fx = static_cast<float>(k.fx);
                params.fy = static_cast<float>(k.fy);
                params.cx = static_cast<float>(k.cx);
                params.cy = static_cast<float>(k.cy);
                params.zoom = zoom;
                params.edgeFadePx = edgeFadePx;
                warpArg = &params;
            }
            const Composer::Timing timing{ timer.get(), slot };
            const Composer::Readback readback = target.readback();
            composer.draw(ring, texSlot, upload, target.target(slot), Composer::Overlay{}, f.command, &f.fence,
                          nullptr, nullptr, &readback, timer ? &timing : nullptr, warpArg);
            waitFence(device.getDevice(), *f.fence);
            Drawn d;
            d.pixels = target.readPixels();
            if (timer) {
                d.times = timer->readBack(slot);
            }
            return d;
        };

        const vk::Extent2D kTarget{ 1664, 928 };          // 2 倍，离屏截图用的尺寸
        OffscreenTarget target(device, kTarget, vk::Format::eB8G8R8A8Srgb, 2);
        WarpTarget warpedTarget(device, kTarget, ring.sampler(), 2);

        // ---- 1. 单位旋转 ----
        {
            const std::vector<uint8_t> plain = draw(target, nullptr, nullptr, true).pixels;
            cam::Warp identity;
            const std::vector<uint8_t> once = draw(target, &warpedTarget, &identity, false).pixels;
            size_t differing = 0;
            int maxDiff = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                const int diff = std::abs(static_cast<int>(plain[i]) - static_cast<int>(once[i]));
                maxDiff = std::max(maxDiff, diff);
                differing += diff != 0 ? 1 : 0;
            }
            const size_t channels = plain.size();
            std::cout << "单位旋转对不重投影：不同的字节 " << differing << " / " << channels
                      << "（" << 100.0 * static_cast<double>(differing) / static_cast<double>(channels)
                      << "%），最大差 " << maxDiff << "\n";
            // 这台 Mac 上两个运行时都是逐字节相同的。断言放宽到“差 1 的字节不到 0.5%”：别的显卡上
            // sRGB 的解码和编码、浮点插值的末位未必和这里一样，那种差别看不出来，不该让测试失败
            CHECK(maxDiff <= 1, "单位旋转和原来的合成最多差 1 个灰阶");
            CHECK(static_cast<double>(differing) < 0.005 * static_cast<double>(channels),
                  "单位旋转和原来的合成的差只在浮点末位上：不同的字节不到 0.5%");
        }

        // ---- 2. 向右转、向下看、两者合成 ----
        {
            const cam::ReprojectConfig free{ .maxDeg = 180.0 };
            const glm::dmat4 eye(1.0);
            // deltaFromAxes 的 step 是每秒 45°：yaw 为正是右转，pitch 为正是向下看
            const glm::dmat4 yaw5 = cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 5.0 / 45.0);
            const glm::dmat4 pitch3 = cam::deltaFromAxes(cam::Axes{ .pitch = 1.0 }, 3.0 / 45.0);
            const cam::Warp wYaw = *cam::reproject(eye, yaw5, free);
            const cam::Warp wPitch = *cam::reproject(eye, pitch3, free);
            const cam::Warp wBoth = *cam::reproject(eye, yaw5 * pitch3, free);

            // 第一拍带着上传：核对 upload → warp → composite 这个顺序
            const Drawn yawDrawn = draw(target, &warpedTarget, &wYaw, true);
            expectMatch("向右转 5°", compare(yawDrawn.pixels, wYaw.rotation, kTarget, k));
            expectMatch("向下看 3°", compare(draw(target, &warpedTarget, &wPitch, false).pixels,
                                             wPitch.rotation, kTarget, k));
            expectMatch("向右转 5° 并向下看 3°", compare(draw(target, &warpedTarget, &wBoth, false).pixels,
                                                         wBoth.rotation, kTarget, k));

            // 画面中心那一个像素，用手算的公式再核一次，不经过上面的参考实现：
            // 向右转 θ 时它取自神经帧的 (cx + fx·tan θ, cy)，原画面向左移
            const size_t centre = (static_cast<size_t>(kTarget.height / 2) * kTarget.width + kTarget.width / 2) * 4;
            const glm::dvec3 centreDir = glm::normalize(rayAt(k, k.cx + k.fx * std::tan(glm::radians(5.0)), k.cy));
            const std::array<uint8_t, 3> centreWant = colourOf(centreDir);
            std::cout << "向右转 5° 后画面中心的颜色：得到 (" << static_cast<int>(yawDrawn.pixels[centre]) << ", "
                      << static_cast<int>(yawDrawn.pixels[centre + 1]) << ", "
                      << static_cast<int>(yawDrawn.pixels[centre + 2]) << ")，手算是 (" << static_cast<int>(centreWant[0])
                      << ", " << static_cast<int>(centreWant[1]) << ", " << static_cast<int>(centreWant[2]) << ")\n";
            for (int channel = 0; channel < 3; ++channel) {
                CHECK(std::abs(static_cast<int>(yawDrawn.pixels[centre + static_cast<size_t>(channel)]) -
                               static_cast<int>(centreWant[static_cast<size_t>(channel)])) <= 2,
                      "向右转 5°：画面中心取自 cx + fx·tan 5°");
            }
            // 要是方向反了（取自左边），中心会是另一个颜色
            const glm::dvec3 wrongWay = glm::normalize(rayAt(k, k.cx - k.fx * std::tan(glm::radians(5.0)), k.cy));
            const std::array<uint8_t, 3> wrongWant = colourOf(wrongWay);
            CHECK(std::abs(static_cast<int>(centreWant[0]) - static_cast<int>(wrongWant[0])) > 20,
                  "这个图案下方向反了会差 20 个灰阶以上，上面那条核对才有意义");

            // ---- 3. 钳制：默认最多 10°（C16；上限取自 ReprojectConfig 的默认值） ----
            const double cap = cam::ReprojectConfig{}.maxDeg;
            CHECK(std::abs(cap - 10.0) < 1e-9, "钳制的默认上限是 10°");
            const cam::Warp clamped = *cam::reproject(eye, cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 40.0 / 45.0));
            CHECK(clamped.clamped && std::abs(clamped.appliedDeg - cap) < 1e-9, "要转 40°：只转了默认的上限");
            expectMatch("要转 40°、钳到默认的上限", compare(draw(target, &warpedTarget, &clamped, false).pixels,
                                                               clamped.rotation, kTarget, k));

            // ---- 5. 时间戳 ----
            if (timer) {
                const Drawn d = draw(target, &warpedTarget, &wYaw, false);
                const GpuTimer::Times& t = *d.times;
                CHECK(t.ns[static_cast<size_t>(GpuTimer::Mark::kWarpEnd)].has_value(), "重投影的拍写了 kWarpEnd");
                const std::optional<double> warpMs = t.warpMs();
                const std::optional<double> compositeMs = t.compositeMs();
                CHECK(warpMs.has_value() && *warpMs > 0.0, "重投影的时间大于 0");
                CHECK(compositeMs.has_value() && *compositeMs > 0.0, "合成的时间大于 0，从 kWarpEnd 起算");
                CHECK(t.frameMs() + 1e-9 >= *warpMs + *compositeMs, "帧的时间不小于重投影加合成");
                const Drawn plain = draw(target, nullptr, nullptr, false);
                CHECK(!plain.times->ns[static_cast<size_t>(GpuTimer::Mark::kWarpEnd)].has_value(),
                      "不重投影的拍没有 kWarpEnd");
                std::cout << "时间戳：重投影 " << *warpMs << " 毫秒，合成 " << *compositeMs << " 毫秒\n";
            } else {
                std::cout << "[跳过] 这个运行时不支持时间戳查询，第 5 项不做\n";
            }
        }

        // ---- 4. 宽高比不同：黑边 ----
        {
            const vk::Extent2D tall{ 1200, 928 };
            OffscreenTarget tallTarget(device, tall, vk::Format::eB8G8R8A8Srgb, 2);
            WarpTarget tallWarped(device, tall, ring.sampler(), 2);
            const vk::Rect2D rect = Composer::fitRect(vk::Extent2D{ kWidth, kHeight }, tall);
            CHECK(rect.extent.width == tall.width && rect.extent.height < tall.height && rect.offset.y > 0,
                  "1200x928 比神经帧高：上下留黑边");
            const cam::Warp wYaw = *cam::reproject(glm::dmat4(1.0),
                cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 5.0 / 45.0), cam::ReprojectConfig{ .maxDeg = 180.0 });
            expectMatch("向右转 5°，1200x928", compare(draw(tallTarget, &tallWarped, &wYaw, false).pixels,
                                                       wYaw.rotation, tall, k));
        }

        // ---- 6. 画外边缘雾化淡出（--warp-edge fade） ----
        {
            const cam::Warp w10 = *cam::reproject(glm::dmat4(1.0),
                cam::deltaFromAxes(cam::Axes{ .yaw = 1.0 }, 10.0 / 45.0), cam::ReprojectConfig{ .maxDeg = 180.0 });
            const std::vector<uint8_t> clampedPx = draw(target, &warpedTarget, &w10, false, 1.0f, 0.0f).pixels;
            const std::vector<uint8_t> fadedPx = draw(target, &warpedTarget, &w10, false, 1.0f, 28.0f).pixels;
            // 按解析公式严格落在源图内部的像素必须逐像素相同（纯偏航时左上/左下角因 1/Z 也会出画，不能只按 x 切）
            int insideMaxDiff = 0;
            size_t insideChecked = 0;
            for (uint32_t y = 0; y < kTarget.height; ++y) {
                for (uint32_t x = 0; x < kTarget.width; ++x) {
                    const double u = (static_cast<double>(x) + 0.5) * static_cast<double>(kWidth) / static_cast<double>(kTarget.width);
                    const double v = (static_cast<double>(y) + 0.5) * static_cast<double>(kHeight) / static_cast<double>(kTarget.height);
                    const auto src = cam::sourcePixel(w10, k, glm::dvec2(u, v));
                    if (!src.has_value() || src->x < 1.0 || src->x > static_cast<double>(kWidth) - 1.0 ||
                        src->y < 1.0 || src->y > static_cast<double>(kHeight) - 1.0) {
                        continue;
                    }
                    ++insideChecked;
                    const size_t i = (static_cast<size_t>(y) * kTarget.width + x) * 4;
                    for (int c = 0; c < 3; ++c) {
                        insideMaxDiff = std::max(insideMaxDiff,
                            std::abs(static_cast<int>(clampedPx[i + static_cast<size_t>(c)]) -
                                     static_cast<int>(fadedPx[i + static_cast<size_t>(c)])));
                    }
                }
            }
            CHECK(insideChecked > 1000000, "严格落在源图内部的像素超过一百万个");
            // 最右端越界列：硬拉伸时颜色亮（测试图案右边缘 R≈255），雾化淡出后应显著沉入深色梦雾
            double clampedSum = 0.0, fadedSum = 0.0;
            const uint32_t edgeX = kTarget.width - 4;
            for (uint32_t y = 64; y < kTarget.height - 64; ++y) {
                const size_t i = (static_cast<size_t>(y) * kTarget.width + edgeX) * 4;
                clampedSum += clampedPx[i] + clampedPx[i + 1] + clampedPx[i + 2];
                fadedSum += fadedPx[i] + fadedPx[i + 1] + fadedPx[i + 2];
            }
            const double count = static_cast<double>(kTarget.height - 128) * 3.0;
            const double clampedMean = clampedSum / count;
            const double fadedMean = fadedSum / count;
            std::cout << "边缘淡出：内部最大差 " << insideMaxDiff << "，最右越界列均亮 硬拉伸="
                      << clampedMean << " 雾化=" << fadedMean << "\n";
            CHECK(insideMaxDiff == 0, "边缘雾化不改动源画面内部任何一个像素");
            CHECK(clampedMean > 100.0 && fadedMean < 60.0 && fadedMean < clampedMean * 0.5,
                  "边缘雾化把画外亮色拉伸显著暗淡进深色梦雾");
        }

        // ---- 7. 望远镜 2× 缩放（C14） ----
        {
            const cam::Warp identity;
            const std::vector<uint8_t> zoomed = draw(target, &warpedTarget, &identity, false, 2.0f, 0.0f).pixels;
            // 2× 缩放下，像素 (u, v) 的射线按 (fx*2, fy*2) 算，对应源图里离光心一半远的位置
            const auto checkZoomPoint = [&](uint32_t tx, uint32_t ty, const char* label) {
                const double u = (static_cast<double>(tx) + 0.5) * static_cast<double>(kWidth) / static_cast<double>(kTarget.width);
                const double v = (static_cast<double>(ty) + 0.5) * static_cast<double>(kHeight) / static_cast<double>(kTarget.height);
                const double su = (u - k.cx) / 2.0 + k.cx;
                const double sv = (v - k.cy) / 2.0 + k.cy;
                const std::array<uint8_t, 3> want = colourOf(glm::normalize(rayAt(k, su, sv)));
                const size_t i = (static_cast<size_t>(ty) * kTarget.width + tx) * 4;
                int diff = 0;
                for (int c = 0; c < 3; ++c) {
                    diff = std::max(diff, std::abs(static_cast<int>(zoomed[i + static_cast<size_t>(c)]) -
                                                   static_cast<int>(want[static_cast<size_t>(c)])));
                }
                CHECK(diff <= 2, label);
            };
            checkZoomPoint(kTarget.width / 2, kTarget.height / 2, "望远镜 2×：中心像素不动");
            checkZoomPoint(kTarget.width * 3 / 4, kTarget.height / 4, "望远镜 2×：右上点取自离光心一半远的位置");
            checkZoomPoint(kTarget.width / 4, kTarget.height * 3 / 4, "望远镜 2×：左下点取自离光心一半远的位置");
        }

        if (g_failures == 0) {
            std::cout << "[PASS] warp: " << g_checks << " checks\n";
        } else {
            std::cerr << "[FAIL] warp: " << g_failures << " of " << g_checks << " checks failed\n";
        }
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] warp: " << e.what() << "\n";
        return 1;
    }
}
