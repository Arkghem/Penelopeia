// post_test：后处理通道（C2）的 GPU 逐像素测试。离屏，不开窗口，要显卡。
//
// 均匀中灰背景（sRGB 128）上分别跑五种状态，读回像素和 CPU 解析参考（post::evaluate + 线性混合）逐像素比：
//   1. 无效状态（params.active() 为假）：跳过绘制，背景逐字节不变
//   2. 定位扫描波（fixPulseAge = 0.25 s）：圆环处青绿高亮，全图与解析参考误差 <= 2 灰阶
//   3. 低时间呼吸暗角（lowTimeUrgency = 1.0）：中心不变、四角暗红，与解析参考误差 <= 2 灰阶
//   4. 望远镜目镜遮罩（telescopeBlend = 1.0）：中心清晰、镜圈外暗黑，与解析参考误差 <= 2 灰阶
//   5. 叠加态（低时间 + 定位波 + 入梦遮罩 + 交图光环）与带深度附件的 Composer 共存不报错
//
// PENELOPEIA_GPU_TEST_VALIDATE=1 开 Vulkan 验证层。退出码：0 = 全部通过；非 0 = 失败。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <glm/glm.hpp>

#include "RHI/O5MDevice.h"
#include "RHI/O5MInstance.h"
#include "render/Composer.h"
#include "render/DepthTarget.h"
#include "render/PostProcess.h"
#include "render/Screenshot.h"
#include "video/TextureRing.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cerr << "[FAIL] line " << line << ": " << what << "\n";
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

constexpr uint32_t kWidth = 832;
constexpr uint32_t kHeight = 464;
constexpr uint8_t kBg = 128;

double srgbToLinear(uint8_t v) {
    const double s = static_cast<double>(v) / 255.0;
    return s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
}

uint8_t linearToSrgb(double l) {
    const double c = std::clamp(l, 0.0, 1.0);
    const double s = c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0), 0L, 255L));
}

struct FrameSync {
    vk::raii::CommandBuffer command = nullptr;
    vk::raii::Fence fence = nullptr;
};

void waitFence(const vk::raii::Device& device, vk::Fence fence) {
    if (device.waitForFences(fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("等 fence 失败");
    }
}

} // namespace

int main() {
    try {
        const char* valEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = valEnv != nullptr && valEnv[0] != '\0' && valEnv[0] != '0';
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_post_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        std::cout << "设备：" << device.getPhysicalDevice().getProperties().deviceName.data() << "\n";

        constexpr vk::Format kFormat = vk::Format::eB8G8R8A8Srgb;
        constexpr vk::Extent2D kExtent{ kWidth, kHeight };
        TextureRing ring(device, kWidth, kHeight);
        OffscreenTarget target(device, kExtent, kFormat, 2);
        DepthTarget depth(device, kExtent, 2);
        Composer composer(device, kFormat, ring.setLayout(), true);
        PostProcess postProc(device, kFormat, true);

        vk::CommandPoolCreateInfo poolInfo;
        poolInfo.setFlags(vk::CommandPoolCreateFlagBits::eResetCommandBuffer)
            .setQueueFamilyIndex(device.getQueueFamilyIndex());
        vk::raii::CommandPool pool(device.getDevice(), poolInfo);
        vk::CommandBufferAllocateInfo allocInfo;
        allocInfo.setCommandPool(*pool).setLevel(vk::CommandBufferLevel::ePrimary).setCommandBufferCount(2);
        std::vector<vk::raii::CommandBuffer> cmds = device.getDevice().allocateCommandBuffers(allocInfo);
        std::array<FrameSync, 2> frames;
        for (size_t i = 0; i < 2; ++i) {
            frames[i].command = std::move(cmds[i]);
            vk::FenceCreateInfo fInfo;
            fInfo.setFlags(vk::FenceCreateFlagBits::eSignaled);
            frames[i].fence = vk::raii::Fence(device.getDevice(), fInfo);
        }

        VideoFrame bgFrame;
        bgFrame.rgba.assign(ring.stagingBytes(), 0);
        for (uint32_t y = 0; y < kHeight; ++y) {
            uint8_t* row = bgFrame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
            for (uint32_t x = 0; x < kWidth; ++x) {
                row[x * 4 + 0] = kBg;
                row[x * 4 + 1] = kBg;
                row[x * 4 + 2] = kBg;
                row[x * 4 + 3] = 255;
            }
        }
        const size_t texSlot = ring.stage(bgFrame);
        bool firstUpload = true;
        uint32_t counter = 0;

        const auto render = [&](const post::Params& params) {
            const uint32_t slot = counter++ % 2;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            const DepthTarget::Slot ds = depth.slot(slot);
            const Composer::Depth depthArg{ ds.image, ds.view, ds.extent };
            const Composer::Readback rb = target.readback();
            Composer::PostLayer postLayer = [&postProc, params](vk::raii::CommandBuffer& cmd) {
                postProc.record(cmd, params);
            };
            composer.draw(ring, texSlot, firstUpload, target.target(slot), Composer::Overlay{},
                          f.command, &f.fence, nullptr, nullptr, &rb, nullptr, nullptr, &depthArg,
                          Composer::ForegroundLayer{}, postLayer);
            firstUpload = false;
            waitFence(device.getDevice(), *f.fence);
            return target.readPixels();
        };

        const double bgLin = srgbToLinear(kBg);
        const auto compareAll = [&](const char* label, const std::vector<uint8_t>& pixels, const post::Params& p) {
            int maxDiff = 0;
            size_t over1 = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kHeight);
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kWidth);
                    const glm::vec4 ov = post::evaluate(p, glm::vec2(u, v));
                    const size_t i = (static_cast<size_t>(y) * kWidth + x) * 4;
                    for (int c = 0; c < 3; ++c) {
                        const double lin = bgLin * (1.0 - static_cast<double>(ov.a)) +
                                           static_cast<double>(ov[c]) * static_cast<double>(ov.a);
                        const int want = static_cast<int>(linearToSrgb(lin));
                        const int diff = std::abs(static_cast<int>(pixels[i + static_cast<size_t>(c)]) - want);
                        maxDiff = std::max(maxDiff, diff);
                        if (diff > 1) {
                            ++over1;
                        }
                    }
                }
            }
            std::cout << label << "：最大灰阶差 " << maxDiff << "，差 >1 的通道 " << over1 << "\n";
            CHECK(maxDiff <= 2 && over1 == 0, label);
        };

        const float aspect = static_cast<float>(kWidth) / static_cast<float>(kHeight);

        // 1. 静止无特效：逐字节不变
        {
            post::Params idle;
            idle.aspect = aspect;
            CHECK(!idle.active(), "默认参数不激活后处理");
            const std::vector<uint8_t> px = render(idle);
            size_t bad = 0;
            for (size_t i = 0; i < px.size(); i += 4) {
                bad += (px[i] != kBg || px[i + 1] != kBg || px[i + 2] != kBg) ? 1 : 0;
            }
            CHECK(bad == 0, "未激活时背景逐像素原样通过");
        }

        // 2. 定位扫描波
        {
            post::Params p;
            p.aspect = aspect;
            p.fixPulseAge = 0.25f;
            CHECK(p.active(), "定位扫描波激活");
            const std::vector<uint8_t> px = render(p);
            compareAll("定位扫描波对解析参考", px, p);
            // 扫描环半径处绿通道明显亮于背景
            const uint32_t ringX = static_cast<uint32_t>(std::lround((0.5 + (0.06 + 1.05 * (0.25 / 0.85)) / aspect) * kWidth));
            const size_t idx = (static_cast<size_t>(kHeight / 2) * kWidth + ringX) * 4;
            CHECK(px[idx + 1] > kBg + 40, "扫描环峰值处绿色显著提亮");
        }

        // 3. 低时间呼吸暗角
        {
            post::Params p;
            p.aspect = aspect;
            p.lowTimeUrgency = 1.0f;
            p.clockSeconds = 0.25f;
            const std::vector<uint8_t> px = render(p);
            compareAll("低时间呼吸暗角对解析参考", px, p);
            const size_t centre = (static_cast<size_t>(kHeight / 2) * kWidth + kWidth / 2) * 4;
            const size_t corner = 0;
            CHECK(px[centre] == kBg && px[centre + 1] == kBg && px[centre + 2] == kBg, "低时间暗角不遮挡中心视野");
            CHECK(px[corner] > px[corner + 1] + 20 && px[corner + 1] < kBg - 25, "低时间暗角四角偏暗红");
        }

        // 4. 望远镜圆形光学目镜遮罩
        {
            post::Params p;
            p.aspect = aspect;
            p.telescopeBlend = 1.0f;
            const std::vector<uint8_t> px = render(p);
            compareAll("望远镜目镜遮罩对解析参考", px, p);
            const size_t centre = (static_cast<size_t>(kHeight / 2) * kWidth + kWidth / 2) * 4;
            const size_t corner = 0;
            CHECK(px[centre] == kBg, "望远镜目镜中心清晰透亮");
            CHECK(px[corner] < 65 && px[corner + 1] < 65 && px[corner + 2] < 65, "望远镜目镜圆外显著暗化");
        }

        // 5. 四层同时叠加
        {
            post::Params p;
            p.aspect = aspect;
            p.fixPulseAge = 0.40f;
            p.winPulseAge = 0.50f;
            p.lowTimeUrgency = 0.8f;
            p.clockSeconds = 1.3f;
            p.telescopeBlend = 0.6f;
            p.dreamDim = 0.35f;
            const std::vector<uint8_t> px = render(p);
            compareAll("四层叠加对解析参考", px, p);
        }

        device.getDevice().waitIdle();
        if (g_failures == 0) {
            std::cout << "[PASS] post: " << g_checks << " checks\n";
        } else {
            std::cerr << "[FAIL] post: " << g_failures << " of " << g_checks << " checks failed\n";
        }
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] post: " << e.what() << "\n";
        return 1;
    }
}
