// blend_verify — 颜色混合状态（ColorBlend）。离屏，不开窗口。它经 O5MInstance 建设备，
// 所以 MoltenVK 和 KosmicKrisp 上都能跑。
//
// 每种混合方式一张 RGBA8 的图：先清成已知的颜色，再用这种混合方式画一个片元输出固定颜色的
// 全屏三角形，读回后逐像素逐通道比对，容差 ±2。
//   Off            片元颜色原样写入
//   Alpha          颜色 = 源 × 源alpha + 目标 × (1 − 源alpha)；alpha = 源alpha + 目标alpha × (1 − 源alpha)
//   Premultiplied  颜色 = 源 + 目标 × (1 − 源alpha)；片元输出的是已经乘过 alpha 的颜色
//   Additive       颜色 = 源 × 源alpha + 目标；alpha = 源alpha + 目标alpha，超出 1 的截到 1
// 另外检查转换函数给出的因子，以及 colorBlends 和 colorFormats 的个数不一致时抛异常。
//
// 退出码：0 = 全部通过；非 0 = 失败（失败项打印到 stderr，带行号）。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "RHI/O5MInstance.h"
#include "RHI/O5MPipeline.h"
#include "RenderGraph/O5MRendergraph.h"
#include "Resources/O5MShaderResource.h"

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

constexpr uint32_t kSize = 16;
constexpr vk::Extent2D kExtent{ kSize, kSize };
constexpr vk::DeviceSize kBytes = kSize * kSize * 4;
constexpr int kTolerance = 2;

// what the target is cleared to, and what the fragment outputs
const float kDst[4] = { 0.0f, 0.25f, 0.75f, 1.0f };
const float kSrc[4] = { 1.0f, 0.5f, 0.25f, 0.5f };
const float kSrcPremultiplied[4] = { 0.5f, 0.25f, 0.125f, 0.5f };

// fullscreen triangle: 3 vertices (-1,-1) (3,-1) (-1,3), no vertex buffer
const char* kFullscreenVert = R"GLSL(
#version 450
layout(location = 0) out vec2 vUV;
void main() {
    vec2 pos = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    vUV = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

const char* kStraightFrag = R"GLSL(
#version 450
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vec4(1.0, 0.5, 0.25, 0.5);
}
)GLSL";

const char* kPremultipliedFrag = R"GLSL(
#version 450
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vec4(0.5, 0.25, 0.125, 0.5);
}
)GLSL";

struct Case {
    ColorBlend blend;
    const char* name;
    const char* fragment;
    int expected[4];    // 8 bit per channel
};

const Case kCases[] = {
    { ColorBlend::Off,           "off",           kStraightFrag,      { 255, 128,  64, 128 } },
    { ColorBlend::Alpha,         "alpha",         kStraightFrag,      { 128,  96, 128, 255 } },
    { ColorBlend::Premultiplied, "premultiplied", kPremultipliedFrag, { 128,  96, 128, 255 } },
    { ColorBlend::Additive,      "additive",      kStraightFrag,      { 128, 128, 223, 255 } },
};
constexpr size_t kCaseCount = std::size(kCases);

// one image the graph creates and clears+draws into, and one buffer we read it back through
struct Target {
    std::string name;
    ResourceInfo info;
    std::string readbackName;
    ResourceInfo readbackInfo;
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> readback;

    Target(std::string n, O5MDevice& device)
        : name(std::move(n)),
          info(name, kExtent, vk::Format::eR8G8B8A8Unorm),
          readbackName(name + "Readback"),
          readbackInfo(readbackName, kBytes, ResourceSource::Imported),
          readback(device.createBuffer(kBytes, vk::BufferUsageFlagBits::eTransferDst,
                                       vk::MemoryPropertyFlagBits::eHostVisible |
                                           vk::MemoryPropertyFlagBits::eHostCoherent)) {}
};

} // namespace

int main() {
    try {
        O5MInstance instance;
        O5MDevice device = instance.createDevice();
        std::cout << "[ok] device: " << device.getPhysicalDevice().getProperties().deviceName << "\n";

        // ---- 1. the converter, no GPU involved ----
        using Factor = vk::BlendFactor;
        const vk::ColorComponentFlags rgba = vk::ColorComponentFlagBits::eR |
                                             vk::ColorComponentFlagBits::eG |
                                             vk::ColorComponentFlagBits::eB |
                                             vk::ColorComponentFlagBits::eA;
        const vk::PipelineColorBlendAttachmentState off = fromBlendToAttachmentState(ColorBlend::Off);
        CHECK(off.blendEnable == vk::False && off.colorWriteMask == rgba,
              "Off: no blending, RGBA written");
        const vk::PipelineColorBlendAttachmentState alpha = fromBlendToAttachmentState(ColorBlend::Alpha);
        CHECK(alpha.blendEnable == vk::True &&
                  alpha.srcColorBlendFactor == Factor::eSrcAlpha &&
                  alpha.dstColorBlendFactor == Factor::eOneMinusSrcAlpha &&
                  alpha.colorBlendOp == vk::BlendOp::eAdd &&
                  alpha.srcAlphaBlendFactor == Factor::eOne &&
                  alpha.dstAlphaBlendFactor == Factor::eOneMinusSrcAlpha &&
                  alpha.alphaBlendOp == vk::BlendOp::eAdd &&
                  alpha.colorWriteMask == rgba,
              "Alpha: srcAlpha / oneMinusSrcAlpha, alpha one / oneMinusSrcAlpha");
        const vk::PipelineColorBlendAttachmentState pre = fromBlendToAttachmentState(ColorBlend::Premultiplied);
        CHECK(pre.blendEnable == vk::True &&
                  pre.srcColorBlendFactor == Factor::eOne &&
                  pre.dstColorBlendFactor == Factor::eOneMinusSrcAlpha &&
                  pre.dstAlphaBlendFactor == Factor::eOneMinusSrcAlpha,
              "Premultiplied: one / oneMinusSrcAlpha");
        const vk::PipelineColorBlendAttachmentState add = fromBlendToAttachmentState(ColorBlend::Additive);
        CHECK(add.blendEnable == vk::True &&
                  add.srcColorBlendFactor == Factor::eSrcAlpha &&
                  add.dstColorBlendFactor == Factor::eOne &&
                  add.srcAlphaBlendFactor == Factor::eOne &&
                  add.dstAlphaBlendFactor == Factor::eOne,
              "Additive: srcAlpha / one, alpha one / one");
        std::cout << "[ok] fromBlendToAttachmentState\n";

        // ---- 2. shaders and pipelines, one per case ----
        O5MShaderResource vs("fullscreen.vert", vk::ShaderStageFlagBits::eVertex, device);
        O5MShaderResource straightFs("straight.frag", vk::ShaderStageFlagBits::eFragment, device);
        O5MShaderResource premultipliedFs("premultiplied.frag", vk::ShaderStageFlagBits::eFragment, device);
        vs.setData(const_cast<char*>(kFullscreenVert), std::strlen(kFullscreenVert) + 1);
        straightFs.setData(const_cast<char*>(kStraightFrag), std::strlen(kStraightFrag) + 1);
        premultipliedFs.setData(const_cast<char*>(kPremultipliedFrag), std::strlen(kPremultipliedFrag) + 1);
        vs.load(); straightFs.load(); premultipliedFs.load();

        std::array<O5MPipelineSpec, kCaseCount> specs;
        for (size_t i = 0; i < kCaseCount; ++i) {
            specs[i].colorFormats = { vk::Format::eR8G8B8A8Unorm };
            specs[i].colorBlends = { kCases[i].blend };
        }
        std::array<O5MPipeline, kCaseCount> pipelines = {
            O5MPipeline(device, specs[0]),
            O5MPipeline(device, specs[1]),
            O5MPipeline(device, specs[2]),
            O5MPipeline(device, specs[3]),
        };
        for (size_t i = 0; i < kCaseCount; ++i) {
            const vk::ShaderModule fs = kCases[i].fragment == kPremultipliedFrag
                                            ? premultipliedFs.getShaderModule()
                                            : straightFs.getShaderModule();
            pipelines[i].createPipeline(vs.getShaderModule(), fs);
        }
        std::cout << "[ok] " << kCaseCount << " pipelines\n";

        // ---- 3. one entry per colour attachment, or none ----
        {
            bool threw = false;
            std::string what;
            try {
                O5MPipeline mismatched(device, O5MPipelineSpec{
                    .colorFormats = { vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8B8A8Unorm },
                    .colorBlends  = { ColorBlend::Alpha },
                });
                mismatched.createPipeline(vs.getShaderModule(), straightFs.getShaderModule());
            } catch (const std::exception& e) {
                threw = true;
                what = e.what();
            }
            CHECK(threw, "a colorBlends count other than the colorFormats count must throw");
            CHECK(what.find("colorBlends") != std::string::npos, "the error says what is wrong");
        }

        // ---- 4. targets, readback buffers, graph ----
        std::vector<Target> targets;
        targets.reserve(kCaseCount);
        for (const Case& c : kCases) {
            targets.emplace_back(c.name, device);
        }

        O5MRendergraph graph(device);
        for (Target& t : targets) {
            graph.importBuffer(t.readbackName, *t.readback.first, kBytes,
                               vk::BufferUsageFlagBits::eTransferDst);
            graph.markOutput(t.readbackInfo.handle);
        }
        for (size_t i = 0; i < kCaseCount; ++i) {
            // clear to kDst, then the triangle blends its fragment colour over that
            graph.addGraphicPass(std::string("draw_") + kCases[i].name,
                [i, &targets](O5MPassBuilder& b) {
                    b.write(targets[i].info, TexWrite::ColorStore);
                },
                [i, &targets, &pipelines](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                    O5MPipeline::begin(cmd, O5MBeginInfo{
                        .colorViews = { ctx.getImageView(targets[i].info.handle) },
                        .extent = kExtent,
                        .colorClear = vk::ClearColorValue(
                            std::array<float, 4>{ kDst[0], kDst[1], kDst[2], kDst[3] }),
                    });
                    pipelines[i].bindPipeline(cmd);
                    cmd.draw(3, 1, 0, 0);
                    O5MPipeline::end(cmd);
                });
            graph.addGraphicPass(std::string("readback_") + kCases[i].name,
                [i, &targets](O5MPassBuilder& b) {
                    b.read(targets[i].info, TexRead::TransferSrc);
                    b.write(targets[i].readbackInfo, BufWrite::TransferDst);
                },
                [i, &targets](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                    vk::BufferImageCopy region(0, 0, 0,
                        { vk::ImageAspectFlagBits::eColor, 0, 0, 1 },
                        { 0, 0, 0 }, { kSize, kSize, 1 });
                    cmd.copyImageToBuffer(ctx.getImage(targets[i].info.handle),
                                          vk::ImageLayout::eTransferSrcOptimal,
                                          ctx.getBuffer(targets[i].readbackInfo.handle), region);
                });
        }
        graph.compile();
        std::cout << "[ok] graph compiled\n";

        // ---- 5. one frame ----
        vk::raii::CommandPool commandPool(device.getDevice(),
            { vk::CommandPoolCreateFlagBits::eResetCommandBuffer, device.getQueueFamilyIndex() });
        vk::raii::CommandBuffers commandBuffers(
            device.getDevice(), { *commandPool, vk::CommandBufferLevel::ePrimary, 1 });
        vk::raii::Fence fence(device.getDevice(), vk::FenceCreateInfo());
        graph.execute(commandBuffers[0], *device.getQueue(), &fence, 0);
        if (device.getDevice().waitForFences(*fence, true, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("waitForFences failed");
        }

        // ---- 6. every pixel of every target ----
        for (size_t i = 0; i < kCaseCount; ++i) {
            vk::raii::DeviceMemory& memory = targets[i].readback.second;
            const uint8_t* pixels = static_cast<const uint8_t*>(memory.mapMemory(0, vk::WholeSize));
            int bad = 0;
            for (uint32_t p = 0; p < kSize * kSize; ++p) {
                for (int c = 0; c < 4; ++c) {
                    const int got = pixels[p * 4 + c];
                    if (std::abs(got - kCases[i].expected[c]) > kTolerance) {
                        if (bad < 4) {
                            std::cerr << "[FAIL] " << kCases[i].name << ": pixel #" << p << " ch" << c
                                      << " got " << got << " want " << kCases[i].expected[c] << "\n";
                        }
                        ++bad;
                    }
                }
            }
            const int first[4] = { pixels[0], pixels[1], pixels[2], pixels[3] };
            memory.unmapMemory();

            if (bad != 0) {
                std::cerr << "[FAIL] " << kCases[i].name << ": " << bad << " channel values off\n";
            }
            CHECK(bad == 0, "every channel of every pixel is within the tolerance");
            std::cout << "[ok] " << kCases[i].name << ": pixel 0 is ("
                      << first[0] << ", " << first[1] << ", " << first[2] << ", " << first[3]
                      << "), want (" << kCases[i].expected[0] << ", " << kCases[i].expected[1]
                      << ", " << kCases[i].expected[2] << ", " << kCases[i].expected[3] << ")\n";
        }

        if (g_failures == 0) {
            std::cout << "[PASS] blend_verify: " << g_checks << " checks\n";
            return 0;
        }
        std::cerr << "[FAIL] " << g_failures << "/" << g_checks << " checks failed\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] unexpected exception: " << e.what() << "\n";
        return 1;
    }
}
