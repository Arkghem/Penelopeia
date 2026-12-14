// post_test：后处理链（C20）的逐像素测试。离屏，要显卡，走真的 Composer::draw（场景通道、泛光的 7 个通道、合成的
// 色调映射）加读回。没有无人机：场景通道只画背景，所以场景图就是神经帧解码到线性的值（RGBA16F）。目标图 832x464。
//   1. 色调映射的 CPU 版（照 Khronos 的 pbrNeutral.glsl 抄的）：手算的几个数、0.76 以下原样、不过 1、灰色轴上单调、
//      大的数不出 NaN；软阈值：阈值减膝以下是 0、阈值以上原样、中间是二次的；各级小图的尺寸
//   2. 色调映射在 GPU 上：泛光关掉（强度 0），一张 0 到 255 的灰阶加几条饱和的颜色：0.76 以下的值对输入逐码不变
//      （只许差 1，16 位浮点来回一趟），0.76 以上对 CPU 差不超过 1 个灰阶
//   3. 泛光的核：黑底上一块 8x8 的白（其余在阈值以下），默认的阈值和膝。7 张小图拷回来对 CPU 的同一套采样，每张的
//      最大差（对这张图的最大值）不到 3%；合成（强度 1）同样不到 3%
//   4. 能量守恒：整幅都是白（线性 1.0，过阈值）：4 张降采样的图都是软阈值以后的数（0.225），3 张升采样的图依次是
//      2、3、4 倍（每级加一次同尺寸的降采样图），相对差不到 1%；合成是 toneMap(1 + 强度 × 0.9)
//   5. 背景不变：一张亮度都在“阈值减膝”以下（软阈值以后正好是 0）的测试图，经场景通道和后处理以后对输入逐码不变
//      （只许差 1）
//   6. 泛光强度是 0 的后处理和不开后处理（C18 的路）逐字节相同
//   7. 时间戳（运行时支持时）：多了 kBloomEnd，场景、泛光、合成各有时间
//
// 开验证层：PENELOPEIA_GPU_TEST_VALIDATE=1。
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "RHI/O5MInstance.h"
#include "RenderGraph/O5MRendergraph.h"
#include "render/Composer.h"
#include "render/GpuTimer.h"
#include "render/PostChain.h"
#include "render/SceneTarget.h"
#include "render/Screenshot.h"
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
constexpr size_t kLevels = PostChain::kDownLevels + PostChain::kUpLevels;     // 7
constexpr size_t kDown = PostChain::kDownLevels;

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

// ---- 16 位浮点：各级小图是 RGBA16F，CPU 的参照要在同一处舍入 ----
uint16_t floatToHalf(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t biased = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (biased == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(biased) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0)) {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0)) {
        ++half;
    }
    return static_cast<uint16_t>(half);
}

float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

float roundHalf(float v) {
    return halfToFloat(floatToHalf(v));
}

double linearToSrgb(double c) {
    return c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

double srgbToLinear(int code) {
    const double c = code / 255.0;
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

// 线性的颜色写成 sRGB 的目标图以后的码值（固定功能编码，四舍五入）
int codeOf(double linear) {
    return static_cast<int>(std::lround(std::clamp(linearToSrgb(std::max(linear, 0.0)), 0.0, 1.0) * 255.0));
}

struct Rgb {
    int r = 0;
    int g = 0;
    int b = 0;
};

Rgb pixelAt(const std::vector<uint8_t>& pixels, uint32_t x, uint32_t y) {
    const uint8_t* px = &pixels[(static_cast<size_t>(y) * kWidth + x) * 4];
    return Rgb{ px[0], px[1], px[2] };
}

// CPU 版的整条链：从场景图（线性的浮点）到 7 张小图。前 kDown 张是降采样的，后面是升采样的
struct Chain {
    std::array<post::Image, kLevels> images;
    std::array<vk::Extent2D, kLevels> extents;
};

Chain cpuChain(const post::Image& scene, const post::Config& config) {
    Chain chain;
    const vk::Extent2D sceneExtent{ kWidth, kHeight };
    for (size_t i = 0; i < kDown; ++i) {
        chain.extents[i] = post::levelExtent(sceneExtent, i);
    }
    for (size_t i = 0; i < PostChain::kUpLevels; ++i) {
        chain.extents[kDown + i] = post::levelExtent(sceneExtent, i);
    }
    uint32_t w = kWidth, h = kHeight;
    for (size_t i = 0; i < kDown; ++i) {
        chain.images[i] = post::downsample(i == 0 ? scene : chain.images[i - 1], w, h,
                                           chain.extents[i].width, chain.extents[i].height, i == 0, config);
        w = chain.extents[i].width;
        h = chain.extents[i].height;
    }
    for (size_t i = PostChain::kUpLevels; i-- > 0;) {
        const size_t lower = i + 1 < PostChain::kUpLevels ? kDown + i + 1 : kDown - 1;
        chain.images[kDown + i] = post::upsample(chain.images[lower], chain.extents[lower].width, chain.extents[lower].height,
                                                 chain.images[i], chain.extents[i].width, chain.extents[i].height);
    }
    return chain;
}

// 一张小图对 CPU 的最大差（三个通道、全部像素），相对 CPU 这张图的最大值
double maxRelativeDiff(const post::Image& gpu, const post::Image& cpu) {
    double maxRef = 0.0;
    for (const glm::vec3& c : cpu) {
        maxRef = std::max({ maxRef, static_cast<double>(c.x), static_cast<double>(c.y), static_cast<double>(c.z) });
    }
    double absolute = 0.0;
    for (size_t p = 0; p < cpu.size(); ++p) {
        absolute = std::max({ absolute,
                              std::abs(static_cast<double>(gpu[p].x) - cpu[p].x),
                              std::abs(static_cast<double>(gpu[p].y) - cpu[p].y),
                              std::abs(static_cast<double>(gpu[p].z) - cpu[p].z) });
    }
    return maxRef > 0.0 ? absolute / maxRef : 0.0;
}

// 一张小图里离 expected 最远的像素，相对 expected
double worstDeviation(const post::Image& image, float expected) {
    double worst = 0.0;
    for (const glm::vec3& c : image) {
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::abs(static_cast<double>(c[ch]) - expected) / expected);
        }
    }
    return worst;
}

struct DrawResult {
    std::vector<uint8_t> pixels;
    std::optional<GpuTimer::Times> times;
    std::array<post::Image, kLevels> levels{};
    std::array<vk::Extent2D, kLevels> extents{};
    bool hasLevels = false;
};

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_post_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        std::cout << "设备：" << device.getPhysicalDevice().getProperties().deviceName << '\n';

        vk::raii::CommandPool commandPool(device.getDevice(),
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                      device.getQueueFamilyIndex()));
        std::vector<FrameSync> frames;
        for (uint32_t i = 0; i < 3; ++i) {         // 两个画，一个拷小图
            frames.push_back(makeFrameSync(device.getDevice(), commandPool));
        }

        const vk::Extent2D kTarget{ kWidth, kHeight };
        TextureRing ring(device, kWidth, kHeight);
        Composer composer(device, vk::Format::eB8G8R8A8Srgb, ring.setLayout());
        OffscreenTarget target(device, kTarget, vk::Format::eB8G8R8A8Srgb, 2);
        SceneTarget sceneTargets(device, kTarget, ring.sampler(), 2);
        std::vector<vk::ImageView> views;
        for (uint32_t i = 0; i < 2; ++i) {
            views.push_back(sceneTargets.slot(i).colorView);
        }
        PostChain postChain(device, kTarget, ring.sampler(), 2, views);

        const GpuTimer::Support support = GpuTimer::probe(device.getPhysicalDevice(), device.getQueueFamilyIndex());
        std::unique_ptr<GpuTimer> timer;
        if (support.supported) {
            timer = std::make_unique<GpuTimer>(device.getDevice(), support, 2);
        }
        std::cout << "GPU 时间戳：" << (timer ? "支持" : "这个运行时不支持，第 7 项跳过") << '\n';

        // 各级小图拷回来用的缓冲：一个槽的 7 张，每像素 4 个 16 位浮点
        vk::DeviceSize levelBytes = 0;
        for (size_t i = 0; i < kLevels; ++i) {
            const vk::Extent2D e = post::levelExtent(kTarget, i < kDown ? i : i - kDown);
            levelBytes += static_cast<vk::DeviceSize>(e.width) * e.height * 8;
        }
        const auto levelBuffer = device.createBuffer(levelBytes, vk::BufferUsageFlagBits::eTransferDst,
                                                     vk::MemoryPropertyFlagBits::eHostVisible |
                                                         vk::MemoryPropertyFlagBits::eHostCoherent);

        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
        // 测试图：灰阶（上半，0 到 maxCode）加几条饱和的颜色（下半，8 条，按 maxCode 缩）。maxCode 给 168 是第 5 项那张
        // （亮度都在阈值减膝以下）
        const auto fillGradient = [&frame, &ring](int maxCode) {
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    Rgb c{};
                    if (y < kHeight / 2) {
                        const int code = std::min(static_cast<int>(x * (maxCode + 1) / kWidth), maxCode);
                        c = Rgb{ code, code, code };
                    } else {
                        static const Rgb bands[] = {
                            Rgb{ 255, 0, 0 },   Rgb{ 0, 255, 0 },   Rgb{ 0, 0, 255 },   Rgb{ 255, 255, 0 },
                            Rgb{ 255, 0, 255 }, Rgb{ 0, 255, 255 }, Rgb{ 255, 128, 0 }, Rgb{ 240, 230, 220 },
                        };
                        const Rgb b = bands[((y - kHeight / 2) / 29) % 8];
                        c = Rgb{ b.r * maxCode / 255, b.g * maxCode / 255, b.b * maxCode / 255 };
                    }
                    row[x * 4 + 0] = static_cast<uint8_t>(c.r);
                    row[x * 4 + 1] = static_cast<uint8_t>(c.g);
                    row[x * 4 + 2] = static_cast<uint8_t>(c.b);
                    row[x * 4 + 3] = 255;
                }
            }
        };

        uint32_t drawCounter = 0;
        size_t texSlot = 0;
        // 画一拍并读回。config 是空：不开后处理（C18 的路）；不是空：开着，config 是泛光的参数。
        // withLevels：把 7 张小图也拷回来（只在开着后处理时有）
        const auto draw = [&](bool upload, const post::Config* config, bool withLevels) {
            const uint32_t slot = drawCounter % 2;
            ++drawCounter;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            if (upload) {
                texSlot = ring.stage(frame);
            }
            Composer::Scene scene;
            scene.targets = &sceneTargets;
            scene.frameSlot = slot;
            Composer::Post post;
            const Composer::Post* postArg = nullptr;
            if (config != nullptr) {
                post.chain = &postChain;
                post.frameSlot = slot;
                post.config = *config;
                postArg = &post;
            }
            const Composer::Timing timing{ timer.get(), slot };
            const Composer::Readback readback = target.readback();
            composer.draw(ring, texSlot, upload, target.target(slot), Composer::Overlay{}, f.command, &f.fence,
                          nullptr, nullptr, &readback, timer ? &timing : nullptr, nullptr, &scene, postArg);
            waitFence(device.getDevice(), *f.fence);
            DrawResult result;
            result.pixels = target.readPixels();
            if (timer) {
                result.times = timer->readBack(slot);
            }
            if (withLevels && config != nullptr) {
                const PostChain::Slot ps = postChain.slot(slot);
                std::array<std::pair<vk::Image, vk::ImageView>, kLevels> list{};
                for (size_t i = 0; i < kDown; ++i) {
                    list[i] = { ps.down[i].image, ps.down[i].view };
                    result.extents[i] = ps.down[i].extent;
                }
                for (size_t i = 0; i < PostChain::kUpLevels; ++i) {
                    list[kDown + i] = { ps.up[i].image, ps.up[i].view };
                    result.extents[kDown + i] = ps.up[i].extent;
                }
                FrameSync& r = frames[2];
                waitFence(device.getDevice(), *r.fence);
                device.getDevice().resetFences(*r.fence);
                r.command.reset();
                {
                    // 每张小图的最后一个用处是被采样，渲染图把它留在 eShaderReadOnlyOptimal
                    O5MRendergraph graph(device);
                    std::vector<std::string> names;
                    std::vector<ResourceInfo> infos;
                    names.reserve(kLevels);
                    infos.reserve(kLevels);
                    for (size_t i = 0; i < kLevels; ++i) {
                        names.push_back("level" + std::to_string(i));
                        infos.emplace_back(names.back(), result.extents[i], PostChain::kFormat, ResourceSource::Imported);
                        graph.importTexture(names.back(), list[i].first, list[i].second, PostChain::kFormat, result.extents[i],
                                            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc,
                                            vk::ImageLayout::eShaderReadOnlyOptimal);
                    }
                    std::string bufferName = "levels";
                    ResourceInfo bufferInfo(bufferName, levelBytes, ResourceSource::Imported);
                    graph.importBuffer(bufferName, *levelBuffer.first, levelBytes, vk::BufferUsageFlagBits::eTransferDst);
                    graph.addGraphicPass("copyLevels",
                        [&infos, &bufferInfo](O5MPassBuilder& b) {
                            for (ResourceInfo& info : infos) {
                                b.read(info, TexRead::TransferSrc);
                            }
                            b.write(bufferInfo, BufWrite::TransferDst);
                        },
                        [&infos, &bufferInfo, extents = result.extents](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                            vk::DeviceSize offset = 0;
                            for (size_t i = 0; i < kLevels; ++i) {
                                vk::BufferImageCopy region;
                                region.setBufferOffset(offset)
                                    .setBufferRowLength(0)
                                    .setBufferImageHeight(0)
                                    .setImageSubresource(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1))
                                    .setImageOffset({ 0, 0, 0 })
                                    .setImageExtent({ extents[i].width, extents[i].height, 1 });
                                cmd.copyImageToBuffer(ctx.getImage(infos[i].handle), vk::ImageLayout::eTransferSrcOptimal,
                                                      ctx.getBuffer(bufferInfo.handle), region);
                                offset += static_cast<vk::DeviceSize>(extents[i].width) * extents[i].height * 8;
                            }
                        });
                    graph.markOutput(bufferInfo.handle);
                    graph.compile();
                    graph.execute(r.command, *device.getQueue(), &r.fence, 0, nullptr, nullptr);
                }
                waitFence(device.getDevice(), *r.fence);
                const uint8_t* raw = static_cast<const uint8_t*>(levelBuffer.second.mapMemory(0, levelBytes));
                size_t offset = 0;
                for (size_t i = 0; i < kLevels; ++i) {
                    const size_t count = static_cast<size_t>(result.extents[i].width) * result.extents[i].height;
                    result.levels[i].resize(count);
                    for (size_t p = 0; p < count; ++p) {
                        uint16_t h[4] = {};
                        std::memcpy(h, raw + offset + p * 8, 8);
                        result.levels[i][p] = glm::vec3(halfToFloat(h[0]), halfToFloat(h[1]), halfToFloat(h[2]));
                    }
                    offset += count * 8;
                }
                levelBuffer.second.unmapMemory();
                result.hasLevels = true;
            }
            return result;
        };

        // 场景图的 CPU 版：每个码值解码到线性、舍入到 16 位浮点
        const auto sceneImage = [&]() {
            post::Image scene(static_cast<size_t>(kWidth) * kHeight);
            for (uint32_t y = 0; y < kHeight; ++y) {
                const uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    scene[static_cast<size_t>(y) * kWidth + x] = glm::vec3(
                        roundHalf(static_cast<float>(srgbToLinear(row[x * 4 + 0]))),
                        roundHalf(static_cast<float>(srgbToLinear(row[x * 4 + 1]))),
                        roundHalf(static_cast<float>(srgbToLinear(row[x * 4 + 2]))));
                }
            }
            return scene;
        };

        const post::Config kDefault{};

        // ---- 1. 色调映射和软阈值的 CPU 版 ----
        {
            const glm::vec3 one = post::toneMap(glm::vec3(1.0f));
            CHECK(std::abs(one.x - 0.88f) < 1e-6f && one.y == one.x && one.z == one.x, "色调映射：灰 1.0 是 0.88");
            const glm::vec3 two = post::toneMap(glm::vec3(2.0f));
            CHECK(std::abs(two.x - 0.961081f) < 1e-5f, "色调映射：灰 2.0 是 0.961081");
            const glm::vec3 big = post::toneMap(glm::vec3(64.0f));
            CHECK(std::abs(big.x - 0.999093f) < 1e-5f, "色调映射：灰 64 是 0.999093");
            const glm::vec3 orange = post::toneMap(glm::vec3(1.0f, 0.5f, 0.0f));
            CHECK(std::abs(orange.x - 0.88f) < 1e-6f && std::abs(orange.y - 0.447780f) < 1e-5f &&
                  std::abs(orange.z - 0.015560f) < 1e-5f, "色调映射：橙 (1, 0.5, 0) 是 (0.88, 0.447780, 0.015560)");
            const glm::vec3 below = post::toneMap(glm::vec3(0.759f, 0.3f, 0.1f));
            CHECK(below == glm::vec3(0.759f, 0.3f, 0.1f), "色调映射：0.76 以下原样");
            bool monotone = true;
            bool underOne = true;
            bool finite = true;
            float previous = 0.0f;
            for (int i = 0; i <= 2000; ++i) {
                const float v = 0.76f + 100.0f * static_cast<float>(i) / 2000.0f;
                const glm::vec3 out = post::toneMap(glm::vec3(v));
                monotone = monotone && out.x >= previous - 1e-7f;
                previous = out.x;
                underOne = underOne && out.x <= 1.0f;
                finite = finite && std::isfinite(out.x);
            }
            CHECK(monotone, "色调映射：灰色轴上单调");
            CHECK(underOne, "色调映射：不过 1");
            CHECK(finite, "色调映射：到 100 都不出 NaN");
            // 颜色的次序保持：红最多的进来，红还是最多
            const glm::vec3 warm = post::toneMap(glm::vec3(3.0f, 1.5f, 0.2f));
            CHECK(warm.x > warm.y && warm.y > warm.z, "色调映射：颜色的次序保持");
            // 软阈值
            const post::Config c{};
            CHECK(std::abs(post::prefilter(glm::vec3(1.0f), c).x - 0.225f) < 1e-6f, "软阈值：1.0 过去是 0.225");
            CHECK(std::abs(post::prefilter(glm::vec3(0.8f), c).x - 0.1f) < 1e-6f, "软阈值：阈值上 0.8 过去是 0.1");
            CHECK(post::prefilter(glm::vec3(0.4f), c) == glm::vec3(0.0f), "软阈值：阈值减膝（0.4）以下是 0");
            CHECK(std::abs(post::prefilter(glm::vec3(0.6f), c).x - 0.025f) < 1e-6f, "软阈值：0.6 过去是 0.025");
            const glm::vec3 p = post::prefilter(glm::vec3(1.0f, 0.5f, 0.0f), c);
            CHECK(std::abs(p.x - 0.225f) < 1e-6f && std::abs(p.y - 0.1125f) < 1e-6f && p.z == 0.0f, "软阈值：三种颜色按同一个比例");
            const vk::Extent2D e0 = post::levelExtent(vk::Extent2D{ 1664, 928 }, 0);
            const vk::Extent2D e3 = post::levelExtent(vk::Extent2D{ 1664, 928 }, 3);
            const vk::Extent2D eSmall = post::levelExtent(vk::Extent2D{ 3, 2 }, 3);
            CHECK(e0.width == 416 && e0.height == 232 && e3.width == 52 && e3.height == 29, "各级的尺寸：1664x928 是 416x232 到 52x29");
            CHECK(eSmall.width == 1 && eSmall.height == 1, "各级的尺寸：至少 1");
        }

        // ---- 2. 色调映射在 GPU 上（泛光关掉） ----
        {
            fillGradient(255);
            const post::Config config{ .threshold = 64.0f, .knee = 0.4f, .strength = 0.0f };
            const auto result = draw(true, &config, false);
            const post::Image scene = sceneImage();
            size_t below = 0, belowChanged = 0, above = 0;
            int maxBelow = 0, maxBelowCpu = 0, maxAbove = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const glm::vec3& s = scene[static_cast<size_t>(y) * kWidth + x];
                    const float peak = std::max({ s.x, s.y, s.z });
                    const glm::vec3 mapped = post::toneMap(s);
                    const Rgb got = pixelAt(result.pixels, x, y);
                    const int expected[3] = { codeOf(mapped.x), codeOf(mapped.y), codeOf(mapped.z) };
                    const int actual[3] = { got.r, got.g, got.b };
                    const uint8_t* in = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch() + x * 4;
                    int dIn = 0, dCpu = 0;
                    for (int ch = 0; ch < 3; ++ch) {
                        dCpu = std::max(dCpu, std::abs(actual[ch] - expected[ch]));
                        dIn = std::max(dIn, std::abs(actual[ch] - in[ch]));
                    }
                    if (peak < 0.76f) {
                        ++below;
                        belowChanged += dIn > 0 ? 1 : 0;
                        maxBelow = std::max(maxBelow, dIn);
                        maxBelowCpu = std::max(maxBelowCpu, dCpu);
                    } else {
                        ++above;
                        maxAbove = std::max(maxAbove, dCpu);
                    }
                }
            }
            CHECK(maxBelow <= 1, "色调映射（GPU）：0.76 以下的值对输入最多差 1 个灰阶");
            CHECK(maxBelowCpu <= 1, "色调映射（GPU）：0.76 以下的值对 CPU 最多差 1 个灰阶");
            CHECK(maxAbove <= 1, "色调映射（GPU）：0.76 以上对 CPU 最多差 1 个灰阶");
            std::cout << "[量] 色调映射（GPU，泛光关掉）：0.76 以下的像素 " << below << " 个，对输入逐码相同 " << (below - belowChanged)
                      << " 个，差 1 的 " << belowChanged << " 个（" << std::fixed << std::setprecision(2)
                      << 100.0 * static_cast<double>(belowChanged) / static_cast<double>(below) << "%），最大差 " << maxBelow
                      << "，对 CPU 的最大差 " << maxBelowCpu << "；0.76 以上的像素 " << above << " 个，对 CPU 的最大差 " << maxAbove
                      << " 个灰阶\n" << std::setprecision(6);
        }

        // ---- 3. 泛光的核：黑底上一块 8x8 的白 ----
        {
            std::fill(frame.rgba.begin(), frame.rgba.end(), 0);
            for (uint32_t y = 228; y < 236; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 412; x < 420; ++x) {
                    row[x * 4 + 0] = 255;
                    row[x * 4 + 1] = 255;
                    row[x * 4 + 2] = 255;
                    row[x * 4 + 3] = 255;
                }
            }
            const post::Config config{ .threshold = kDefault.threshold, .knee = kDefault.knee, .strength = 1.0f };
            const auto result = draw(true, &config, true);
            CHECK(result.hasLevels, "泛光的核：7 张小图读回来了");
            const post::Image scene = sceneImage();
            const Chain chain = cpuChain(scene, config);
            std::array<double, kLevels> relative{};
            for (size_t i = 0; i < kLevels; ++i) {
                CHECK(result.extents[i].width == chain.extents[i].width && result.extents[i].height == chain.extents[i].height,
                      "泛光的核：各级的尺寸对得上");
                relative[i] = maxRelativeDiff(result.levels[i], chain.images[i]);
                CHECK(relative[i] < 0.03, "泛光的核：这一张小图对 CPU 的最大相对差不到 3%");
            }
            std::cout << "[量] 泛光的核（黑底上一块 8x8 的白，阈值 0.8、膝 0.4）：" << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < kLevels; ++i) {
                std::cout << (i < kDown ? " down" : " up") << (i < kDown ? i : i - kDown) << ' ' << 100.0 * relative[i] << '%';
            }
            std::cout << '\n' << std::setprecision(6);
            // 合成：场景 + 1.0 × 帐篷(up0)，色调映射。按线性的亮度比（对整幅的最大值）
            double maxRef = 0.0, maxAbs = 0.0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const glm::vec2 uv((static_cast<float>(x) + 0.5f) / kWidth, (static_cast<float>(y) + 0.5f) / kHeight);
                    const glm::vec3 composed = post::compose(scene[static_cast<size_t>(y) * kWidth + x], chain.images[kDown],
                                                             chain.extents[kDown].width, chain.extents[kDown].height, uv, config);
                    const glm::vec3 expected = post::toneMap(composed);
                    const Rgb got = pixelAt(result.pixels, x, y);
                    const int actual[3] = { got.r, got.g, got.b };
                    for (int ch = 0; ch < 3; ++ch) {
                        maxRef = std::max(maxRef, static_cast<double>(expected[ch]));
                        maxAbs = std::max(maxAbs, std::abs(srgbToLinear(actual[ch]) - expected[ch]));
                    }
                }
            }
            const double compositeRelative = maxAbs / maxRef;
            CHECK(compositeRelative < 0.03, "泛光的核：合成对 CPU 的最大相对差不到 3%");
            std::cout << "[量] 合成（强度 1）对 CPU 的最大相对差 " << std::fixed << std::setprecision(3) << 100.0 * compositeRelative
                      << "%（整幅最大的线性亮度 " << maxRef << "）\n" << std::setprecision(6);
        }

        // ---- 4. 能量守恒：整幅都是白 ----
        {
            std::fill(frame.rgba.begin(), frame.rgba.end(), 255);
            const post::Config config{ .threshold = kDefault.threshold, .knee = kDefault.knee, .strength = 1.0f };
            const auto result = draw(true, &config, true);
            CHECK(result.hasLevels, "能量守恒：7 张小图读回来了");
            // 小图的次序：4 张降采样的，然后 up0、up1、up2（up0 最大，是四级的和）
            const std::array<float, kLevels> expected = { 0.225f, 0.225f, 0.225f, 0.225f, 0.9f, 0.675f, 0.45f };
            std::cout << "[量] 能量守恒（整幅都是白）：各级离期望最远的像素，相对差" << std::fixed << std::setprecision(4);
            for (size_t i = 0; i < kLevels; ++i) {
                const double worst = worstDeviation(result.levels[i], expected[i]);
                std::cout << (i < kDown ? " down" : " up") << (i < kDown ? i : i - kDown) << ' ' << 100.0 * worst << '%';
                CHECK(worst < 0.01, "能量守恒：这一张小图的每个像素离期望不到 1%");
            }
            std::cout << '\n' << std::setprecision(6);
            const int code = codeOf(post::toneMap(glm::vec3(1.0f + 0.9f)).x);
            int minCode = 255, maxCode = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb got = pixelAt(result.pixels, x, y);
                    for (const int v : { got.r, got.g, got.b }) {
                        minCode = std::min(minCode, v);
                        maxCode = std::max(maxCode, v);
                    }
                }
            }
            CHECK(std::abs(minCode - code) <= 1 && std::abs(maxCode - code) <= 1, "能量守恒：合成是 toneMap(1 + 0.9)");
            std::cout << "[量] 能量守恒：合成的码值 " << minCode << " 到 " << maxCode << "，期望 " << code << '\n';
            // --no-tonemap：只留泛光，1 + 0.9 夹到 255
            const post::Config noToneMap{ .threshold = kDefault.threshold, .knee = kDefault.knee, .strength = 1.0f, .toneMap = false };
            const auto raw = draw(false, &noToneMap, false);
            int rawMin = 255, rawMax = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb got = pixelAt(raw.pixels, x, y);
                    for (const int v : { got.r, got.g, got.b }) {
                        rawMin = std::min(rawMin, v);
                        rawMax = std::max(rawMax, v);
                    }
                }
            }
            CHECK(rawMin == 255 && rawMax == 255, "不做色调映射（--no-tonemap）：1 + 0.9 夹到 255");
            std::cout << "[量] 不做色调映射时合成的码值 " << rawMin << " 到 " << rawMax << '\n';
        }

        // ---- 5. 背景不变；6. 泛光强度是 0 的后处理和不开后处理逐字节相同 ----
        {
            fillGradient(168);
            const auto plain = draw(true, nullptr, false);          // C18 的路：场景通道，不开后处理
            const auto posted = draw(false, &kDefault, false);      // 默认的后处理（泛光是 0：亮度都在阈值减膝以下）
            const post::Config zero{ .threshold = 64.0f, .knee = 0.4f, .strength = 0.0f };
            const auto zeroed = draw(false, &zero, false);
            CHECK(plain.pixels == zeroed.pixels, "泛光强度是 0 的后处理和不开后处理逐字节相同");
            size_t changed = 0;
            int maxDiff = 0;
            size_t total = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                const uint8_t* in = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb got = pixelAt(posted.pixels, x, y);
                    const int actual[3] = { got.r, got.g, got.b };
                    int d = 0;
                    for (int ch = 0; ch < 3; ++ch) {
                        d = std::max(d, std::abs(actual[ch] - in[x * 4 + ch]));
                    }
                    ++total;
                    changed += d > 0 ? 1 : 0;
                    maxDiff = std::max(maxDiff, d);
                }
            }
            CHECK(maxDiff <= 1, "背景不变：经场景通道和后处理以后对输入最多差 1 个灰阶");
            CHECK(posted.pixels == plain.pixels, "背景不变：带不带后处理（泛光是 0 时）逐字节相同");
            std::cout << "[量] 背景不变（亮度都在 0.4 以下的测试图）：" << total << " 个像素里和输入差 1 的 " << changed << " 个（"
                      << std::fixed << std::setprecision(2) << 100.0 * static_cast<double>(changed) / static_cast<double>(total)
                      << "%），最大差 " << maxDiff << '\n' << std::setprecision(6);
        }

        // ---- 7. 时间戳 ----
        {
            const post::Config config{ .threshold = kDefault.threshold, .knee = kDefault.knee, .strength = kDefault.strength };
            const auto result = draw(false, &config, false);
            if (!timer) {
                std::cout << "第 7 项跳过\n";
            } else {
                CHECK(result.times.has_value(), "时间戳：取到了");
                if (result.times) {
                    const std::optional<double> bloom = result.times->bloomMs();
                    const std::optional<double> scene = result.times->sceneMs();
                    const std::optional<double> composite = result.times->compositeMs();
                    CHECK(bloom.has_value(), "时间戳：有 kBloomEnd（泛光的时间）");
                    CHECK(scene.has_value(), "时间戳：有场景的时间");
                    CHECK(composite.has_value(), "时间戳：有合成的时间");
                    if (bloom && scene && composite) {
                        const double sum = *scene + *bloom + *composite;
                        CHECK(sum <= result.times->frameMs() + 0.01, "时间戳：三段加起来不超过整拍");
                        std::cout << "[量] 时间戳（832x464）：场景 " << std::fixed << std::setprecision(4) << *scene << " 毫秒，泛光 "
                                  << *bloom << " 毫秒，合成 " << *composite << " 毫秒，整拍 " << result.times->frameMs() << " 毫秒\n"
                                  << std::setprecision(6);
                    }
                }
            }
        }

        if (g_failures == 0) {
            std::cout << "[PASS] post: " << g_checks << " checks\n";
        } else {
            std::cout << "[FAIL] post: " << g_checks << " checks, " << g_failures << " failures\n";
        }
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "post_test：" << e.what() << '\n';
        return 2;
    }
}
