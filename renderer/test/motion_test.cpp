// motion_test：动态模糊（C20 的后半）的逐像素测试。离屏，要显卡，走真的 Composer::draw（场景通道、模糊通道、合成）加读回。
// 目标图 832x464，和测试图一样大，所以绘制矩形就是整张图，内参是湖的那一组（camera/Reproject.h）。不开泛光和色调映射，
// 合成通道只做固定功能的 sRGB 编码。开验证层：PENELOPEIA_GPU_TEST_VALIDATE=1。
//   1. CPU 版的数学：背景的位移在画面中心是 fx·tan θ（向右转是正的）、绕竖直轴转时同一列的位移相同、射线转到相机后面时
//      是 0、不转时是 0；无人机上的一点的位移（平移 0.1 个单位是 fx·0.1/2）、机体中心的位移；抖动在 [0, 1) 里、不同的采样点
//      不同、同一个地方两次一样
//   2. 零速度的一拍（两个旗子都是 0）和不做模糊逐字节相同
//   3. 背景：竖条纹加渐变的一张图，相机向右转 0.5 度（快门打开时到现在），结果对 CPU 的同一套采样（旋转算位移、
//      同样的抖动、双线性采样、16 位浮点的舍入）每个像素差不超过 1 个灰阶
//   4. 拖影：画面中心一条 1 个像素宽的亮线，向右转 0.5 度，拖影在亮线的右边（运动的后面），长度对 CPU 的同一套采样
//      1 个像素以内、对解析的 fx·tan θ；左边没有
//   5. 无人机：正对着相机的立方体往右飞，快门打开时偏左 0.1 个单位。拖影从立方体的左边伸出去 fx·0.1/2 = 20.78 个像素，
//      前缘变淡，每个像素对 CPU 的同一套采样差不超过 1 个灰阶
//   6. 时间戳（运行时支持时）：多了 kMotionEnd，场景、模糊、合成各有时间
//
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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "RHI/O5MInstance.h"
#include "render/Composer.h"
#include "render/DepthTarget.h"
#include "render/Drone.h"
#include "render/GpuTimer.h"
#include "render/MotionChain.h"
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

// ---- 16 位浮点：场景图和模糊图都是 RGBA16F，CPU 的参照要在同一处舍入 ----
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
    bool operator==(const Rgb&) const = default;
};

Rgb pixelAt(const std::vector<uint8_t>& pixels, uint32_t x, uint32_t y) {
    const uint8_t* px = &pixels[(static_cast<size_t>(y) * kWidth + x) * 4];
    return Rgb{ px[0], px[1], px[2] };
}

// ---- 一个 glTF 二进制：原点周围 -1 到 1 的立方体，12 个三角形，一个材质（黑底、金属度 1、粗糙、洋红的自发光，没有贴图）。
// 金属度 1 配黑的底色，菲涅耳的 F0 就是黑：没有高光也没有环境光的反射，颜色正好是自发光的 (1, 0, 1)（线性的场景图里
// 就是这一组数，CPU 的参照按它写） ----
std::vector<uint8_t> buildCubeGlb() {
    struct Face {
        float n[3];
        float t[3];
        float b[3];
    };
    const Face faces[] = {
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
        {{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}, {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{0, -1, 0}, {0, 0, -1}, {1, 0, 0}},
    };
    std::string blob;
    const auto push = [&blob](const float* v, int n) {
        for (int i = 0; i < n; ++i) {
            blob.append(reinterpret_cast<const char*>(&v[i]), 4);
        }
    };
    for (const Face& f : faces) {
        for (const auto [st, sb] : { std::pair(-1.0f, -1.0f), {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f} }) {
            float p[3];
            for (int i = 0; i < 3; ++i) {
                p[i] = f.n[i] + st * f.t[i] + sb * f.b[i];
            }
            push(p, 3);
        }
    }
    for (const Face& f : faces) {
        for (int k = 0; k < 4; ++k) {
            push(f.n, 3);
        }
    }
    for (uint16_t face = 0; face < 6; ++face) {
        const uint16_t k = static_cast<uint16_t>(face * 4);
        for (const uint16_t index : { k, static_cast<uint16_t>(k + 1), static_cast<uint16_t>(k + 2), k,
                                      static_cast<uint16_t>(k + 2), static_cast<uint16_t>(k + 3) }) {
            blob.append(reinterpret_cast<const char*>(&index), 2);
        }
    }
    const std::string js0 =
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":"cube"}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],)"
        R"("materials":[{"name":"magenta","pbrMetallicRoughness":{"baseColorFactor":[0,0,0,1],"metallicFactor":1.0,)"
        R"("roughnessFactor":1.0},"emissiveFactor":[1.0,0.0,1.0]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3","min":[-1,-1,-1],"max":[1,1,1]},)"
        R"({"bufferView":1,"componentType":5126,"count":24,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":36,)"
        R"("type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":288,"target":34962},)"
        R"({"buffer":0,"byteOffset":288,"byteLength":288,"target":34962},)"
        R"({"buffer":0,"byteOffset":576,"byteLength":72,"target":34963}],)"
        R"("buffers":[{"byteLength":648}]})";
    std::string js = js0;
    js += std::string((4 - js0.size() % 4) % 4, ' ');        // JSON 的块用空格补到 4 的倍数
    std::vector<uint8_t> out;
    const auto u32 = [&out](uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            out.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
    };
    const uint32_t total = static_cast<uint32_t>(12 + 8 + js.size() + 8 + blob.size());
    u32(0x46546C67u);
    u32(2);
    u32(total);
    u32(static_cast<uint32_t>(js.size()));
    u32(0x4E4F534Au);
    out.insert(out.end(), js.begin(), js.end());
    u32(static_cast<uint32_t>(blob.size()));
    u32(0x004E4942u);
    out.insert(out.end(), blob.begin(), blob.end());
    return out;
}

// 两张图差得最多的像素（三个通道），和差超过 1 的像素数
std::pair<int, size_t> compare(const std::vector<uint8_t>& gpu, const std::vector<int>& cpuCodes) {
    int worst = 0;
    size_t over = 0;
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const Rgb p = pixelAt(gpu, x, y);
            const int* c = &cpuCodes[(static_cast<size_t>(y) * kWidth + x) * 3];
            const int d = std::max({ std::abs(p.r - c[0]), std::abs(p.g - c[1]), std::abs(p.b - c[2]) });
            worst = std::max(worst, d);
            over += d > 1 ? 1u : 0u;
        }
    }
    return { worst, over };
}

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_motion_test",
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

        const vk::Extent2D kTarget{ kWidth, kHeight };
        const cam::Intrinsics k = cam::kLakeIntrinsics;
        TextureRing ring(device, kWidth, kHeight);
        Composer composer(device, vk::Format::eB8G8R8A8Srgb, ring.setLayout());
        OffscreenTarget target(device, kTarget, vk::Format::eB8G8R8A8Srgb, 2);
        SceneTarget sceneTargets(device, kTarget, ring.sampler(), 2);
        std::vector<vk::ImageView> views, depthViews;
        for (uint32_t i = 0; i < 2; ++i) {
            views.push_back(sceneTargets.slot(i).colorView);
            depthViews.push_back(sceneTargets.slot(i).depthView);
        }
        MotionChain chain(device, kTarget, ring.sampler(), 2, views, depthViews);
        CHECK(chain.slot(0).image != chain.slot(1).image, "两个帧槽各有自己的模糊图");
        CHECK(chain.views().size() == 2, "两个帧槽各有一个视图给泛光和合成");

        const GpuTimer::Support support = GpuTimer::probe(device.getPhysicalDevice(), device.getQueueFamilyIndex());
        std::unique_ptr<GpuTimer> timer;
        if (support.supported) {
            timer = std::make_unique<GpuTimer>(device.getDevice(), support, 2);
        }
        std::cout << "GPU 时间戳：" << (timer ? "支持" : "这个运行时不支持，第 6 项跳过") << '\n';

        // 临时目录放拼好的 GLB
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("penelopeia_motion_test_" + std::to_string(
                                      std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        if (!std::filesystem::create_directories(dir)) {
            throw std::runtime_error("建不了临时目录 " + dir);
        }
        const std::string glbPath = dir + "/cube.glb";
        {
            const std::vector<uint8_t> glb = buildCubeGlb();
            std::ofstream file(glbPath, std::ios::binary);
            file.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
            if (!file) {
                throw std::runtime_error("写不了 " + glbPath);
            }
        }
        const drone::Propellers kNoProps{ .enabled = false, .armDistance = 0.0, .radius = 0.0 };
        Drone drone(device, drone::ModelOptions{ .path = glbPath, .sizeMeters = 0.0 }, kNoProps, 2);

        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
        // 测试图：上半是竖条纹（8 个像素亮、8 个像素暗），下半是横向的渐变
        const auto fillStripes = [&frame, &ring]() {
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const uint8_t c = y < kHeight / 2 ? static_cast<uint8_t>((x / 8) % 2 ? 40 : 230)
                                                      : static_cast<uint8_t>(x * 256 / kWidth);
                    row[x * 4 + 0] = c;
                    row[x * 4 + 1] = c;
                    row[x * 4 + 2] = c;
                    row[x * 4 + 3] = 255;
                }
            }
        };
        // 画面中心一条 1 个像素宽的亮线，其余是暗的
        const auto fillLine = [&frame, &ring, cx = k.cx]() {
            const int line = static_cast<int>(cx);
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const uint8_t c = static_cast<int>(x) == line ? 240 : 16;
                    row[x * 4 + 0] = c;
                    row[x * 4 + 1] = c;
                    row[x * 4 + 2] = c;
                    row[x * 4 + 3] = 255;
                }
            }
        };
        // 一块中灰，给无人机那一项当背景
        const auto fillGrey = [&frame, &ring]() {
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    row[x * 4 + 0] = 64;
                    row[x * 4 + 1] = 64;
                    row[x * 4 + 2] = 64;
                    row[x * 4 + 3] = 255;
                }
            }
        };

        uint32_t drawCounter = 0;
        size_t texSlot = 0;
        // 画一拍并读回。相机是单位矩阵（基准就是相机的坐标）。motion 是空：不做模糊
        const auto draw = [&](bool upload, const MotionPush* motion, const MotionUniforms* uniforms, bool drawDrone) {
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
            if (drawDrone) {
                // 机体（x 前、y 左、z 上）摆在相机前方 3 个单位：机体的 x 是相机的 z，y 是 −x，z 是 −y。正对着相机的那个面
                // 在 z = 2 上，画面上是从 (cx − fx/2, cy − fy/2) 到 (cx + fx/2, cy + fy/2) 的方块
                glm::dmat4 body(1.0);
                body[0] = glm::dvec4(0.0, 0.0, 1.0, 0.0);
                body[1] = glm::dvec4(-1.0, 0.0, 0.0, 0.0);
                body[2] = glm::dvec4(0.0, -1.0, 0.0, 0.0);
                body[3] = glm::dvec4(0.0, 0.0, 3.0, 1.0);
                drone.setFrame(slot, glm::dmat4(1.0), k, kWidth, kHeight, drone::defaultLight(glm::dmat4(1.0)));
                scene.record = [&drone, slot, body](vk::raii::CommandBuffer& cmd) {
                    drone.record(cmd, slot, body, 1.0, { 0.0, 0.0, 0.0, 0.0 }, 0.0);
                };
            }
            Composer::Motion m;
            const Composer::Motion* motionArg = nullptr;
            if (motion != nullptr) {
                m.chain = &chain;
                m.frameSlot = slot;
                m.push = *motion;
                chain.setUp(slot, uniforms ? *uniforms : MotionUniforms{});
                motionArg = &m;
            }
            const Composer::Timing timing{ timer.get(), slot };
            const Composer::Readback readback = target.readback();
            composer.draw(ring, texSlot, upload, target.target(slot), Composer::Overlay{}, f.command, &f.fence,
                          nullptr, nullptr, &readback, timer ? &timing : nullptr, nullptr, &scene, nullptr, motionArg);
            waitFence(device.getDevice(), *f.fence);
            std::optional<GpuTimer::Times> times;
            if (timer) {
                times = timer->readBack(slot);
            }
            return std::make_pair(target.readPixels(), times);
        };

        // 一拍的参数：内参、尺寸、拍号、采样点数、旗子
        const auto pushOf = [&](uint32_t beat, uint32_t samples, bool rotating, bool droneMoving) {
            return MotionPush{
                glm::vec4(static_cast<float>(k.fx), static_cast<float>(k.fy), static_cast<float>(k.cx), static_cast<float>(k.cy)),
                glm::vec4(static_cast<float>(kWidth), static_cast<float>(kHeight), static_cast<float>(beat), static_cast<float>(samples)),
                glm::vec4(40.0f, static_cast<float>(drone::kNearPlane), rotating ? 1.0f : 0.0f, droneMoving ? 1.0f : 0.0f),
            };
        };
        const auto withRotation = [](MotionPush p, const glm::dmat3& r) {
            p.r0 = glm::vec4(glm::vec3(r[0]), 0.0f);
            p.r1 = glm::vec4(glm::vec3(r[1]), 0.0f);
            p.r2 = glm::vec4(glm::vec3(r[2]), 0.0f);
            return p;
        };
        // 相机向右转了 deg 度（朝 +x）：把快门打开时的相机坐标换到现在的旋转。相机坐标是 x 右、y 下、z 前，绕 +y 的正旋转
        // 把 z 转向 +x，所以坐标的换法是 −deg
        const auto yaw = [](double deg) { return glm::mat3_cast(glm::angleAxis(glm::radians(-deg), glm::dvec3(0.0, 1.0, 0.0))); };

        // CPU 版的场景图：测试图解码到线性、存成 16 位浮点
        const auto cpuScene = [&frame, &ring]() {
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
        const auto codesOf = [](const post::Image& image) {
            std::vector<int> codes(image.size() * 3);
            for (size_t i = 0; i < image.size(); ++i) {
                for (int ch = 0; ch < 3; ++ch) {
                    // 模糊图也是 16 位浮点：先舍到半精度，再编码
                    codes[i * 3 + ch] = codeOf(roundHalf(image[i][ch]));
                }
            }
            return codes;
        };
        const motion::Config kConfig{ 180.0f, 8, 40.0f };
        const float kNear = static_cast<float>(drone::kNearPlane);

        // ---- 1. CPU 版的数学 ----
        {
            const glm::dmat3 r = yaw(0.5);
            const glm::vec2 centre = motion::backgroundVelocity(r, k, glm::vec2(static_cast<float>(k.cx), static_cast<float>(k.cy)), true);
            const double want = k.fx * std::tan(glm::radians(0.5));
            // 向右转，画面往左滑，中心的内容是从右边拖过来的：位移是正的
            CHECK(std::abs(centre.x - want) < 1e-5 * want && std::abs(centre.y) < 1e-3, "画面中心的位移是 fx·tan θ（向右转是正的）");
            const glm::vec2 left = motion::backgroundVelocity(yaw(-0.5), k, glm::vec2(static_cast<float>(k.cx), static_cast<float>(k.cy)), true);
            CHECK(std::abs(left.x + want) < 1e-5 * want, "向左转是负的");
            // 同一列上的位移：横的是常数；纵的随行号线性地变（透视：同一列上越靠边，纵向的缩放越多），上下对称
            const glm::vec2 top = motion::backgroundVelocity(r, k, glm::vec2(static_cast<float>(k.cx), 20.5f), true);
            const glm::vec2 bottom = motion::backgroundVelocity(r, k, glm::vec2(static_cast<float>(k.cx), 440.5f), true);
            CHECK(std::abs(top.x - centre.x) < 1e-3 && std::abs(bottom.x - centre.x) < 1e-3,
                  "绕竖直轴转：同一列上的横向位移相同");
            const double rowsFromCentre = (440.5 - 20.5) / 2.0;
            const double columnScale = 1.0 / (std::cos(glm::radians(0.5))) - 1.0;
            const double verticalWant = k.fy * (rowsFromCentre / k.fy) * columnScale;
            CHECK(std::abs(top.y + verticalWant) < 1e-3 && std::abs(bottom.y - verticalWant) < 1e-3,
                  "同一列上的纵向位移：上下对称，大小是 fy·(行数 / fy)·(1 / cos θ − 1)");
            CHECK(motion::backgroundVelocity(r, k, glm::vec2(415.5f, 231.5f), false) == glm::vec2(0.0f), "不转的那一拍位移是 0");
            CHECK(motion::backgroundVelocity(yaw(120.0), k, glm::vec2(415.5f, 231.5f), true) == glm::vec2(0.0f),
                  "射线转到相机后面时是 0");
            // 无人机：第 5 项的那个立方体（正对着相机，中心在 3 个单位外，快门打开时偏左 0.1），方块里的位移到处都是
            // −fx·0.1/2，中心也是；点到相机后面时是空
            glm::dmat4 bodyNow(1.0);
            bodyNow[0] = glm::dvec4(0.0, 0.0, 1.0, 0.0);
            bodyNow[1] = glm::dvec4(-1.0, 0.0, 0.0, 0.0);
            bodyNow[2] = glm::dvec4(0.0, -1.0, 0.0, 0.0);
            bodyNow[3] = glm::dvec4(0.0, 0.0, 3.0, 1.0);
            glm::dmat4 bodyOpen = bodyNow;
            bodyOpen[3] = glm::dvec4(-0.1, 0.0, 3.0, 1.0);
            MotionUniforms uniforms;
            uniforms.baseToBodyNow = glm::mat4(glm::inverse(bodyNow));
            uniforms.bodyToBaseOpen = glm::mat4(bodyOpen);
            const float cubeDepth = 1.0f - kNear / 2.0f;
            const glm::vec2 uniformVelocity(-static_cast<float>(k.fx * 0.1 / 2.0), 0.0f);
            const glm::vec2 centreVelocity(-static_cast<float>(k.fx * 0.1 / 3.0), 0.0f);      // 机体中心在 3 个单位外
            bool allSame = true;
            for (const glm::vec2& q : { glm::vec2(300.5f, 200.5f), glm::vec2(500.5f, 250.5f), glm::vec2(415.5f, 232.0f) }) {
                const std::optional<glm::vec2> v = motion::droneVelocity(uniforms, k, q, cubeDepth, kNear);
                allSame = allSame && v && glm::length(*v - uniformVelocity) < 1e-3f;
            }
            CHECK(allSame, "无人机上的一点的位移：平移 0.1 个单位是 fx·0.1/2 = 20.78 个像素");
            CHECK(glm::length(motion::centreVelocity(uniforms, k) - centreVelocity) < 1e-3f, "机体中心的位移是 fx·0.1/3（中心远 1 个单位）");
            glm::dmat4 behind = bodyOpen;
            behind[3] = glm::dvec4(0.0, 0.0, -3.0, 1.0);
            MotionUniforms behindUniforms = uniforms;
            behindUniforms.bodyToBaseOpen = glm::mat4(behind);
            CHECK(!motion::droneVelocity(behindUniforms, k, glm::vec2(300.5f, 200.5f), cubeDepth, kNear).has_value()
                      && motion::centreVelocity(behindUniforms, k) == glm::vec2(0.0f),
                  "快门打开时在相机后面：位移是空，中心是 0");
            bool inside = true, differs = false;
            for (uint32_t i = 0; i < 8; ++i) {
                const float j = motion::jitter(100, 200, 7, i);
                inside = inside && j >= 0.0f && j < 1.0f && j == motion::jitter(100, 200, 7, i);
                differs = differs || j != motion::jitter(100, 200, 7, (i + 1) % 8);
            }
            CHECK(inside, "抖动在 [0, 1) 里，同一个地方两次一样");
            CHECK(differs, "不同的采样点抖动不同");
            std::cout << "CPU：画面中心的位移 " << centre.x << " 像素，解析 " << want << "；上下两行的纵向位移 " << top.y << " "
                      << bottom.y << "，解析 ±" << verticalWant << "；机体中心的位移 " << motion::centreVelocity(uniforms, k).x
                      << "，解析 " << k.fx * 0.1 / 3.0 << "\n";
        }

        // ---- 2. 零速度的一拍和不做模糊逐字节相同 ----
        std::vector<uint8_t> plain;
        {
            fillStripes();
            const auto [a, ta] = draw(true, nullptr, nullptr, false);
            const MotionPush still = pushOf(3, 8, false, false);
            const auto [b, tb] = draw(false, &still, nullptr, false);
            CHECK(a == b, "两个旗子都是 0 的一拍和不做模糊逐字节相同");
            plain = a;
            if (ta && tb) {
                CHECK(ta->sceneMs().has_value() && !ta->motionMs().has_value() && tb->motionMs().has_value(),
                      "时间戳：不做模糊没有 kMotionEnd，做了有");
            }
        }

        // ---- 3. 背景：竖条纹绕竖直轴转 0.5 度，对 CPU ----
        {
            const glm::dmat3 r = yaw(0.5);
            const uint32_t beat = 11;
            const MotionPush push = withRotation(pushOf(beat, 8, true, false), r);
            const auto [got, times] = draw(false, &push, nullptr, false);
            const post::Image want = motionBlur(cpuScene(), kWidth, kHeight, r, k, beat, kConfig, true, nullptr);
            const auto [worst, over] = compare(got, codesOf(want));
            CHECK(worst <= 1, "转 0.5 度的一拍对 CPU 的同一套采样，每个像素不超过 1 个灰阶");
            CHECK(got != plain, "模糊过的图和没模糊的不一样");
            std::cout << "背景：对 CPU 最大的差 " << worst << " 个灰阶，超过 1 的像素 " << over << " 个\n";
            if (times) {
                CHECK(times->motionMs().has_value() && !times->bloomMs().has_value() && times->compositeMs().has_value(),
                      "时间戳：模糊通道有数、合成从它之后算");
                std::cout << "时间戳：场景 " << *times->sceneMs() << " 毫秒，模糊 " << *times->motionMs() << " 毫秒，合成 "
                          << *times->compositeMs() << " 毫秒\n";
            }
        }

        // ---- 4. 拖影的长度：亮线在转正方向（向右转）的那一拍，拖在它的后面，也就是右边 ----
        {
            fillLine();
            const double deg = 0.5;
            const glm::dmat3 r = yaw(deg);
            const uint32_t beat = 5;
            const MotionPush push = withRotation(pushOf(beat, 8, true, false), r);
            const auto [got, t2] = draw(true, &push, nullptr, false);
            const post::Image want = motionBlur(cpuScene(), kWidth, kHeight, r, k, beat, kConfig, true, nullptr);
            const std::vector<int> cpu = codesOf(want);
            const uint32_t row = static_cast<uint32_t>(k.cy);
            const int base = static_cast<int>(k.cx);
            // 中心一行：亮线在 x = cx 的那一列。从亮线往右，最后一个比背景亮 4 个灰阶以上的像素
            const auto smearOf = [&](const auto& red) {
                const int background = red(5);
                int last = base;
                for (int x = base; x < static_cast<int>(kWidth); ++x) {
                    if (std::abs(red(static_cast<uint32_t>(x)) - background) > 4) {
                        last = x;
                    }
                }
                return static_cast<double>(last - base) + 0.5;
            };
            const double smear = smearOf([&](uint32_t x) { return pixelAt(got, x, row).r; });
            const double cpuSmear = smearOf([&](uint32_t x) { return cpu[(static_cast<size_t>(row) * kWidth + x) * 3]; });
            const double length = k.fx * std::tan(glm::radians(deg));
            // 双线性采样让 1 个像素宽的线在两头各多出半个像素的过渡，所以拖影比位移全长略长
            CHECK(std::abs(smear - cpuSmear) <= 1.0, "拖影的长度对 CPU 的同一套采样，1 个像素以内");
            CHECK(cpuSmear >= length * 0.9 && cpuSmear <= length + 2.5, "拖影的长度对解析的 fx·tan θ");
            CHECK(pixelAt(got, static_cast<uint32_t>(base - 6), row).r <= pixelAt(got, 5, row).r + 4, "亮线的左边没有拖影");
            std::cout << "拖影：从亮线往右 " << smear << " 个像素（CPU " << cpuSmear << "），位移全长 " << length << "\n";
        }

        // ---- 5. 无人机：立方体往右飞，快门打开时偏左 0.1 个单位。拖影从立方体的左边伸出去，前缘变淡 ----
        {
            fillGrey();
            const uint32_t beat = 9;
            // 这一拍的位姿见 draw；快门打开时机体在相机的 x 上偏左 0.1
            glm::dmat4 bodyNow(1.0);
            bodyNow[0] = glm::dvec4(0.0, 0.0, 1.0, 0.0);
            bodyNow[1] = glm::dvec4(-1.0, 0.0, 0.0, 0.0);
            bodyNow[2] = glm::dvec4(0.0, -1.0, 0.0, 0.0);
            bodyNow[3] = glm::dvec4(0.0, 0.0, 3.0, 1.0);
            glm::dmat4 bodyOpen = bodyNow;
            bodyOpen[3] = glm::dvec4(-0.1, 0.0, 3.0, 1.0);
            MotionUniforms uniforms;
            uniforms.camToBaseNow = glm::mat4(1.0f);
            uniforms.baseToCamOpen = glm::mat4(1.0f);
            uniforms.baseToBodyNow = glm::mat4(glm::inverse(bodyNow));
            uniforms.bodyToBaseOpen = glm::mat4(bodyOpen);
            const glm::vec2 centre = motion::centreVelocity(uniforms, k);
            uniforms.centre = glm::vec4(centre, 0.0f, 0.0f);
            // 解析的深度和位移：正对着相机的面在 z = 2 上，深度是 1 − 近平面 / 2；背景是 1。像素中心的射线打在方块里的
            // 那些像素是方块（没有抗锯齿）。深度图按整像素取：给的是夹到图里以后的连续坐标，取它所在的那个像素
            const float cubeDepth = 1.0f - kNear / 2.0f;
            const auto inside = [&](const glm::vec2& q) {
                return std::abs(q.x - k.cx) < k.fx / 2.0 && std::abs(q.y - k.cy) < k.fy / 2.0;
            };
            DroneField field;
            field.moving = true;
            field.centre = centre;
            field.near = kNear;
            field.depth = [&](const glm::vec2& q) {
                return inside(glm::floor(q) + 0.5f) ? cubeDepth : 1.0f;
            };
            field.velocity = [&](const glm::vec2& q, float depth) { return motion::droneVelocity(uniforms, k, q, depth, kNear); };
            const auto [still, t1] = draw(true, nullptr, nullptr, true);
            const MotionPush push = pushOf(beat, 8, false, true);
            const auto [got, t2] = draw(false, &push, &uniforms, true);
            // CPU：场景图是灰底上方块里的洋红（线性 (1, 0, 1)）
            const post::Image grey = [&] {
                post::Image scene(static_cast<size_t>(kWidth) * kHeight);
                const glm::vec3 bg = glm::vec3(static_cast<float>(srgbToLinear(64)));
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        scene[static_cast<size_t>(y) * kWidth + x] =
                            inside(glm::vec2(x + 0.5f, y + 0.5f)) ? glm::vec3(1.0f, 0.0f, 1.0f) : bg;
                    }
                }
                return scene;
            }();
            const post::Image want = motionBlur(grey, kWidth, kHeight, glm::dmat3(1.0), k, beat, kConfig, false, &field);
            const std::vector<int> cpu = codesOf(want);
            const auto [worst, over] = compare(got, cpu);
            CHECK(worst <= 1, "无人机的一拍对 CPU 的同一套采样，每个像素不超过 1 个灰阶");
            {
                // 差超过 1 的像素落在哪一块（全过时都是 0）
                const int leftX = static_cast<int>(k.cx - k.fx / 2.0 + 0.5);
                const int rightX = static_cast<int>(k.cx + k.fx / 2.0 - 0.5);
                const int topY = static_cast<int>(k.cy - k.fy / 2.0 + 0.5);
                const int bottomY = static_cast<int>(k.cy + k.fy / 2.0 - 0.5);
                size_t elsewhere = 0, trail = 0, insideCube = 0;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const Rgb g = pixelAt(got, x, y);
                        const int* c = &cpu[(static_cast<size_t>(y) * kWidth + x) * 3];
                        if (std::max({ std::abs(g.r - c[0]), std::abs(g.g - c[1]), std::abs(g.b - c[2]) }) <= 1) {
                            continue;
                        }
                        if (static_cast<int>(y) < topY || static_cast<int>(y) > bottomY || static_cast<int>(x) > rightX) {
                            ++elsewhere;
                        } else if (static_cast<int>(x) < leftX) {
                            ++trail;
                        } else {
                            ++insideCube;
                        }
                    }
                }
                std::cout << "差超过 1 的像素：拖影里 " << trail << "，方块里 " << insideCube << "，别处 " << elsewhere << "\n";
            }
            // 拖影：中心一行里，方块左边（像素 cx − fx/2 起）以外最左边还带洋红的像素
            const uint32_t row = static_cast<uint32_t>(k.cy);
            const int left = static_cast<int>(k.cx - k.fx / 2.0 + 0.5);
            // 判据：比灰底的蓝高 2 个灰阶以上。GPU 和 CPU 各按自己的灰底
            const auto smearGpu = [&] {
                const int background = pixelAt(still, 5, row).b;
                int first = left;
                for (int x = left; x >= 0; --x) {
                    if (pixelAt(got, static_cast<uint32_t>(x), row).b > background + 2) {
                        first = x;
                    }
                }
                return static_cast<double>(left - first);
            }();
            const auto smearCpu = [&] {
                const int background = cpu[(static_cast<size_t>(row) * kWidth + 5) * 3 + 2];
                int first = left;
                for (int x = left; x >= 0; --x) {
                    if (cpu[(static_cast<size_t>(row) * kWidth + static_cast<uint32_t>(x)) * 3 + 2] > background + 2) {
                        first = x;
                    }
                }
                return static_cast<double>(left - first);
            }();
            const double analytic = k.fx * 0.1 / 2.0;
            CHECK(std::abs(smearGpu - smearCpu) <= 1.0, "拖影的长度对 CPU 的同一套采样，1 个像素以内");
            CHECK(std::abs(smearCpu - analytic) < 3.0, "拖影伸出去的长度对解析的 fx·0.1/2 = 20.78 像素，3 个像素以内");
            // 前缘变淡：方块右边往里 2 个像素的那一点的蓝，比不模糊时低；方块中心不变
            const int right = static_cast<int>(k.cx + k.fx / 2.0 - 0.5);
            CHECK(pixelAt(got, static_cast<uint32_t>(right - 2), row).b < pixelAt(still, static_cast<uint32_t>(right - 2), row).b - 8,
                  "前缘（方块右边往里 2 个像素）变淡");
            CHECK(pixelAt(got, static_cast<uint32_t>(k.cx), row) == pixelAt(still, static_cast<uint32_t>(k.cx), row),
                  "方块中心不变");
            CHECK(pixelAt(got, static_cast<uint32_t>(right + 6), row) == pixelAt(still, static_cast<uint32_t>(right + 6), row),
                  "方块右边 6 个像素以外的背景不变（拖影只在后面）");
            std::cout << "无人机：对 CPU 最大的差 " << worst << " 个灰阶，超过 1 的像素 " << over << " 个；拖影从方块左边伸出 "
                      << smearGpu << " 个像素（CPU " << smearCpu << "），解析 " << analytic << "\n";
        }

        std::filesystem::remove_all(dir);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] 异常：" << e.what() << "\n";
        ++g_failures;
    }
    if (g_failures == 0) {
        std::cout << "[PASS] motion: " << g_checks << " checks\n";
    } else {
        std::cerr << "[FAIL] motion: " << g_failures << " of " << g_checks << " checks failed\n";
    }
    return g_failures == 0 ? 0 : 1;
}
