// dissolve_test：溶解噪声（C21）的逐像素测试。离屏，要显卡，走真的 Composer::draw（场景通道、合成通道）加读回。
// 目标图 832x464，和测试图一样大，所以绘制矩形就是整张图，内参是湖的那一组（camera/Reproject.h）。不开泛光和色调映射，
// 合成通道只做固定功能的 sRGB 编码。开验证层：PENELOPEIA_GPU_TEST_VALIDATE=1。
//   1. CPU 版的数学：哈希在 [0, 1) 里、均值 0.5、同一个地方两次一样、种子换了就不同；噪声在 [0, 1) 里、均值 0.5 上下；
//      轮廓的份额在入射角 50 度以内是 0、87 度以外是 1、中间单调；朝上的面份额乘 0.3；正对着相机的面的覆盖率是 1
//   2. 关着：强度是 0 的无人机（走原来的片元着色器）和强度 0.5 的无人机不画溶解时逐字节相同；强度 0.5、画溶解、
//      正对着相机、颗粒是 0 的立方体也和它们逐字节相同（一个片元也不丢）
//   3. 斜 60 度的方板：留下来的比例对解析的差不到 2 个百分点；逐像素对
//      CPU 的决定不同的不到 0.1%；丢掉的片元不写深度，后面的一块板从那里露出来
//   4. 桨叶（细的部分）：留下来的比例对解析的差不到 2 个百分点；逐像素对 CPU 一致
//   5. 同一张神经帧连画两拍逐字节相同；换一张神经帧图案变了，变的像素只在这一块里面
//   6. 颗粒：正对着相机的立方体、颗粒 0.5，每个像素对 CPU 差不超过 1 个灰阶
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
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
#include <stdexcept>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "RHI/O5MInstance.h"
#include "render/Composer.h"
#include "render/Drone.h"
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

double linearToSrgb(double c) {
    return c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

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

// ---- glTF 二进制，一块板或者一个立方体：黑底、金属度 1、粗糙、只有自发光（没有贴图）。金属度 1 配黑的底色，菲涅耳的
// F0 就是黑：没有高光也没有环境光的反射，颜色正好是自发光的那一组数（线性的场景图里就是它，CPU 的参照按它写） ----
// 板：z = 0 的平面上一块 half 见方的方块，法线朝 +z。立方体：原点周围 ±half。cube 为真时是立方体，否则是板
std::vector<uint8_t> buildGlb(const float emissive[3], float half, bool cube) {
    std::string blob;
    const auto push = [&blob](const float* v, int n) {
        for (int i = 0; i < n; ++i) {
            blob.append(reinterpret_cast<const char*>(&v[i]), 4);
        }
    };
    const uint32_t vertexCount = cube ? 24u : 4u;
    const uint32_t indexCount = cube ? 36u : 6u;
    if (cube) {
        struct Face {
            float n[3];
            float t[3];
            float b[3];
        };
        const Face faces[] = {
            {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}, {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
            {{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}, {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{0, -1, 0}, {0, 0, -1}, {1, 0, 0}},
        };
        for (const Face& f : faces) {
            for (const auto [st, sb] : { std::pair(-1.0f, -1.0f), {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f} }) {
                float p[3];
                for (int i = 0; i < 3; ++i) {
                    p[i] = half * (f.n[i] + st * f.t[i] + sb * f.b[i]);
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
    } else {
        // 从 +z 看逆时针
        for (const auto [x, y] : { std::pair(-1.0f, -1.0f), {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f} }) {
            const float p[3] = { half * x, half * y, 0.0f };
            push(p, 3);
        }
        for (int k = 0; k < 4; ++k) {
            const float n[3] = { 0.0f, 0.0f, 1.0f };
            push(n, 3);
        }
        for (const uint16_t index : { 0, 1, 2, 0, 2, 3 }) {
            blob.append(reinterpret_cast<const char*>(&index), 2);
        }
    }
    const uint32_t positionsBytes = vertexCount * 12;
    const uint32_t normalsBytes = vertexCount * 12;
    const uint32_t indicesBytes = indexCount * 2;
    std::ostringstream json;
    json << std::fixed << std::setprecision(6)
         << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":"shape"}],)"
         << R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],)"
         << R"("materials":[{"name":"flat","pbrMetallicRoughness":{"baseColorFactor":[0,0,0,1],"metallicFactor":1.0,)"
         << R"("roughnessFactor":1.0},"emissiveFactor":[)" << emissive[0] << ',' << emissive[1] << ',' << emissive[2] << "]}],"
         << R"("accessors":[{"bufferView":0,"componentType":5126,"count":)" << vertexCount << R"(,"type":"VEC3"},)"
         << R"({"bufferView":1,"componentType":5126,"count":)" << vertexCount << R"(,"type":"VEC3"},{"bufferView":2,)"
         << R"("componentType":5123,"count":)" << indexCount << R"(,"type":"SCALAR"}],)"
         << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" << positionsBytes << R"(,"target":34962},)"
         << R"({"buffer":0,"byteOffset":)" << positionsBytes << R"(,"byteLength":)" << normalsBytes << R"(,"target":34962},)"
         << R"({"buffer":0,"byteOffset":)" << positionsBytes + normalsBytes << R"(,"byteLength":)" << indicesBytes
         << R"(,"target":34963}],)" << R"("buffers":[{"byteLength":)" << positionsBytes + normalsBytes + indicesBytes << "}]}";
    std::string js = json.str();
    js += std::string((4 - js.size() % 4) % 4, ' ');        // JSON 的块用空格补到 4 的倍数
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

std::string writeGlb(const std::string& dir, const std::string& name, const float emissive[3], float half, bool cube) {
    const std::string path = dir + "/" + name;
    const std::vector<uint8_t> glb = buildGlb(emissive, half, cube);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    if (!file) {
        throw std::runtime_error("写不了 " + path);
    }
    return path;
}

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_dissolve_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        std::cout << "设备：" << device.getPhysicalDevice().getProperties().deviceName << '\n';

        // ---- 1. CPU 版的数学 ----
        {
            double sum = 0.0;
            int count = 0;
            bool inRange = true;
            bool same = true;
            bool differs = false;
            for (uint32_t y = 0; y < 200; y += 3) {
                for (uint32_t x = 0; x < 400; x += 5) {
                    const float h = drone::dissolveHash(x, y, 7u);
                    inRange = inRange && h >= 0.0f && h < 1.0f;
                    sum += h;
                    ++count;
                    same = same && drone::dissolveHash(x, y, 7u) == h;
                    differs = differs || drone::dissolveHash(x, y, 8u) != h;
                }
            }
            const double mean = sum / count;
            CHECK(inRange, "哈希在 [0, 1) 里");
            CHECK(std::abs(mean - 0.5) < 0.02, "哈希的均值是 0.5");
            CHECK(same, "同一个地方两次的哈希一样");
            CHECK(differs, "种子换了哈希就不同");
            double noiseSum = 0.0;
            int noiseCount = 0;
            bool noiseInRange = true;
            for (uint32_t y = 0; y < 300; y += 2) {
                for (uint32_t x = 0; x < 600; x += 2) {
                    const float n = drone::dissolveNoise(glm::vec2(x + 0.5f, y + 0.5f), 5.0f, 3u);
                    noiseInRange = noiseInRange && n >= 0.0f && n < 1.0f;
                    noiseSum += n;
                    ++noiseCount;
                }
            }
            const double noiseMean = noiseSum / noiseCount;
            CHECK(noiseInRange, "噪声在 [0, 1) 里");
            CHECK(std::abs(noiseMean - 0.5) < 0.02, "噪声的均值是 0.5");
            const auto edgeAt = [](double deg, float topness = 0.0f) {
                return drone::dissolveEdge(static_cast<float>(std::cos(glm::radians(deg))), topness);
            };
            CHECK(edgeAt(0.0) == 0.0f && edgeAt(49.0) == 0.0f, "入射角 50 度以内轮廓的份额是 0");
            CHECK(edgeAt(88.0) == 1.0f && edgeAt(90.0) == 1.0f, "入射角 87 度以外轮廓的份额是 1");
            bool monotone = true;
            for (double deg = 49.0; deg < 88.0; deg += 0.5) {
                monotone = monotone && edgeAt(deg) <= edgeAt(deg + 0.5);
            }
            CHECK(monotone, "轮廓的份额随入射角单调");
            CHECK(std::abs(edgeAt(75.0, 1.0f) - 0.3f * edgeAt(75.0)) < 1e-6f, "朝上的面轮廓的份额乘 0.3");
            CHECK(drone::dissolveCoverage(0.5f, 1.0f, 0.0f, 1.0f, 1.0f) == 1.0f, "正对着相机、朝上的面覆盖率是 1");
            CHECK(std::abs(drone::dissolveCoverage(0.5f, 0.5f, 0.0f, 1.0f, 0.0f) - (1.0 - 0.5f * edgeAt(60.0))) < 1e-6f,
                  "斜 60 度、噪声是 1 的地方覆盖率是 1 − 强度 × 份额");
            std::cout << "CPU：哈希的均值 " << mean << "，噪声的均值 " << noiseMean << "；入射角 60 度时轮廓的份额 "
                      << edgeAt(60.0) << '\n';
        }

        vk::raii::CommandPool commandPool(device.getDevice(),
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, device.getQueueFamilyIndex()));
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

        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("penelopeia_dissolve_test_" + std::to_string(
                                      std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        if (!std::filesystem::create_directories(dir)) {
            throw std::runtime_error("建不了临时目录 " + dir);
        }
        const float kMagenta[3] = { 1.0f, 0.0f, 1.0f };
        const float kCyan[3] = { 0.0f, 1.0f, 1.0f };
        const std::string quadPath = writeGlb(dir, "quad.glb", kMagenta, 0.5f, false);
        const std::string farPath = writeGlb(dir, "far.glb", kCyan, 2.0f, false);
        const std::string cubePath = writeGlb(dir, "cube.glb", kMagenta, 0.5f, true);
        const std::string tinyPath = writeGlb(dir, "tiny.glb", kMagenta, 0.002f, true);

        const drone::Propellers kNoProps{ .enabled = false, .armDistance = 0.0, .radius = 0.0 };
        const drone::Dissolve kOff{};
        const drone::Dissolve kOn{ .amount = 0.5, .grain = 0.0f, .cellPx = 5.0f };
        const drone::Dissolve kGrain{ .amount = 0.5, .grain = 0.5f, .cellPx = 5.0f };
        Drone offQuad(device, drone::ModelOptions{ .path = quadPath, .sizeMeters = 0.0 }, kNoProps, 2, kOff);
        Drone onQuad(device, drone::ModelOptions{ .path = quadPath, .sizeMeters = 0.0 }, kNoProps, 2, kOn);
        Drone farQuad(device, drone::ModelOptions{ .path = farPath, .sizeMeters = 0.0 }, kNoProps, 2, kOff);
        Drone offCube(device, drone::ModelOptions{ .path = cubePath, .sizeMeters = 0.0 }, kNoProps, 2, kOff);
        Drone onCube(device, drone::ModelOptions{ .path = cubePath, .sizeMeters = 0.0 }, kNoProps, 2, kOn);
        Drone grainCube(device, drone::ModelOptions{ .path = cubePath, .sizeMeters = 0.0 }, kNoProps, 2, kGrain);
        Drone blades(device, drone::ModelOptions{ .path = tinyPath, .sizeMeters = 0.0 }, drone::Propellers{ .enabled = true, .armDistance = 0.5, .radius = 0.4 },
                     2, kOn);
        Drone bladesOff(device, drone::ModelOptions{ .path = tinyPath, .sizeMeters = 0.0 },
                        drone::Propellers{ .enabled = true, .armDistance = 0.5, .radius = 0.4 }, 2, kOff);

        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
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
        fillGrey();

        // 摆法。body 是机体的坐标 → 相机的坐标（基准就是相机的坐标）。glTF 的模型坐标进机体时换轴：模型的 +z 是机体的 +x
        // （Drone.cpp 的 axes），所以板的法线（模型的 +z）是机体的 +x，板面在机体的 yz 平面上。
        // 正对着相机的板：机体的 +x 转到相机的前方（绕竖直轴转 90 度），正前方 3 个单位。立方体是对称的，同一个摆法
        glm::dmat4 facingBody(1.0);
        facingBody[0] = glm::dvec4(0.0, 0.0, -1.0, 0.0);
        facingBody[2] = glm::dvec4(1.0, 0.0, 0.0, 0.0);
        facingBody[3] = glm::dvec4(0.0, 0.0, 3.0, 1.0);
        // 斜 60 度的板：法线是 (sin 60, 0, −cos 60)，朝着相机、偏向右边，和视线的夹角是 60 度；正前方 6 个单位
        const double tilt = glm::radians(60.0);
        glm::dmat4 tiltedBody(1.0);
        tiltedBody[0] = glm::dvec4(std::sin(tilt), 0.0, -std::cos(tilt), 0.0);
        tiltedBody[1] = glm::dvec4(0.0, 1.0, 0.0, 0.0);
        tiltedBody[2] = glm::dvec4(std::cos(tilt), 0.0, std::sin(tilt), 0.0);
        tiltedBody[3] = glm::dvec4(0.0, 0.0, 6.0, 1.0);
        const glm::dvec3 tiltedNormal(std::sin(tilt), 0.0, -std::cos(tilt));
        // 远处的一块板：和正对着相机的一样，正前方 8 个单位
        glm::dmat4 farBody = facingBody;
        farBody[3] = glm::dvec4(0.0, 0.0, 8.0, 1.0);
        // 桨叶：机体的 x（桨叶的方向）是相机的 x，机体的 z（桨的转轴）朝 (0, −sin 30, cos 30)（入射角 30 度，轮廓的份额
        // 是 0，只剩“细的”那一份），正前方 1.5 个单位
        const double lean = glm::radians(30.0);
        glm::dmat4 bladeBody(1.0);
        bladeBody[0] = glm::dvec4(1.0, 0.0, 0.0, 0.0);
        bladeBody[1] = glm::dvec4(0.0, std::cos(lean), std::sin(lean), 0.0);
        bladeBody[2] = glm::dvec4(0.0, -std::sin(lean), std::cos(lean), 0.0);
        bladeBody[3] = glm::dvec4(0.0, 0.0, 1.5, 1.0);
        const glm::dvec3 bladeNormal = glm::vec3(bladeBody[2]);

        uint32_t drawCounter = 0;
        size_t texSlot = 0;
        // 画一拍并读回。items 是要画的几样：无人机、机体的变换、画不画溶解
        struct Item {
            Drone* drone;
            glm::dmat4 body;
            bool dissolve;
        };
        const auto draw = [&](const std::vector<Item>& items, uint32_t neuralFrame) {
            const uint32_t slot = drawCounter % 2;
            ++drawCounter;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            texSlot = ring.stage(frame);
            for (const Item& item : items) {
                item.drone->setFrame(slot, glm::dmat4(1.0), k, kWidth, kHeight, drone::defaultLight(glm::dmat4(1.0)), neuralFrame);
            }
            Composer::Scene scene;
            scene.targets = &sceneTargets;
            scene.frameSlot = slot;
            std::vector<Item> copy = items;
            scene.record = [&copy, slot](vk::raii::CommandBuffer& cmd) {
                for (const Item& item : copy) {
                    item.drone->record(cmd, slot, item.body, 1.0, { 0.0, 0.0, 0.0, 0.0 }, 0.0, item.dissolve);
                }
            };
            const Composer::Readback readback = target.readback();
            composer.draw(ring, texSlot, true, target.target(slot), Composer::Overlay{}, f.command, &f.fence, nullptr, nullptr,
                          &readback, nullptr, nullptr, &scene, nullptr, nullptr);
            waitFence(device.getDevice(), *f.fence);
            return target.readPixels();
        };
        // 像素中心上的射线（相机坐标，不归一）
        const auto rayAt = [&](uint32_t x, uint32_t y) {
            return glm::dvec3((x + 0.5 - k.cx) / k.fx, (y + 0.5 - k.cy) / k.fy, 1.0);
        };

        // 自发光的洋红和青在目标图上的码值（没有高光和环境光的反射，见 buildGlb）
        const Rgb kMagentaRgb{ codeOf(1.0), 0, codeOf(1.0) };
        const Rgb kCyanRgb{ 0, codeOf(1.0), codeOf(1.0) };

        // ---- 2. 关着 ----
        {
            const auto a = draw({ { &offQuad, tiltedBody, true } }, 1);
            const auto b = draw({ { &onQuad, tiltedBody, false } }, 1);
            const auto c = draw({ { &onQuad, facingBody, true } }, 1);
            const auto d = draw({ { &offQuad, facingBody, true } }, 1);
            const auto e = draw({ { &onCube, facingBody, true } }, 1);
            const auto f = draw({ { &offCube, facingBody, true } }, 1);
            CHECK(a == b, "强度是 0 的无人机和强度 0.5 的无人机不画溶解：逐字节相同（都是原来的着色器）");
            size_t facingPixels = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    facingPixels += pixelAt(d, x, y) == kMagentaRgb ? 1u : 0u;
                }
            }
            CHECK(facingPixels > 2000, "正对着相机的板画出来了");
            CHECK(c == d, "强度 0.5、正对着相机、颗粒 0 的板一个片元也不丢：逐字节相同");
            CHECK(e == f, "强度 0.5、正对着相机的立方体一个片元也不丢：逐字节相同");
        }

        // ---- 3. 斜 60 度的板 ----
        const std::vector<uint8_t> reference = draw({ { &offQuad, tiltedBody, true } }, 5);
        const std::vector<uint8_t> farOnly = draw({ { &farQuad, farBody, true } }, 5);
        const Rgb kBackground = pixelAt(reference, 0, 0);
        {
            // 留下来的片元颜色不变（颗粒是 0），丢掉的是后面那块板的颜色或者背景
            const auto on = draw({ { &onQuad, tiltedBody, true }, { &farQuad, farBody, true } }, 5);
            size_t total = 0, kept = 0, mismatch = 0, wrongDiscarded = 0, wrongKept = 0;
            double analyticSum = 0.0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb ref = pixelAt(reference, x, y);
                    if (ref != kMagentaRgb) {
                        continue;
                    }
                    ++total;
                    const float noise = drone::dissolveNoise(glm::vec2(x + 0.5f, y + 0.5f), 5.0f, 5u);
                    const double facing = std::abs(glm::dot(tiltedNormal, glm::normalize(rayAt(x, y))));
                    const float coverage = drone::dissolveCoverage(0.5f, static_cast<float>(facing), 0.0f, noise, 0.0f);
                    analyticSum += coverage;
                    const bool cpuKept = drone::dissolveHash(x, y, 5u) < coverage;
                    const Rgb p = pixelAt(on, x, y);
                    const bool gpuKept = p == kMagentaRgb;
                    kept += gpuKept ? 1u : 0u;
                    mismatch += cpuKept != gpuKept ? 1u : 0u;
                    if (!gpuKept) {
                        // 不写深度：后面那块板从丢掉的地方露出来，没被板盖住的地方是背景
                        const Rgb want = pixelAt(farOnly, x, y);
                        wrongDiscarded += p == want ? 0u : 1u;
                    } else {
                        wrongKept += p == ref ? 0u : 1u;
                    }
                }
            }
            const double keptFraction = static_cast<double>(kept) / static_cast<double>(total);
            const double analytic = analyticSum / static_cast<double>(total);
            const double meanNoise = 1.0 - 0.5 * drone::dissolveEdge(static_cast<float>(std::cos(tilt)), 0.0f) * (0.2 + 0.8 * 0.5);
            std::cout << "斜 60 度的板：" << total << " 个像素，留下来的 " << kept << "（" << std::fixed << std::setprecision(4)
                      << keptFraction << "），解析的 " << analytic << "，噪声取均值的 " << meanNoise << "；逐像素和 CPU 不同的 "
                      << mismatch << " 个\n";
            CHECK(total > 2000, "板在画面里有 2000 个像素以上");
            // 远处那块板确实在板的后面（画面上盖住了它），不然“露出来”那一项是空的
            size_t farBehind = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    farBehind += pixelAt(reference, x, y) == kMagentaRgb && pixelAt(farOnly, x, y) == kCyanRgb ? 1u : 0u;
                }
            }
            CHECK(farBehind == total, "远处那块板盖住了斜板的整个范围");
            // 把每个像素的覆盖率加起来是期望值，实际留下来的个数在它附近（二项分布：2356 个像素时标准差 0.6 个百分点），
            // 只打印；逐像素的决定下面单独核
            CHECK(std::abs(keptFraction - meanNoise) < 0.02, "留下来的比例对解析的（噪声取均值）差不到 2 个百分点");
            CHECK(static_cast<double>(mismatch) < 0.001 * static_cast<double>(total), "逐像素对 CPU 的决定不同的不到 0.1%");
            CHECK(wrongDiscarded == 0, "丢掉的片元那一像素是后面那块板的颜色或者背景（不写深度）");
            CHECK(wrongKept == 0, "留下来的片元颜色不变");
        }

        // ---- 4. 桨叶 ----
        {
            const std::vector<uint8_t> off = draw({ { &bladesOff, bladeBody, true } }, 9);
            const auto on = draw({ { &blades, bladeBody, true } }, 9);
            size_t total = 0, kept = 0, mismatch = 0;
            double analyticSum = 0.0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb ref = pixelAt(off, x, y);
                    if (ref == kBackground) {
                        continue;
                    }
                    ++total;
                    const float noise = drone::dissolveNoise(glm::vec2(x + 0.5f, y + 0.5f), 5.0f, 9u);
                    const double facing = std::abs(glm::dot(bladeNormal, glm::normalize(rayAt(x, y))));
                    // 桨叶的法线是机体的竖直轴：朝上的面，份额里轮廓的那一部分乘 0.3；细的那一部分不乘
                    const float topness = static_cast<float>(std::abs(glm::dot(bladeNormal, glm::normalize(glm::dvec3(bladeBody[2])))));
                    const float coverage = drone::dissolveCoverage(0.5f, static_cast<float>(facing), 1.0f, noise, topness);
                    analyticSum += coverage;
                    const bool cpuKept = drone::dissolveHash(x, y, 9u) < coverage;
                    const bool gpuKept = pixelAt(on, x, y) == ref;
                    kept += gpuKept ? 1u : 0u;
                    mismatch += cpuKept != gpuKept ? 1u : 0u;
                }
            }
            const double keptFraction = static_cast<double>(kept) / static_cast<double>(total);
            const double analytic = analyticSum / static_cast<double>(total);
            std::cout << "桨叶：" << total << " 个像素，留下来的 " << kept << "（" << std::fixed << std::setprecision(4)
                      << keptFraction << "），解析的 " << analytic << "；逐像素和 CPU 不同的 " << mismatch << " 个\n";
            CHECK(total > 3000, "桨叶在画面里有 3000 个像素以上");
            CHECK(std::abs(keptFraction - analytic) < 0.02, "桨叶留下来的比例对解析的差不到 2 个百分点");
            CHECK(static_cast<double>(mismatch) < 0.001 * static_cast<double>(total), "桨叶逐像素对 CPU 的决定不同的不到 0.1%");
        }

        // ---- 5. 种子 ----
        {
            const auto a = draw({ { &onQuad, tiltedBody, true } }, 11);
            const auto b = draw({ { &onQuad, tiltedBody, true } }, 11);
            const auto c = draw({ { &onQuad, tiltedBody, true } }, 12);
            CHECK(a == b, "同一张神经帧连画两拍：逐字节相同");
            size_t changed = 0, changedOutside = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb p = pixelAt(a, x, y), q = pixelAt(c, x, y);
                    if (p == q) {
                        continue;
                    }
                    ++changed;
                    changedOutside += pixelAt(reference, x, y) == kMagentaRgb ? 0u : 1u;
                }
            }
            std::cout << "换一张神经帧：变了的像素 " << changed << " 个，板以外的 " << changedOutside << " 个\n";
            CHECK(changed > 0, "换一张神经帧图案变了");
            CHECK(changedOutside == 0, "变的像素只在板里面");
        }

        // ---- 6. 颗粒 ----
        {
            const auto on = draw({ { &grainCube, facingBody, true } }, 3);
            const auto off = draw({ { &offCube, facingBody, true } }, 3);
            int worst = 0;
            size_t over = 0, total = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb ref = pixelAt(off, x, y);
                    if (ref != kMagentaRgb) {
                        continue;
                    }
                    ++total;
                    const float factor = drone::dissolveGrain(0.5f, 0.5f, 1.0f, 0.0f, x, y, 3u, 1.0f);
                    const Rgb want{ codeOf(1.0 * factor), ref.g, codeOf(1.0 * factor) };
                    const Rgb p = pixelAt(on, x, y);
                    const int d = std::max({ std::abs(p.r - want.r), std::abs(p.g - want.g), std::abs(p.b - want.b) });
                    worst = std::max(worst, d);
                    over += d > 1 ? 1u : 0u;
                }
            }
            std::cout << "颗粒：立方体 " << total << " 个像素，对 CPU 最大的差 " << worst << " 个灰阶，超过 1 的 " << over << " 个\n";
            CHECK(total > 1000 && worst <= 1, "颗粒对 CPU 每个像素不超过 1 个灰阶");
        }

        std::filesystem::remove_all(dir);
        std::cout << (g_failures == 0 ? "[PASS] dissolve: " : "[FAIL] dissolve: ") << g_checks << " checks, " << g_failures
                  << " failures\n";
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "dissolve_test 出错：" << e.what() << '\n';
        return 2;
    }
}
