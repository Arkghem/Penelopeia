// drone_test：无人机的网格管线（C18）的逐像素测试。离屏，要显卡，走真的 Composer::draw（场景通道加合成）加读回。
//
// 模型是测试自己拼的 GLB（在内存里，不依赖外面的资产），相机是单位矩阵（基准就是相机的坐标），内参是 lake 的，
// 目标图 832x464（绘制矩形就是整张图），米和 u 一样长：
//   1. 立方体，全自发光：轮廓和解析的投影逐像素比（光线和长方体求交）。一个像素的中心和四个角的射线结论都一样的，
//      画出来的必须一致；结论不一样的在边上，不算
//   2. 两个立方体，近的先画、远的后画：重叠处的像素是近的那个的颜色（深度测试）
//   3. 一块正对相机的方板，贴一张 2x2 的棋盘格：四个格子的中心（也就是贴图的四个纹素的中心）的颜色对得上，
//      方位也对（画面左上白、右上黑、左下黑、右下白）
//   4. 方板，没有贴图，已知的反照率、金属度、粗糙度，已知的灯光（含一阶的环境光，C19）：中心那一个像素和 CPU 的
//      drone::shade 差不到 2 个灰阶。三种（漫反射的、金属的、带一阶环境光的），后两种转了一个角度，法线跟着变
//   5. 带着场景通道时背景还是原来的颜色：立方体以外的像素和不开场景时差不到 1 个灰阶（16 位浮点来回一趟）
//   6. 桨叶和桨盘：电机停着时桨叶画得出来，转起来时多出一圈桨盘
//   7. 模型怎么摆到机体上：按尺寸缩放、围着包围盒的中心、z 向上的换到 y 向上
//   8. CPU 的 drone::shade 对手算的式子
//   9. 时间戳（运行时支持时）：多了 kSceneEnd，场景和合成各有时间
//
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <stb_image_write.h>

#include "RHI/O5MInstance.h"
#include "camera/Reproject.h"
#include "flight/ChaseCamera.h"
#include "render/Composer.h"
#include "render/Drone.h"
#include "render/GpuTimer.h"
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
constexpr double kPi = 3.14159265358979323846;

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

// ---------------------------------------------------------------- 最小的 GLB 构造器（小端；Apple Silicon 和 x86 都是）

struct GlbMaterial {
    std::array<float, 4> baseColorFactor{ 1.0f, 1.0f, 1.0f, 1.0f };
    float metallicFactor = 0.0f;
    float roughnessFactor = 1.0f;
    std::array<float, 3> emissiveFactor{ 0.0f, 0.0f, 0.0f };
    bool textured = false;          // 基色用第 0 张贴图（2x2 的棋盘格）
};

struct GlbMesh {
    std::vector<float> positions;   // 每个顶点 3 个
    std::vector<float> normals;     // 3 个
    std::vector<float> tangents;    // 4 个，第四个是副切线的正负号
    std::vector<float> uvs;         // 2 个
    std::vector<uint32_t> indices;
    size_t material = 0;
};

struct GlbNode {
    size_t mesh = 0;
    std::array<float, 3> translation{ 0.0f, 0.0f, 0.0f };
};

void putU32(std::vector<uint8_t>& out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFF));
    }
}

// 一块四边形：法线朝外，T × B = N，顶点从外面看逆时针。uv 是四个角各自的
void addQuad(GlbMesh& mesh, const glm::vec3& centre, const glm::vec3& t, const glm::vec3& b, const glm::vec3& n,
             float half, const std::array<glm::vec2, 4>& uv) {
    const std::array<glm::vec3, 4> corners{
        centre - half * t - half * b, centre + half * t - half * b, centre + half * t + half * b, centre - half * t + half * b,
    };
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3);
    for (size_t i = 0; i < 4; ++i) {
        for (int c = 0; c < 3; ++c) {
            mesh.positions.push_back(corners[i][c]);
            mesh.normals.push_back(n[c]);
        }
        mesh.tangents.insert(mesh.tangents.end(), { t.x, t.y, t.z, 1.0f });
        mesh.uvs.insert(mesh.uvs.end(), { uv[i].x, uv[i].y });
    }
    mesh.indices.insert(mesh.indices.end(), { base, base + 1, base + 2, base, base + 2, base + 3 });
}

const std::array<glm::vec2, 4> kZeroUv{ glm::vec2(0.0f), glm::vec2(0.0f), glm::vec2(0.0f), glm::vec2(0.0f) };

// 立方体，中心在 centre，半边长 half，六个面各有各的法线
GlbMesh makeCube(float half, const glm::vec3& centre = glm::vec3(0.0f)) {
    GlbMesh mesh;
    const glm::vec3 x(1.0f, 0.0f, 0.0f), y(0.0f, 1.0f, 0.0f), z(0.0f, 0.0f, 1.0f);
    addQuad(mesh, centre + half * x, -z, y, x, half, kZeroUv);
    addQuad(mesh, centre - half * x, z, y, -x, half, kZeroUv);
    addQuad(mesh, centre + half * y, x, -z, y, half, kZeroUv);
    addQuad(mesh, centre - half * y, x, z, -y, half, kZeroUv);
    addQuad(mesh, centre + half * z, x, y, z, half, kZeroUv);
    addQuad(mesh, centre - half * z, y, x, -z, half, kZeroUv);
    return mesh;
}

// 一块正对 −z 的矩形板（模型是 glTF 的轴：+z 前、+x 左、+y 上），x 方向半边长 halfX、y 方向 halfY。
// 相机在 −z 那一边看它时，模型的 +x 在画面的左边、+y 在画面的上边。uv（0, 0）放在画面的左上角，和贴图的左上角对应
GlbMesh makeQuad(float halfX, float halfY, const glm::vec2& centre = glm::vec2(0.0f)) {
    GlbMesh mesh;
    // 角的顺序：模型的 (−x, −y)、(−x, +y)、(+x, +y)、(+x, −y)，也就是画面的右下、右上、左上、左下
    const glm::vec2 cornerUv[4]{ glm::vec2(1.0f, 1.0f), glm::vec2(1.0f, 0.0f), glm::vec2(0.0f, 0.0f), glm::vec2(0.0f, 1.0f) };
    const glm::vec2 corners[4]{ centre + glm::vec2(-halfX, -halfY), centre + glm::vec2(-halfX, halfY),
                                centre + glm::vec2(halfX, halfY), centre + glm::vec2(halfX, -halfY) };
    for (int i = 0; i < 4; ++i) {
        mesh.positions.insert(mesh.positions.end(), { corners[i].x, corners[i].y, 0.0f });
        mesh.normals.insert(mesh.normals.end(), { 0.0f, 0.0f, -1.0f });
        mesh.tangents.insert(mesh.tangents.end(), { 0.0f, 1.0f, 0.0f, 1.0f });
        mesh.uvs.insert(mesh.uvs.end(), { cornerUv[i].x, cornerUv[i].y });
    }
    mesh.indices = { 0, 1, 2, 0, 2, 3 };
    return mesh;
}

std::string num(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof buffer, "%.9g", value);
    return buffer;
}

// 拼成一个 GLB：每个网格五个 bufferView（位置、法线、切线、uv、索引），最后一张图（给了的话）
std::vector<uint8_t> buildGlb(const std::vector<GlbMesh>& meshes, const std::vector<GlbMaterial>& materials,
                              const std::vector<GlbNode>& nodes, const std::vector<uint8_t>* png) {
    std::vector<uint8_t> bin;
    std::string views;
    std::string accessors;
    int viewCount = 0;
    const auto addView = [&](const void* data, size_t bytes) {
        while (bin.size() % 4 != 0) {
            bin.push_back(0);
        }
        const size_t offset = bin.size();
        bin.insert(bin.end(), static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + bytes);
        views += (viewCount == 0 ? "" : ",") + std::string("{\"buffer\":0,\"byteOffset\":") + std::to_string(offset) +
                 ",\"byteLength\":" + std::to_string(bytes) + "}";
        return viewCount++;
    };
    const auto addAccessor = [&](int view, int componentType, const char* type, size_t count, const float* minMax) {
        accessors += (accessors.empty() ? "" : ",") + std::string("{\"bufferView\":") + std::to_string(view) +
                     ",\"componentType\":" + std::to_string(componentType) + ",\"count\":" + std::to_string(count) +
                     ",\"type\":\"" + type + "\"";
        if (minMax != nullptr) {
            accessors += ",\"min\":[" + num(minMax[0]) + "," + num(minMax[1]) + "," + num(minMax[2]) + "]," +
                         "\"max\":[" + num(minMax[3]) + "," + num(minMax[4]) + "," + num(minMax[5]) + "]";
        }
        accessors += "}";
    };

    std::string meshJson;
    for (size_t m = 0; m < meshes.size(); ++m) {
        const GlbMesh& mesh = meshes[m];
        const size_t vertexCount = mesh.positions.size() / 3;
        float bounds[6] = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f };
        for (size_t v = 0; v < vertexCount; ++v) {
            for (int c = 0; c < 3; ++c) {
                bounds[c] = std::min(bounds[c], mesh.positions[v * 3 + static_cast<size_t>(c)]);
                bounds[3 + c] = std::max(bounds[3 + c], mesh.positions[v * 3 + static_cast<size_t>(c)]);
            }
        }
        const int positionView = addView(mesh.positions.data(), mesh.positions.size() * 4);
        const int normalView = addView(mesh.normals.data(), mesh.normals.size() * 4);
        const int tangentView = addView(mesh.tangents.data(), mesh.tangents.size() * 4);
        const int uvView = addView(mesh.uvs.data(), mesh.uvs.size() * 4);
        const int indexView = addView(mesh.indices.data(), mesh.indices.size() * 4);
        addAccessor(positionView, 5126, "VEC3", vertexCount, bounds);
        addAccessor(normalView, 5126, "VEC3", vertexCount, nullptr);
        addAccessor(tangentView, 5126, "VEC4", vertexCount, nullptr);
        addAccessor(uvView, 5126, "VEC2", vertexCount, nullptr);
        addAccessor(indexView, 5125, "SCALAR", mesh.indices.size(), nullptr);
        meshJson += (m == 0 ? "" : ",") + std::string("{\"primitives\":[{\"attributes\":{\"POSITION\":") +
                    std::to_string(5 * m) + ",\"NORMAL\":" + std::to_string(5 * m + 1) + ",\"TANGENT\":" +
                    std::to_string(5 * m + 2) + ",\"TEXCOORD_0\":" + std::to_string(5 * m + 3) + "},\"indices\":" +
                    std::to_string(5 * m + 4) + ",\"material\":" + std::to_string(mesh.material) + "}]}";
    }

    std::string materialJson;
    bool anyTextured = false;
    for (size_t i = 0; i < materials.size(); ++i) {
        const GlbMaterial& material = materials[i];
        anyTextured = anyTextured || material.textured;
        materialJson += (i == 0 ? "" : ",") + std::string("{\"pbrMetallicRoughness\":{\"baseColorFactor\":[") +
                        num(material.baseColorFactor[0]) + "," + num(material.baseColorFactor[1]) + "," +
                        num(material.baseColorFactor[2]) + "," + num(material.baseColorFactor[3]) + "],\"metallicFactor\":" +
                        num(material.metallicFactor) + ",\"roughnessFactor\":" + num(material.roughnessFactor);
        if (material.textured) {
            materialJson += ",\"baseColorTexture\":{\"index\":0}";
        }
        materialJson += "},\"emissiveFactor\":[" + num(material.emissiveFactor[0]) + "," + num(material.emissiveFactor[1]) +
                        "," + num(material.emissiveFactor[2]) + "]}";
    }

    std::string nodeJson;
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodeJson += (i == 0 ? "" : ",") + std::string("{\"mesh\":") + std::to_string(nodes[i].mesh) + ",\"translation\":[" +
                    num(nodes[i].translation[0]) + "," + num(nodes[i].translation[1]) + "," + num(nodes[i].translation[2]) + "]}";
    }

    std::string imagesJson;
    if (anyTextured) {
        if (png == nullptr || png->empty()) {
            throw std::invalid_argument("buildGlb：材质要贴图，没有给图的字节");
        }
        const int imageView = addView(png->data(), png->size());
        imagesJson = ",\"textures\":[{\"source\":0}],\"images\":[{\"bufferView\":" + std::to_string(imageView) +
                     ",\"mimeType\":\"image/png\"}]";
    }
    while (bin.size() % 4 != 0) {
        bin.push_back(0);
    }

    std::string nodeList;
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodeList += (i == 0 ? "" : ",") + std::to_string(i);
    }
    const std::string document =
        "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + nodeList + "]}],\"nodes\":[" + nodeJson +
        "],\"meshes\":[" + meshJson + "],\"materials\":[" + materialJson + "]" + imagesJson + ",\"accessors\":[" + accessors +
        "],\"bufferViews\":[" + views + "],\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}]}";

    std::vector<uint8_t> glb;
    const size_t jsonPadded = (document.size() + 3) & ~size_t(3);
    putU32(glb, 0x46546C67);                        // 'glTF'
    putU32(glb, 2);
    putU32(glb, static_cast<uint32_t>(12 + 8 + jsonPadded + 8 + bin.size()));
    putU32(glb, static_cast<uint32_t>(jsonPadded));
    putU32(glb, 0x4E4F534A);                        // 'JSON'
    glb.insert(glb.end(), document.begin(), document.end());
    glb.insert(glb.end(), jsonPadded - document.size(), ' ');
    putU32(glb, static_cast<uint32_t>(bin.size()));
    putU32(glb, 0x004E4942);                        // 'BIN\0'
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

// 2x2 的棋盘格，PNG：第一行白、黑，第二行黑、白
std::vector<uint8_t> checkerPng(void) {
    const uint8_t pixels[16] = { 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255 };
    std::vector<uint8_t> png;
    const auto sink = [](void* context, void* data, int size) {
        auto& out = *static_cast<std::vector<uint8_t>*>(context);
        out.insert(out.end(), static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + size);
    };
    if (stbi_write_png_to_func(sink, &png, 2, 2, 4, pixels, 8) == 0) {
        throw std::runtime_error("写不出棋盘格的 PNG");
    }
    return png;
}

// 机身（x 前、y 左、z 上）→ 基准（相机的坐标）的旋转，和 flight::toEngineDir 同一个换法
glm::dmat4 bodyToBase(const glm::dvec3& position, double yawDeg = 0.0) {
    glm::dmat3 axes(1.0);
    axes[0] = flight::toEngineDir(glm::dvec3(1.0, 0.0, 0.0));
    axes[1] = flight::toEngineDir(glm::dvec3(0.0, 1.0, 0.0));
    axes[2] = flight::toEngineDir(glm::dvec3(0.0, 0.0, 1.0));
    glm::dmat4 out(glm::dmat3(glm::rotate(glm::dmat4(1.0), glm::radians(yawDeg), glm::dvec3(0.0, 1.0, 0.0))) * axes);
    out[3] = glm::dvec4(position, 1.0);
    return out;
}

// 从原点沿 direction 的射线碰不碰得到长方体 [lo, hi]
bool hitsBox(const glm::dvec3& direction, const glm::dvec3& lo, const glm::dvec3& hi) {
    double tMin = 0.0;
    double tMax = 1e30;
    for (int c = 0; c < 3; ++c) {
        if (std::abs(direction[c]) < 1e-12) {
            if (lo[c] > 0.0 || hi[c] < 0.0) {
                return false;
            }
            continue;
        }
        const double t1 = lo[c] / direction[c];
        const double t2 = hi[c] / direction[c];
        tMin = std::max(tMin, std::min(t1, t2));
        tMax = std::min(tMax, std::max(t1, t2));
    }
    return tMax >= tMin;
}

glm::dvec3 rayAt(const cam::Intrinsics& k, double u, double v) {
    return glm::dvec3((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0);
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

int codeOf(double linear) {
    return static_cast<int>(std::lround(std::clamp(drone::linearToSrgb(std::max(linear, 0.0)), 0.0, 1.0) * 255.0));
}

} // namespace

int main() {
    try {
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_drone_test",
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

        const cam::Intrinsics k = cam::kLakeIntrinsics;
        const vk::Extent2D kTarget{ kWidth, kHeight };
        TextureRing ring(device, kWidth, kHeight);
        Composer composer(device, vk::Format::eB8G8R8A8Srgb, ring.setLayout());
        OffscreenTarget target(device, kTarget, vk::Format::eB8G8R8A8Srgb, 2);
        SceneTarget sceneTargets(device, kTarget, ring.sampler(), 2);

        const GpuTimer::Support support = GpuTimer::probe(device.getPhysicalDevice(), device.getQueueFamilyIndex());
        std::unique_ptr<GpuTimer> timer;
        if (support.supported) {
            timer = std::make_unique<GpuTimer>(device.getDevice(), support, 2);
        }
        std::cout << "GPU 时间戳：" << (timer ? "支持" : "这个运行时不支持，第 9 项跳过") << '\n';

        // 神经帧：一种纯色
        VideoFrame frame;
        auto fillFrame = [&frame, &ring](uint8_t r, uint8_t g, uint8_t b) {
            frame.rgba.assign(ring.stagingBytes(), 0);
            for (uint32_t y = 0; y < kHeight; ++y) {
                uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
                for (uint32_t x = 0; x < kWidth; ++x) {
                    row[x * 4 + 0] = r;
                    row[x * 4 + 1] = g;
                    row[x * 4 + 2] = b;
                    row[x * 4 + 3] = 255;
                }
            }
        };

        struct SceneInput {
            Drone* drone = nullptr;          // 空：不开场景通道
            glm::dmat4 bodyToWorld{ 1.0 };
            drone::Light light = drone::defaultLight(glm::dmat4(1.0));
            std::array<double, 4> motors{ 0.0, 0.0, 0.0, 0.0 };
            double flightT = 0.0;
        };

        uint32_t drawCounter = 0;
        size_t texSlot = 0;
        // 画一拍并读回。相机是单位矩阵（基准就是相机的坐标）
        const auto draw = [&](bool upload, const SceneInput& in) {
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
            const Composer::Scene* sceneArg = nullptr;
            if (in.drone != nullptr) {
                in.drone->setFrame(slot, glm::dmat4(1.0), k, kWidth, kHeight, in.light);
                scene.targets = &sceneTargets;
                scene.frameSlot = slot;
                scene.record = [&in, slot](vk::raii::CommandBuffer& cmd) {
                    in.drone->record(cmd, slot, in.bodyToWorld, 1.0, in.motors, in.flightT);
                };
                sceneArg = &scene;
            }
            const Composer::Timing timing{ timer.get(), slot };
            const Composer::Readback readback = target.readback();
            composer.draw(ring, texSlot, upload, target.target(slot), Composer::Overlay{}, f.command, &f.fence,
                          nullptr, nullptr, &readback, timer ? &timing : nullptr, nullptr, sceneArg);
            waitFence(device.getDevice(), *f.fence);
            std::optional<GpuTimer::Times> times;
            if (timer) {
                times = timer->readBack(slot);
            }
            return std::make_pair(target.readPixels(), times);
        };

        // 临时目录放拼好的 GLB，名字用纳秒的时刻，两次运行不撞
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("penelopeia_drone_test_" + std::to_string(
                                      std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        if (!std::filesystem::create_directories(dir)) {
            throw std::runtime_error("建不了临时目录 " + dir);
        }
        const auto writeGlb = [&](const char* name, const std::vector<uint8_t>& glb) {
            const std::string path = dir + "/" + name;
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
            if (!file) {
                throw std::runtime_error("写不了 " + path);
            }
            return path;
        };

        const drone::Propellers kNoProps{ .enabled = false, .armDistance = 0.0, .radius = 0.0 };
        const GlbMaterial kEmissive = [] {
            GlbMaterial m;
            m.baseColorFactor = { 0.0f, 0.0f, 0.0f, 1.0f };
            m.roughnessFactor = 1.0f;
            m.emissiveFactor = { 1.0f, 1.0f, 1.0f };
            return m;
        }();
        auto coloured = [kEmissive](float r, float g, float b) {
            GlbMaterial m = kEmissive;
            m.emissiveFactor = { r, g, b };
            return m;
        };

        // ---- 1. 轮廓对解析的投影 ----
        {
            fillFrame(0, 0, 0);
            GlbMesh cube = makeCube(0.15f);
            cube.material = 0;
            Drone drone(device, drone::ModelOptions{ .path = writeGlb("cube.glb", buildGlb({ cube }, { kEmissive }, { GlbNode{} }, nullptr)),
                                                     .sizeMeters = 0.0 },
                        kNoProps, 2);
            CHECK(drone.info().triangles == 12, "立方体是 12 个三角形");
            CHECK(drone.info().parts == 1 && drone.info().materials == 1, "一个节点、一个材质");
            SceneInput in;
            in.drone = &drone;
            in.light = drone::Light{};          // 全自发光的材质：没有灯光，颜色才是精确的
            in.bodyToWorld = bodyToBase(glm::dvec3(0.15, 0.05, 2.0));
            const auto [plain, plainTimes] = draw(true, SceneInput{});
            (void)plain;
            const auto [pixels, times] = draw(false, in);
            size_t covered = 0;
            size_t compared = 0;
            size_t mismatches = 0;
            size_t centreHits = 0;
            size_t centreMisses = 0;      // 像素中心的射线碰得到长方体、却没画出来的像素
            const glm::dvec3 lo(0.0, -0.10, 1.85), hi(0.30, 0.20, 2.15);
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const double u = x + 0.5, v = y + 0.5;
                    const bool centre = hitsBox(rayAt(k, u, v), lo, hi);
                    bool agree = true;
                    for (const double du : { -0.5, 0.5 }) {
                        for (const double dv : { -0.5, 0.5 }) {
                            agree = agree && hitsBox(rayAt(k, u + du, v + dv), lo, hi) == centre;
                        }
                    }
                    const bool drawn = pixelAt(pixels, x, y).r >= 250;
                    covered += drawn ? 1 : 0;
                    centreHits += centre ? 1 : 0;
                    centreMisses += centre && !drawn ? 1 : 0;
                    if (agree) {
                        ++compared;
                        mismatches += drawn != centre ? 1 : 0;
                    }
                }
            }
            std::cout << "轮廓：画出来 " << covered << " 个像素，像素中心的射线碰得到长方体的 " << centreHits
                      << " 个（碰得到却没画的 " << centreMisses << " 个），结论确定的像素 " << compared << " 个，其中不对的 "
                      << mismatches << " 个\n";
            CHECK(compared > 5000, "结论确定的像素够多");
            CHECK(mismatches == 0, "结论确定的像素个个对得上");
            // 光栅化按像素的中心判定在不在三角形里，所以“中心的射线碰得到”和“画了”只在边上差几个像素
            CHECK(centreMisses <= 30 && covered - centreHits + centreMisses <= 30,
                  "画出来的像素数和中心的射线碰得到长方体的像素数差不到 30");
            // 近处的那个面大：边长 0.3 在 1.85 远处
            const double nearSide = k.fx * 0.3 / 1.85;
            CHECK(static_cast<double>(covered) > nearSide * (k.fy * 0.3 / 2.15) * 0.97,
                  "覆盖的面积不小于远处的那个面（边长 0.3 在 2.15 远处）");
            // 立方体以外是黑的
            CHECK(pixelAt(pixels, 10, 10).r == 0 && pixelAt(pixels, kWidth - 10, kHeight - 10).r == 0, "立方体以外是黑的");
            if (timer) {
                CHECK(times.has_value() && times->sceneMs().has_value(), "开着场景：多了场景通道的标记");
                CHECK(times.has_value() && times->compositeMs().has_value() && !plainTimes->sceneMs().has_value(),
                      "不开场景没有场景通道的标记");
            }
        }

        // ---- 2. 近的挡远的 ----
        {
            GlbMesh nearCube = makeCube(0.15f);
            GlbMesh farCube = makeCube(0.15f);
            farCube.material = 1;
            // 节点先近后远。模型的 +z 是机身的前方，离相机远
            const std::vector<GlbNode> nodes{ GlbNode{ .mesh = 0, .translation = { 0.0f, 0.0f, -0.5f } },
                                              GlbNode{ .mesh = 1, .translation = { 0.0f, 0.0f, 0.5f } } };
            Drone drone(device, drone::ModelOptions{ .path = writeGlb("two.glb", buildGlb({ nearCube, farCube }, { coloured(1.0f, 0.0f, 0.0f), coloured(0.0f, 1.0f, 0.0f) }, nodes, nullptr)),
                                                     .sizeMeters = 0.0 },
                        kNoProps, 2);
            SceneInput in;
            in.drone = &drone;
            in.light = drone::Light{};
            in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.0, 2.5));
            const auto [pixels, times] = draw(false, in);
            (void)times;
            const Rgb centre = pixelAt(pixels, kWidth / 2, kHeight / 2);
            CHECK(centre.r == 255 && centre.g == 0 && centre.b == 0, "重叠的地方是近的那个（红），不是后画的远的那个（绿）");
            const uint32_t cx = static_cast<uint32_t>(k.cx);
            // 近的立方体在画面上半边长 31 个像素、远的 21 个：26 个像素处只有近的那个，40 个像素处两个都没有
            CHECK(pixelAt(pixels, cx + 26, kHeight / 2).r >= 250, "近的立方体自己的边上也是红的");
            CHECK(pixelAt(pixels, cx + 40, kHeight / 2).r <= 5, "两个立方体以外是黑的");
            std::cout << "近挡远：中心 (" << centre.r << ", " << centre.g << ", " << centre.b << ")\n";
        }

        // ---- 3. 棋盘格贴图 ----
        {
            // 板的大小和位置取得让贴图的纹素中心（离板心四分之一边长，在 2 远处）正好落在像素的中心上：
            // 两个纹素中心隔着 41 个像素，板心在像素的角上（内参的主点不在像素的中心上，板要挪一点）。
            // 硬件的双线性插值权重只有 8 位，离纹素中心差半个像素时暗格会多混进一点白
            const double halfX = 82.0 / k.fx, halfY = 82.0 / k.fy;
            const glm::dvec2 centre(2.0 * (416.0 - k.cx) / k.fx, 2.0 * (232.0 - k.cy) / k.fy);   // 基准的坐标
            GlbMesh quad = makeQuad(float(halfX), float(halfY), glm::vec2(-centre.x, -centre.y));   // 模型的 x、y 和基准的反号
            GlbMaterial material;
            material.textured = true;
            material.roughnessFactor = 1.0f;
            const std::vector<uint8_t> png = checkerPng();
            CHECK(png.size() > 40, "棋盘格的 PNG 拼出来了");
            const std::vector<uint8_t> glb = buildGlb({ quad }, { material }, { GlbNode{} }, &png);
            Drone drone(device, drone::ModelOptions{ .path = writeGlb("quad.glb", glb), .sizeMeters = 0.0 }, kNoProps, 2);
            CHECK(drone.info().textures == 1, "读进了一张贴图");
            SceneInput in;
            in.drone = &drone;
            in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.0, 2.0));
            const auto [pixels, times] = draw(false, in);
            (void)times;
            // 贴图的纹素的中心在基准的 (±0.1, ±0.1, 2)：画面左上、右上、左下、右下
            const Rgb tl = pixelAt(pixels, 395, 211), tr = pixelAt(pixels, 436, 211);
            const Rgb bl = pixelAt(pixels, 395, 252), br = pixelAt(pixels, 436, 252);
            std::cout << "棋盘格：左上 (" << tl.r << ", " << tl.g << ", " << tl.b << ")，右上 (" << tr.r << ", " << tr.g
                      << ", " << tr.b << ")，左下 (" << bl.r << ", " << bl.g << ", " << bl.b << ")，右下 (" << br.r << ", " << br.g
                      << ", " << br.b << ")\n";
            // 每个采样点各自算：像素中心的射线打到方板上，换回模型的坐标和 uv（u 向右、v 向下，左上角是 0），
            // 2x2 的贴图按双线性取（纹素的中心在 0.25 和 0.75，白的是 1、黑的是 0，已经在线性里），再照 CPU 的算法着色
            const auto expectedAt = [&](uint32_t px, uint32_t py) {
                const glm::dvec3 ray = rayAt(k, px + 0.5, py + 0.5);
                const glm::dvec3 point = (2.0 / ray.z) * ray;
                const double u = (halfX - (point.x - centre.x)) / (2.0 * halfX);
                const double v = (halfY - (point.y - centre.y)) / (2.0 * halfY);
                const auto texel = [](double s, double t) {
                    const int column = s < 0.5 ? 0 : 1, row = t < 0.5 ? 0 : 1;
                    return column == row ? 1.0 : 0.0;       // 左上、右下白，右上、左下黑
                };
                const double fu = std::clamp((u - 0.25) / 0.5, 0.0, 1.0), fv = std::clamp((v - 0.25) / 0.5, 0.0, 1.0);
                const double albedo = (1.0 - fv) * ((1.0 - fu) * texel(u, v) + fu * texel(u + 0.5, v)) +
                                      fv * ((1.0 - fu) * texel(u, v + 0.5) + fu * texel(u + 0.5, v + 0.5));
                drone::Surface surface;
                surface.albedo = glm::dvec3(albedo);
                surface.normal = glm::dvec3(0.0, 0.0, -1.0);
                surface.view = -point;
                surface.roughness = 1.0;
                const drone::Light& light = in.light;
                const glm::dvec3 want = drone::shade(surface, glm::dvec3(light.toSun), glm::dvec3(light.sun), glm::dvec3(light.ambient));
                return Rgb{ codeOf(want.x), codeOf(want.y), codeOf(want.z) };
            };
            const uint32_t pxLeft = 395, pxRight = 436, pyTop = 211, pyBottom = 252;
            const Rgb wantTl = expectedAt(pxLeft, pyTop), wantTr = expectedAt(pxRight, pyTop);
            const Rgb wantBl = expectedAt(pxLeft, pyBottom), wantBr = expectedAt(pxRight, pyBottom);
            std::cout << "棋盘格（CPU）：左上 (" << wantTl.r << ", " << wantTl.g << ", " << wantTl.b << ")，右上 ("
                      << wantTr.r << ", " << wantTr.g << ", " << wantTr.b << ")，左下 (" << wantBl.r << ", " << wantBl.g
                      << ", " << wantBl.b << ")，右下 (" << wantBr.r << ", " << wantBr.g << ", " << wantBr.b << ")\n";
            const auto nearCodes = [](const Rgb& got, const Rgb& want) {
                return std::abs(got.r - want.r) <= 2 && std::abs(got.g - want.g) <= 2 && std::abs(got.b - want.b) <= 2;
            };
            CHECK(wantTl.r > 200 && wantTr.r < 40 && wantBl.r < 60 && wantBr.r > 200, "CPU 的期望本身是左上白、右上黑、左下黑、右下白");
            CHECK(nearCodes(tl, wantTl) && nearCodes(tr, wantTr) && nearCodes(bl, wantBl) && nearCodes(br, wantBr),
                  "四个纹素的中心，GPU 和 CPU（含双线性）差不到 2 个灰阶：贴图铺对了地方，方位也对");
            CHECK(pixelAt(pixels, 10, 10).r <= 5, "板以外是黑的");
        }

        // ---- 4. 对 CPU 的 Cook-Torrance ----
        {
            const glm::dvec3 sunDir = glm::normalize(glm::dvec3(0.3, -0.5, -0.8));
            const glm::dvec3 sun(2.4, 2.3, 2.2), ambient(0.20, 0.22, 0.25);
            // env1 是环境光的一阶项（C19）：列是基准里的轴、行是颜色；默认是 0，就是常数的环境光
            const auto litCase = [&](const char* name, const GlbMaterial& material, double yawDeg,
                                     const glm::dmat3& env1 = glm::dmat3(0.0)) {
                GlbMesh quad = makeQuad(0.2f, 0.2f);
                quad.material = 0;
                Drone drone(device, drone::ModelOptions{ .path = writeGlb("lit.glb", buildGlb({ quad }, { material }, { GlbNode{} }, nullptr)),
                                                         .sizeMeters = 0.0 },
                            kNoProps, 2);
                SceneInput in;
                in.drone = &drone;
                in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.0, 2.0), yawDeg);
                in.light.toSun = glm::vec3(sunDir);
                in.light.sun = glm::vec3(sun);
                in.light.ambient = glm::vec3(ambient);
                in.light.env1 = glm::mat3(env1);
                const auto [pixels, times] = draw(false, in);
                (void)times;
                // 中心的像素：像素中心的射线打到方板上，法线、视线、灯光照 CPU 的算法算。方板的法线在模型里是 −z，
                // 在机体里是 −x（前方是 +x），再换到基准里
                const uint32_t cx = kWidth / 2, cy = kHeight / 2;
                const glm::dvec3 ray = rayAt(k, cx + 0.5, cy + 0.5);
                const glm::dmat4 bodyToWorld = in.bodyToWorld;
                const glm::dvec3 normal = glm::normalize(glm::dmat3(bodyToWorld) * glm::dvec3(-1.0, 0.0, 0.0));
                // 射线和方板所在的平面相交：平面过机体的位置、法线是 normal
                const glm::dvec3 centre = glm::dvec3(bodyToWorld[3]);
                const double t = glm::dot(centre, normal) / glm::dot(ray, normal);
                const glm::dvec3 point = t * ray;
                drone::Surface surface;
                surface.albedo = glm::dvec3(material.baseColorFactor[0], material.baseColorFactor[1], material.baseColorFactor[2]);
                surface.normal = normal;
                surface.view = -point;
                surface.metallic = material.metallicFactor;
                surface.roughness = material.roughnessFactor;
                surface.emissive = glm::dvec3(material.emissiveFactor[0], material.emissiveFactor[1], material.emissiveFactor[2]);
                const glm::dvec3 want = drone::shade(surface, sunDir, sun, ambient, env1);
                const Rgb px = pixelAt(pixels, cx, cy);
                // 读回来的是 sRGB 的码值，换回线性再比
                const glm::dvec3 gotLinear(drone::srgbToLinear(px.r / 255.0), drone::srgbToLinear(px.g / 255.0),
                                           drone::srgbToLinear(px.b / 255.0));
                const glm::ivec3 wantCodes(codeOf(want.x), codeOf(want.y), codeOf(want.z));
                std::cout << name << "：GPU (" << px.r << ", " << px.g << ", " << px.b << ")，CPU (" << wantCodes.x << ", "
                          << wantCodes.y << ", " << wantCodes.z << ")；线性 GPU (" << gotLinear.x << ", " << gotLinear.y << ", "
                          << gotLinear.z << ")，CPU (" << want.x << ", " << want.y << ", " << want.z << ")\n";
                CHECK(std::abs(px.r - wantCodes.x) <= 2 && std::abs(px.g - wantCodes.y) <= 2 && std::abs(px.b - wantCodes.z) <= 2,
                      "中心的像素和 CPU 的 Cook-Torrance 差不到 2 个灰阶");
                // 线性亮度对得上（同一件事的另一种写法）
                CHECK(glm::length(gotLinear - want) < 0.02, "线性的亮度差不到 0.02");
            };
            GlbMaterial diffuse;
            diffuse.baseColorFactor = { 0.8f, 0.3f, 0.1f, 1.0f };
            diffuse.roughnessFactor = 0.5f;
            diffuse.emissiveFactor = { 0.05f, 0.02f, 0.0f };
            litCase("漫反射", diffuse, 0.0);
            GlbMaterial metal;
            metal.baseColorFactor = { 0.9f, 0.7f, 0.3f, 1.0f };
            metal.metallicFactor = 1.0f;
            metal.roughnessFactor = 0.25f;
            litCase("金属", metal, 20.0);
            // 一阶的环境光：法线朝着 +x 和 +z 的斜率都是正的，环境光比常数的大
            glm::dmat3 env1(0.0);
            env1[0] = glm::dvec3(0.10, 0.05, 0.00);
            env1[1] = glm::dvec3(-0.08, -0.04, -0.02);
            env1[2] = glm::dvec3(0.02, 0.04, 0.06);
            litCase("一阶的环境光", diffuse, 20.0, env1);
        }

        // ---- 5. 背景还是原来的颜色 ----
        {
            fillFrame(90, 140, 200);
            GlbMesh cube = makeCube(0.1f);
            Drone drone(device, drone::ModelOptions{ .path = writeGlb("small.glb", buildGlb({ cube }, { kEmissive }, { GlbNode{} }, nullptr)),
                                                     .sizeMeters = 0.0 },
                        kNoProps, 2);
            SceneInput in;
            in.drone = &drone;
            in.light = drone::Light{};
            in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.0, 2.0));
            const auto [plain, plainTimes] = draw(true, SceneInput{});
            const auto [pixels, times] = draw(false, in);
            (void)plainTimes;
            (void)times;
            int maxDiff = 0;
            size_t over = 0;
            for (uint32_t y = 0; y < 60; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const Rgb a = pixelAt(plain, x, y), b = pixelAt(pixels, x, y);
                    const int diff = std::max({ std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b) });
                    maxDiff = std::max(maxDiff, diff);
                    over += diff > 1 ? 1 : 0;
                }
            }
            std::cout << "背景：最上面 60 行开不开场景的差最多 " << maxDiff << " 个灰阶，超过 1 的像素 " << over << " 个\n";
            CHECK(over == 0, "立方体够不着的地方，背景的颜色和不开场景时差不到 1 个灰阶");
            CHECK(pixelAt(plain, 100, 20).b == 200 && pixelAt(pixels, 100, 20).b >= 199, "背景是原来的那种颜色");
        }

        // ---- 6. 桨叶和桨盘 ----
        {
            fillFrame(0, 0, 0);
            GlbMesh cube = makeCube(0.05f);
            drone::Propellers props{ .enabled = true, .armDistance = 0.1, .radius = 0.1 };
            Drone drone(device, drone::ModelOptions{ .path = writeGlb("body.glb", buildGlb({ cube }, { kEmissive }, { GlbNode{} }, nullptr)),
                                                     .sizeMeters = 0.0 },
                        props, 2);
            CHECK(drone.info().triangles == 12, "读进来的模型是立方体");
            // 机体在相机的前下方 0.6 米，和追尾相机一样：桨盘是水平的，平视时看不见
            SceneInput still;
            still.drone = &drone;
            still.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.6, 2.0));
            const auto [stillPixels, stillTimes] = draw(true, still);     // 先把黑的一帧传上去
            (void)stillTimes;
            SceneInput spinning = still;
            spinning.motors = { 1.0, 1.0, 1.0, 1.0 };
            spinning.flightT = 0.05;                                       // 桨叶转了 4 个弧度
            const auto [spun, spunTimes] = draw(false, spinning);
            (void)spunTimes;
            size_t stillLit = 0, spunLit = 0, discOnly = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const int a = pixelAt(stillPixels, x, y).r;
                    const int b = pixelAt(spun, x, y).r;
                    stillLit += a > 20 ? 1 : 0;
                    spunLit += b > 20 ? 1 : 0;
                    discOnly += b > 20 && a <= 20 ? 1 : 0;
                }
            }
            std::cout << "桨：停着亮的像素 " << stillLit << "，转起来 " << spunLit << "，多出来的 " << discOnly << "\n";
            CHECK(discOnly > 300, "转起来多出一圈桨盘");
            CHECK(spunLit > stillLit, "转起来亮的像素更多");
        }

        // ---- 7. 模型怎么摆到机体上 ----
        {
            GlbMesh cube = makeCube(0.3f, glm::vec3(1.0f, 0.0f, 0.0f));      // 边长 0.6，中心偏在 +x 一米
            Drone fitted(device, drone::ModelOptions{ .path = writeGlb("fit.glb", buildGlb({ cube }, { kEmissive }, { GlbNode{} }, nullptr)),
                                                      .sizeMeters = 0.3 },
                         kNoProps, 2);
            CHECK(std::abs(fitted.info().scale - 0.5f) < 1e-6f, "按尺寸缩放：0.6 缩到 0.3，比例 0.5");
            CHECK(std::abs(fitted.info().sizeMeters.x - 0.3f) < 1e-5f && std::abs(fitted.info().sizeMeters.z - 0.3f) < 1e-5f,
                  "机体里的前后和左右都是 0.3 米");
            SceneInput in;
            in.drone = &fitted;
            in.light = drone::Light{};
            in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.0, 2.0));
            const auto [pixels, times] = draw(false, in);
            (void)times;
            // 包围盒的中心挪到了原点：立方体现在以画面正中为中心，半边长 0.15
            size_t covered = 0;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    covered += pixelAt(pixels, x, y).r >= 250 ? 1 : 0;
                }
            }
            const double side = k.fx * 0.3 / 2.0;
            CHECK(std::abs(static_cast<double>(covered) - side * side) < 0.15 * side * side, "缩放以后立方体占的面积对得上");
            const glm::dvec3 centreRay = rayAt(k, k.cx, k.cy);
            CHECK(hitsBox(centreRay, glm::dvec3(-0.15, -0.15, 1.85), glm::dvec3(0.15, 0.15, 2.15)), "中心盖住了光轴");
        }

        // ---- 8. CPU 的着色对手算的式子 ----
        {
            drone::Surface white;
            white.albedo = glm::dvec3(1.0);
            white.normal = glm::dvec3(0.0, 0.0, 1.0);
            white.view = glm::dvec3(0.0, 0.0, 1.0);
            white.roughness = 1.0;
            const glm::dvec3 lit = drone::shade(white, glm::dvec3(0.0, 0.0, 1.0), glm::dvec3(1.0), glm::dvec3(0.0));
            // 法线和视线、光线都同向：H = N，VdotH = 1，F = 0.04；D(NdotH = 1, α = 1) = 1/π；G ≈ 1。
            // 漫反射 (1 − 0.04)/π，高光 0.04·(1/π)/4
            const double want = 0.96 / kPi + 0.04 / kPi / 4.0;
            // 遮蔽项在正反射方向上是 1/(1 + 2·5×10⁻⁵)，高光那一项差百万分之几
            CHECK(std::abs(lit.x - want) < 1e-6 && std::abs(lit.y - want) < 1e-6, "正对着光的白的漫反射面");
            // 背光：只剩环境光和自发光
            drone::Surface back = white;
            back.ao = 0.5;
            back.emissive = glm::dvec3(0.1);
            const glm::dvec3 dark = drone::shade(back, glm::dvec3(0.0, 0.0, -1.0), glm::dvec3(5.0), glm::dvec3(0.4, 0.4, 0.4));
            CHECK(std::abs(dark.x - (0.2 + 0.1)) < 1e-12, "背光：反照率·环境光·遮蔽 + 自发光");
            CHECK(std::abs(drone::srgbToLinear(drone::linearToSrgb(0.3)) - 0.3) < 1e-12, "sRGB 的来回");
            CHECK(std::abs(drone::linearToSrgb(1.0) - 1.0) < 1e-12 && drone::linearToSrgb(0.0) == 0.0, "sRGB 的两头");
        }

        std::filesystem::remove_all(dir);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] 异常：" << e.what() << "\n";
        return 2;
    }

    if (g_failures == 0) {
        std::printf("[PASS] drone: %d checks\n", g_checks);
    } else {
        std::fprintf(stderr, "[FAIL] drone: %d of %d checks failed\n", g_failures, g_checks);
    }
    return g_failures == 0 ? 0 : 1;
}
