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
//  10. 模型自己的桨（12 月 15 日）：枢轴认的是往上爬到的那个节点、转角对解析的投影、对到电机、转向和反扭矩一致；
//      --no-props 不转；--no-model-props 和 C18 的做法逐字节相同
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
    static constexpr size_t kNoMesh = static_cast<size_t>(-1);
    size_t mesh = 0;                                   // kNoMesh：没有网格（比如桨的枢轴）
    std::array<float, 3> translation{ 0.0f, 0.0f, 0.0f };
    std::array<float, 4> rotation{ 0.0f, 0.0f, 0.0f, 1.0f };   // x y z w
    std::array<float, 3> scale{ 1.0f, 1.0f, 1.0f };
    std::string name;                                  // 空：不写名字
    std::vector<size_t> children;                      // 子节点的序号；不是任何节点的子节点的进场景的根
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

// 长方体，中心在 centre，三个方向的半边长，六个面各有各的法线
GlbMesh makeBox(const glm::vec3& centre, float halfX, float halfY, float halfZ) {
    GlbMesh mesh;
    const glm::vec3 x(1.0f, 0.0f, 0.0f), y(0.0f, 1.0f, 0.0f), z(0.0f, 0.0f, 1.0f);
    const glm::vec3 h(halfX, halfY, halfZ);
    const auto face = [&mesh, &h, centre](glm::vec3 n, glm::vec3 t, glm::vec3 b) {
        // n 是法线方向，t、b 是面内的两个方向（单位向量）；面的四个角 = 中心 + n·h_n ± t·h_t ± b·h_b
        const glm::vec3 hn = h * n, ht = h * t, hb = h * b;
        const glm::vec3 c = centre + hn;
        const std::array<glm::vec3, 4> corners{ c - ht - hb, c + ht - hb, c + ht + hb, c - ht + hb };
        const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3);
        for (size_t i = 0; i < 4; ++i) {
            for (int k = 0; k < 3; ++k) {
                mesh.positions.push_back(corners[i][k]);
                mesh.normals.push_back(n[k]);
            }
            mesh.tangents.insert(mesh.tangents.end(), { t.x, t.y, t.z, 1.0f });
            mesh.uvs.insert(mesh.uvs.end(), { 0.0f, 0.0f });
        }
        mesh.indices.insert(mesh.indices.end(), { base, base + 1, base + 2, base, base + 2, base + 3 });
    };
    face(x, -z, y);
    face(-x, z, y);
    face(y, x, -z);
    face(-y, x, z);
    face(z, x, y);
    face(-z, y, x);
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
    std::vector<bool> isChild(nodes.size(), false);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const GlbNode& node = nodes[i];
        std::string json = node.mesh == GlbNode::kNoMesh ? "{" : "{\"mesh\":" + std::to_string(node.mesh) + ",";
        json += "\"translation\":[" + num(node.translation[0]) + "," + num(node.translation[1]) + "," +
                num(node.translation[2]) + "],\"rotation\":[" + num(node.rotation[0]) + "," + num(node.rotation[1]) + "," +
                num(node.rotation[2]) + "," + num(node.rotation[3]) + "],\"scale\":[" + num(node.scale[0]) + "," +
                num(node.scale[1]) + "," + num(node.scale[2]) + "]";
        if (!node.name.empty()) {
            json += ",\"name\":\"" + node.name + "\"";
        }
        if (!node.children.empty()) {
            json += ",\"children\":[";
            for (size_t c = 0; c < node.children.size(); ++c) {
                json += (c == 0 ? "" : ",") + std::to_string(node.children[c]);
                isChild[node.children[c]] = true;
            }
            json += "]";
        }
        json += "}";
        nodeJson += (i == 0 ? "" : ",") + json;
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
        if (isChild[i]) {
            continue;
        }
        nodeList += (nodeList.empty() ? "" : ",") + std::to_string(i);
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
                // 镜面环境光（C22）：脏了就在渲染通道外面拷（不脏时是空的，没开销）
                scene.envUpload = [&in](vk::raii::CommandBuffer& cmd) { in.drone->recordEnvUpload(cmd); };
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
                                     const glm::dmat3& env1 = glm::dmat3(0.0),
                                     double metallicBoost = 0.0, double roughnessScale = 1.0,
                                     const light::SpecCube* env = nullptr) {
                GlbMesh quad = makeQuad(0.2f, 0.2f);
                quad.material = 0;
                Drone drone(device, drone::ModelOptions{ .path = writeGlb("lit.glb", buildGlb({ quad }, { material }, { GlbNode{} }, nullptr)),
                                                         .sizeMeters = 0.0 },
                            kNoProps, 2);
                drone.setMetalKnobs(static_cast<float>(metallicBoost), static_cast<float>(roughnessScale));
                if (env != nullptr) {
                    drone.setSpecularEnv(*env);
                }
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
                const glm::dvec3 want = drone::shade(drone::knobbed(surface, metallicBoost, roughnessScale), sunDir, sun, ambient, env1, env);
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
            // 现场的材质旋钮（12 月 16 日）：金属度加 0.6、粗糙度乘 0.4，GPU 和 CPU 的同一条式子对拍
            litCase("材质旋钮", diffuse, 20.0, glm::dmat3(0.0), 0.6, 0.4);
            // 镜面环境光（C22）：立方图整张填成同一种颜色（面上的边缘没有跨面的差别），金属的方板
            // 反射方向落到哪里都采到它；GPU 采的和 CPU 的同一条式子（面序由 lighting_test 钉）
            light::SpecCube envCube;
            for (int l = 0; l < light::SpecCube::kLevels; ++l) {
                const uint32_t size = light::SpecCube::levelSize(l);
                for (int face = 0; face < 6; ++face) {
                    for (uint32_t i = 0; i < size * size; ++i) {
                        envCube.levels[l][face][i] = glm::vec3(0.5f, 0.25f, 1.0f);
                    }
                }
            }
            litCase("镜面环境光", metal, 20.0, glm::dmat3(0.0), 0.0, 1.0, &envCube);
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

        // ---- 10. 模型自己的桨：枢轴、转角对解析的投影、对到电机、转向 ----
        {
            fillFrame(0, 0, 0);
            // 模型（glTF 的轴：+z 前、+x 左、+y 上）里两个枢轴：前左、前右，各带一根桨。桨是沿着模型的 z 的一根对称的细杆，
            // 长 0.8。和真模型一样有两处绕人的地方：桨的网格原点不在毂上（偏了 3 米），所以名字像桨的网格节点自己不能当枢轴，
            // 要往上爬到枢轴节点；缩放（0.02）挂在枢轴上面的根节点上，枢轴自己的坐标里的一切都是 50 倍大
            // （Inspire 2 的根节点上是 0.017，桨在枢轴的坐标里半径是 42、在模型里是 0.69）
            GlbMesh blade = makeBox(glm::vec3(-150.0f, 0.0f, 0.0f), 1.5f, 0.25f, 20.0f);
            GlbMesh body = makeCube(2.5f);
            const std::vector<GlbMaterial> materials{ coloured(1.0f, 0.0f, 0.0f), coloured(0.0f, 1.0f, 0.0f),
                                                      coloured(0.0f, 0.0f, 1.0f) };
            blade.material = 0;
            GlbMesh bladeRight = blade;
            bladeRight.material = 1;
            body.material = 2;
            std::vector<GlbNode> nodes(6);
            nodes[0].name = "root";
            nodes[0].mesh = GlbNode::kNoMesh;
            nodes[0].scale = { 0.02f, 0.02f, 0.02f };
            nodes[0].children = { 1, 3, 4 };
            nodes[1].name = "prop_front_left";           // 前左：模型的 +x（左）0.5、+z（前）0.5（根的坐标里是 25）
            nodes[1].mesh = GlbNode::kNoMesh;
            nodes[1].translation = { 25.0f, 0.0f, 25.0f };
            nodes[1].children = { 2 };
            nodes[2].name = "prop_blade_left";           // 名字像桨，可原点不在毂上
            nodes[2].mesh = 0;
            nodes[2].translation = { 150.0f, 0.0f, 0.0f };
            nodes[3].name = "body";
            nodes[3].mesh = 2;
            nodes[4].name = "prop_front_right";
            nodes[4].mesh = GlbNode::kNoMesh;
            nodes[4].translation = { -25.0f, 0.0f, 25.0f };
            nodes[4].children = { 5 };
            nodes[5].name = "blade_right";
            nodes[5].mesh = 1;
            nodes[5].translation = { 150.0f, 0.0f, 0.0f };
            const std::vector<uint8_t> glb = buildGlb({ blade, bladeRight, body }, materials, nodes, nullptr);
            const std::string path = writeGlb("props.glb", glb);
            // 桨开着、不给自己生成的桨叶（力臂和半径是 0）：转模型自己的桨，只建桨盘
            Drone drone(device, drone::ModelOptions{ .path = path, .sizeMeters = 0.0 }, drone::Propellers{}, 2);
            // (a) 认出的枢轴是那两个没有网格的节点，不是原点不在毂上的网格节点
            CHECK(drone.info().pivots.size() == 2, "认出两个枢轴");
            if (drone.info().pivots.size() == 2) {
                const drone::PivotInfo& left = drone.info().pivots[0];
                const drone::PivotInfo& right = drone.info().pivots[1];
                CHECK(left.name == "prop_front_left" && right.name == "prop_front_right", "枢轴是往上爬到的那两个节点");
                CHECK(left.motor == 3 && right.motor == 0, "前左的对到 3 号电机，前右的对到 0 号电机");
                CHECK(std::abs(left.position.x - 0.5) < 1e-5 && std::abs(left.position.y - 0.5) < 1e-5 &&
                          std::abs(right.position.y + 0.5) < 1e-5 && std::abs(left.position.z) < 1e-5,
                      "枢轴在机体里的位置：x 前、y 左");
                CHECK(std::abs(left.radius - 0.403f) < 0.01f, "半径取包围球的（0.403）");
                CHECK(left.tiltDeg < 0.01f, "转轴就是竖直轴");
            }
            // (b) 转角对解析的投影。机体在相机的前下方 0.6 米（桨盘是水平的）；相机是单位矩阵
            SceneInput in;
            in.drone = &drone;
            in.light = drone::Light{};
            in.bodyToWorld = bodyToBase(glm::dvec3(0.0, 0.6, 2.0));
            // 解析：机体里的一点 → 像素
            const auto project = [&in, k](const glm::dvec3& p) {
                const glm::dvec3 b = in.bodyToWorld * glm::dvec4(p, 1.0);
                return glm::dvec2(k.fx * b.x / b.z + k.cx, k.fy * b.y / b.z + k.cy);
            };
            // 杆的八个角转了 theta 以后的像素范围（左下、右上）
            const auto barBounds = [&project](const glm::dvec2& hub, double theta) {
                const double c = std::cos(theta), s = std::sin(theta);
                glm::dvec2 lo(1e30), hi(-1e30);
                for (int i = 0; i < 8; ++i) {
                    // 机体里（原点在毂上）：x 前后 ±0.4（杆长），y 左右 ±0.03（宽），z 上下 ±0.005（厚）
                    const glm::dvec3 corner((i & 1) ? 0.03 : -0.03, (i & 2) ? 0.005 : -0.005, (i & 4) ? 0.4 : -0.4);
                    // 绕机体 +z 转 theta：停着时杆沿着机体的 x
                    const glm::dvec3 turned(corner.z * c - corner.x * s, corner.z * s + corner.x * c, corner.y);
                    const glm::dvec2 uv = project(glm::dvec3(hub.x + turned.x, hub.y + turned.y, turned.z));
                    lo = glm::min(lo, uv);
                    hi = glm::max(hi, uv);
                }
                return std::make_pair(lo, hi);
            };
            // 一种颜色（r、g、b 各自的门槛）亮着的像素的范围和个数：像素中心的坐标
            struct Blob { double u0 = 1e30, v0 = 1e30, u1 = -1e30, v1 = -1e30; size_t count = 0; double vLeft = 0, vRight = 0; size_t nLeft = 0, nRight = 0; };
            const auto blob = [](const std::vector<uint8_t>& pixels, int which, double splitU) {
                Blob out;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const Rgb px = pixelAt(pixels, x, y);
                        const int on[3] = { px.r >= 250 && px.g <= 5 && px.b <= 5, px.g >= 250 && px.r <= 5 && px.b <= 5,
                                            px.b >= 250 && px.r <= 5 && px.g <= 5 };
                        if (!on[which]) {
                            continue;
                        }
                        const double u = x + 0.5, v = y + 0.5;
                        out.u0 = std::min(out.u0, u);
                        out.u1 = std::max(out.u1, u);
                        out.v0 = std::min(out.v0, v);
                        out.v1 = std::max(out.v1, v);
                        ++out.count;
                        if (u < splitU) {
                            out.vLeft += v;
                            ++out.nLeft;
                        } else {
                            out.vRight += v;
                            ++out.nRight;
                        }
                    }
                }
                return out;
            };
            const glm::dvec2 hubLeft = project(glm::dvec3(0.5, 0.5, 0.0));
            const glm::dvec2 hubRight = project(glm::dvec3(0.5, -0.5, 0.0));

            // 停着：两根杆都沿着机体的 x（对着相机的纵深）
            const auto [rest, restTimes] = draw(true, in);
            (void)restTimes;
            const Blob redRest = blob(rest, 0, hubLeft.x);
            const Blob greenRest = blob(rest, 1, hubRight.x);
            const Blob bodyRest = blob(rest, 2, 0.0);
            {
                const auto [lo, hi] = barBounds(glm::dvec2(0.5, 0.5), 0.0);
                CHECK(redRest.count > 100, "停着时左边的杆画出来了");
                CHECK(std::abs(redRest.u0 - lo.x) <= 1.0 && std::abs(redRest.v0 - lo.y) <= 1.0 &&
                          std::abs(redRest.u1 - hi.x) <= 1.0 && std::abs(redRest.v1 - hi.y) <= 1.0,
                      "停着时左边的杆的范围对解析的投影，1 个像素以内");
                std::cout << "停着（左杆）：像素 " << redRest.u0 << " " << redRest.v0 << " 到 " << redRest.u1 << " " << redRest.v1
                          << "；解析 " << lo.x << " " << lo.y << " 到 " << hi.x << " " << hi.y << "\n";
            }
            CHECK(greenRest.count > 100 && bodyRest.count > 50, "停着时右边的杆和机身都画出来了");

            // 转到 90 度。转速给 0.1（不到 0.15，桨盘不画，不掺进来），物理时钟一共走 π/2 ÷ 80 ÷ 0.1 秒；一拍最多走 0.1 秒，
            // 分两拍。3 号（前左）逆时针：杆从机体的 x 转到机体的 y（左），0 号（前右）顺时针：转到机体的 −y（右）。两根都横过来了
            SceneInput quarter = in;
            quarter.motors = { 0.1, 0.0, 0.0, 0.1 };
            quarter.flightT = 0.1;
            draw(false, quarter);
            quarter.flightT = (kPi / 2.0) / drone::kSpinRadPerSec / 0.1;
            const auto [turned, turnedTimes] = draw(false, quarter);
            (void)turnedTimes;
            const Blob red90 = blob(turned, 0, hubLeft.x);
            const Blob green90 = blob(turned, 1, hubRight.x);
            {
                const auto [lo, hi] = barBounds(glm::dvec2(0.5, 0.5), kPi / 2.0);
                std::cout << "90 度（左杆）：像素 " << red90.u0 << " " << red90.v0 << " 到 " << red90.u1 << " " << red90.v1
                          << "；解析 " << lo.x << " " << lo.y << " 到 " << hi.x << " " << hi.y << "\n";
                CHECK(red90.u1 - red90.u0 > 110.0 && red90.v1 - red90.v0 < 8.0, "转了 90 度，左边的杆横过来了");
                CHECK(std::abs(red90.u0 - lo.x) <= 1.0 && std::abs(red90.v0 - lo.y) <= 1.0 &&
                          std::abs(red90.u1 - hi.x) <= 1.0 && std::abs(red90.v1 - hi.y) <= 1.0,
                      "90 度时左边的杆的范围对解析的投影，1 个像素以内");
            }
            CHECK(green90.u1 - green90.u0 > 110.0, "转了 90 度，右边的杆也横过来了");
            CHECK(blob(turned, 2, 0.0).count == bodyRest.count, "机身没动");

            // 重新起飞（时钟倒退）归零，再转 45 度：从上往下看，逆时针的左杆是左远右近（画面里左边高），顺时针的右杆反过来
            const auto [again, againTimes] = draw(false, in);             // flightT = 0 < 上一次：归零
            (void)againTimes;
            CHECK(again == rest, "时钟倒退以后转角归零，画面和停着时逐字节相同");
            SceneInput eighth = in;
            eighth.motors = { 0.1, 0.0, 0.0, 0.1 };
            eighth.flightT = (kPi / 4.0) / drone::kSpinRadPerSec / 0.1;
            const auto [diagonal, diagonalTimes] = draw(false, eighth);
            (void)diagonalTimes;
            const Blob red45 = blob(diagonal, 0, hubLeft.x);
            const Blob green45 = blob(diagonal, 1, hubRight.x);
            CHECK(red45.nLeft > 20 && red45.nRight > 20 && green45.nLeft > 20 && green45.nRight > 20, "45 度时杆的两半都在画面里");
            if (red45.nLeft > 0 && red45.nRight > 0 && green45.nLeft > 0 && green45.nRight > 0) {
                const double redTilt = red45.vRight / static_cast<double>(red45.nRight) - red45.vLeft / static_cast<double>(red45.nLeft);
                const double greenTilt = green45.vRight / static_cast<double>(green45.nRight) - green45.vLeft / static_cast<double>(green45.nLeft);
                std::cout << "45 度：左杆右半比左半低 " << redTilt << " 个像素，右杆右半比左半低 " << greenTilt << " 个像素\n";
                CHECK(redTilt > 5.0, "逆时针的电机（3 号）：杆从上往下看往逆时针转（左远右近）");
                CHECK(greenTilt < -5.0, "顺时针的电机（0 号）：杆从上往下看往顺时针转（左近右远）");
            }
            // 转角的积分：正负、取余
            {
                const std::array<double, 4> a = drone::advancePropAngle({ 0.0, 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0, 1.0 }, 0.02);
                CHECK(std::abs(a[0] + 1.6) < 1e-12 && std::abs(a[1] - 1.6) < 1e-12 && std::abs(a[2] + 1.6) < 1e-12 && std::abs(a[3] - 1.6) < 1e-12,
                      "满转速 0.02 秒转 1.6 个弧度；0、2 号（顺时针）是负的");
                const std::array<double, 4> half = drone::advancePropAngle(a, { 0.5, 0.5, 0.5, 0.5 }, 0.02);
                CHECK(std::abs(half[0] + 2.4) < 1e-12 && std::abs(half[3] - 2.4) < 1e-12, "转速乘在转角上");
                const std::array<double, 4> b = drone::advancePropAngle(a, { 1.0, 1.0, 1.0, 1.0 }, 100.0);
                for (double angle : b) {
                    CHECK(angle > -kPi && angle <= kPi, "转角对 2π 取余");
                }
                CHECK(drone::motorAt(glm::dvec3(0.3, 0.1, 0.0)) == 3 && drone::motorAt(glm::dvec3(0.3, -0.1, 0.0)) == 0 &&
                          drone::motorAt(glm::dvec3(-0.3, 0.1, 0.0)) == 2 && drone::motorAt(glm::dvec3(-0.3, -0.1, 0.0)) == 1,
                      "位置对电机：前左 3、前右 0、后左 2、后右 1");
            }

            // (b2) 桨盘在枢轴上、桨的上面：开着灯画一次，电机的转速 1。桨盘是灰的、半透明的，量灰像素（三个通道差不多）
            // 的中心和个数，对针孔投影的圆盘（半径取包围球的 0.403）。缩放挂在枢轴上面时它也在桨的上面，不在半空里：
            // 12 月 15 日真模型上量出来四片盘飘在飞机上方 0.6 到 1.7 米，是枢轴坐标里的高度没有换成模型的坐标
            SceneInput discInput = in;
            discInput.light = drone::defaultLight(glm::dmat4(1.0));
            discInput.motors = { 1.0, 0.0, 0.0, 1.0 };
            discInput.flightT = 0.2;
            const auto [withDisc, withDiscTimes] = draw(false, discInput);
            (void)withDiscTimes;
            const auto greyBlob = [&withDisc, k](double splitU) {
                Blob out;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const Rgb px = pixelAt(withDisc, x, y);
                        const int high = std::max({ px.r, px.g, px.b }), low = std::min({ px.r, px.g, px.b });
                        if (high < 10 || high > 80 || high - low > 8) {
                            continue;
                        }
                        const double u = x + 0.5, v = y + 0.5;
                        if ((splitU < k.cx) != (u < k.cx)) {
                            continue;                 // 只看毂所在的半边
                        }
                        out.u0 = std::min(out.u0, u);
                        out.v0 = std::min(out.v0, v);
                        ++out.nLeft;
                        out.vLeft += u;
                        out.vRight += v;
                    }
                }
                return out;
            };
            for (const glm::dvec2& hub : { hubLeft, hubRight }) {
                const Blob grey = greyBlob(hub.x);
                const glm::dvec3 hubBase = in.bodyToWorld * glm::dvec4(hub.x == hubLeft.x ? glm::dvec3(0.5, 0.5, 0.0) : glm::dvec3(0.5, -0.5, 0.0), 1.0);
                const double distance = glm::length(hubBase);
                const double area = kPi * 0.403 * 0.403 * k.fx * k.fy / (hubBase.z * hubBase.z) * (std::abs(hubBase.y) / distance);
                const glm::dvec2 centre(grey.vLeft / static_cast<double>(grey.nLeft), grey.vRight / static_cast<double>(grey.nLeft));
                std::cout << "桨盘：灰像素 " << grey.nLeft << " 个，解析的圆盘 " << area << " 个像素（去掉桨叶盖住的部分以前）；中心 (" << centre.x
                          << ", " << centre.y << ")，毂的投影 (" << hub.x << ", " << hub.y << ")\n";
                CHECK(grey.nLeft > 0, "桨盘画出来了");
                CHECK(std::abs(centre.x - hub.x) <= 4.0 && std::abs(centre.y - hub.y) <= 4.0, "桨盘的中心在毂上，4 个像素以内");
                CHECK(grey.nLeft > 0.45 * area && grey.nLeft < 1.05 * area, "桨盘的大小对解析的圆盘（桨叶盖住一成上下）");
            }

            // (c) --no-props：桨不转。时钟走了、电机转着，画面和停着时一样
            Drone still(device, drone::ModelOptions{ .path = path, .sizeMeters = 0.0 }, drone::Propellers{ .enabled = false }, 2);
            CHECK(still.info().pivots.size() == 2, "--no-props 时枢轴照样认得出（只是不转）");
            SceneInput off;
            off.drone = &still;
            off.light = drone::Light{};
            off.bodyToWorld = in.bodyToWorld;
            draw(true, off);
            SceneInput offMoving = off;
            offMoving.motors = { 1.0, 1.0, 1.0, 1.0 };
            offMoving.flightT = 0.05;
            const auto [offPixels, offTimes] = draw(false, offMoving);
            (void)offTimes;
            const auto [offRest, offRestTimes] = draw(true, SceneInput{});   // 重新传一帧黑的上去了
            (void)offRestTimes;
            const auto [offRestPixels, offRestTimes2] = draw(false, off);
            (void)offRestTimes2;
            CHECK(offPixels == offRestPixels, "--no-props：电机的转速和时钟都不影响画面");

            // (d) --no-model-props：回到 C18 的做法，画面和“模型里没有桨”的一样（自己画的桨叶和桨盘）
            std::vector<GlbNode> plain = nodes;
            plain[1].name = "hub_left";
            plain[2].name = "part_left";
            plain[4].name = "hub_right";
            plain[5].name = "part_right";
            const std::string plainPath = writeGlb("plain.glb", buildGlb({ blade, bladeRight, body }, materials, plain, nullptr));
            const drone::Propellers props{ .enabled = true, .armDistance = 0.3, .radius = 0.2 };
            Drone offModel(device, drone::ModelOptions{ .path = path, .sizeMeters = 0.0, .modelProps = false }, props, 2);
            Drone noNames(device, drone::ModelOptions{ .path = plainPath, .sizeMeters = 0.0 }, props, 2);
            CHECK(offModel.info().pivots.empty() && noNames.info().pivots.empty(), "--no-model-props 和名字里没有桨的：都认不出枢轴");
            SceneInput a;
            a.drone = &offModel;
            a.light = drone::Light{};
            a.bodyToWorld = in.bodyToWorld;
            SceneInput bInput = a;
            bInput.drone = &noNames;
            draw(true, a);
            const auto [aRest, aRestTimes] = draw(false, a);
            (void)aRestTimes;
            draw(true, bInput);
            const auto [bRest, bRestTimes] = draw(false, bInput);
            (void)bRestTimes;
            CHECK(aRest == bRest, "--no-model-props 停着的画面和模型里没有桨的逐字节相同");
            SceneInput aMoving = a;
            aMoving.motors = { 0.7, 0.7, 0.7, 0.7 };
            aMoving.flightT = 0.03;
            SceneInput bMoving = bInput;
            bMoving.motors = aMoving.motors;
            bMoving.flightT = aMoving.flightT;
            const auto [aMoved, aMovedTimes] = draw(false, aMoving);
            (void)aMovedTimes;
            const auto [bMoved, bMovedTimes] = draw(false, bMoving);
            (void)bMovedTimes;
            CHECK(aMoved == bMoved && aMoved != aRest, "转起来（自己画的桨叶）也逐字节相同，而且和停着时不一样");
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
