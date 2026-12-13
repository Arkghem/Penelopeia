#include "render/Foreground.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {

// 四个 vec4 的相机，加三个 vec4 的信标，一共 128 字节：规范保证每个设备都有的 push constant 的下限。
struct CameraPush {
    glm::vec4 r0{ 1.0f, 0.0f, 0.0f, 0.0f };   // 世界 → 相机的旋转的三行，第四个数是平移
    glm::vec4 r1{ 0.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 r2{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 k{ 1.0f, 1.0f, 0.0f, 0.0f };     // fx fy cx cy，绘制区域的像素单位
    glm::vec4 view{ 1.0f, 1.0f, 0.0f, 0.0f };  // 绘制区域的宽、高、近平面（u）
};
struct BeaconPush {
    glm::vec4 beacon{ 0.0f };                     // x y z 位置，w 不透明度
    glm::vec4 shape{ 6.0f, 0.35f, 0.5f, 0.0f };   // 高度、底面的半宽、亮带的亮度
    glm::vec4 color{ 1.0f, 0.72f, 0.25f, 0.0f };  // 线性的 RGB
};
constexpr uint32_t kBeaconOffset = sizeof(CameraPush);
static_assert(sizeof(CameraPush) + sizeof(BeaconPush) == 128);
static_assert(sizeof(BeaconPush) == 48);

// 模型坐标 → 像素，和 fg::project 同一条。让 w = z：
//   NDC 的 x = 2u/宽 − 1，u = fx·x/z + cx，所以 clip 的 x = 2·(fx·x + cx·z)/宽 − z。
// 深度是线性的 (z − 近平面)/z，单调就够：只在信标之间比远近。
// y 向下，和 Vulkan 的 NDC 一致，不用翻。着色和 fg::shade 相同，常量改一处要改另一处。
const char* kVert = R"GLSL(
#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec3 vToCamera;
layout(location = 2) out float vHeight;
layout(push_constant) uniform Push {
    vec4 r0; vec4 r1; vec4 r2; vec4 k; vec4 view;
    vec4 beacon; vec4 shape; vec4 color;
} pc;
void main() {
    float a = pc.shape.y;   // 底面的半宽
    float h = pc.shape.x;   // 高
    // 模型坐标的 y 从底往顶长，世界里 y 向下，所以柱子往 −y 长
    vec3 world = pc.beacon.xyz + vec3(inPosition.x * a, -inPosition.y * h, inPosition.z * a);
    vec3 cam = vec3(dot(pc.r0.xyz, world) + pc.r0.w,
                    dot(pc.r1.xyz, world) + pc.r1.w,
                    dot(pc.r2.xyz, world) + pc.r2.w);
    // 法线按逆缩放换（x、z 除以 a，y 除以 h，y 再翻回来），模型坐标的轴和世界坐标对齐
    vNormal = normalize(vec3(inNormal.x / a, -inNormal.y / h, inNormal.z / a));
    // 相机在世界坐标里的位置：C = −Rᵀ·t
    vec3 t = vec3(pc.r0.w, pc.r1.w, pc.r2.w);
    vec3 camPos = -vec3(dot(vec3(pc.r0.x, pc.r1.x, pc.r2.x), t),
                        dot(vec3(pc.r0.y, pc.r1.y, pc.r2.y), t),
                        dot(vec3(pc.r0.z, pc.r1.z, pc.r2.z), t));
    vToCamera = camPos - world;
    vHeight = inPosition.y;
    float px = pc.k.x * cam.x + pc.k.z * cam.z;
    float py = pc.k.y * cam.y + pc.k.w * cam.z;
    gl_Position = vec4(2.0 * px / pc.view.x - cam.z, 2.0 * py / pc.view.y - cam.z,
                       cam.z - pc.view.z, cam.z);
}
)GLSL";

const char* kFrag = R"GLSL(
#version 450
layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec3 vToCamera;
layout(location = 2) in float vHeight;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform Push {
    vec4 r0; vec4 r1; vec4 r2; vec4 k; vec4 view;
    vec4 beacon; vec4 shape; vec4 color;
} pc;
void main() {
    vec3 n = normalize(vNormal);
    vec3 toCam = normalize(vToCamera);
    // 光从左上方、偏玩家起步时的背后照过来（y 向下），和 fg::light 相同
    vec3 light = normalize(vec3(-0.3, -0.45, -0.84));
    float diffuse = max(dot(n, light), 0.0);
    float rim = pow(1.0 - max(dot(n, toCam), 0.0), 3.0);
    vec3 body = pc.color.rgb * (0.25 + 0.75 * diffuse) + pc.color.rgb * 0.15 * rim;
    // 顶部一圈亮带，随时间呼吸
    float band = smoothstep(0.80, 0.86, vHeight) * (1.0 - smoothstep(0.94, 1.0, vHeight));
    outColor = vec4(mix(body, pc.color.rgb * (1.2 + 1.6 * pc.shape.z), band), pc.beacon.w);
}
)GLSL";

} // namespace

namespace fg {

std::optional<glm::dvec3> project(const Camera& camera, const glm::dvec3& world, uint32_t width, uint32_t height) {
    // c2w 的 3×3 把相机的方向换到世界里，世界 → 相机是它的转置
    const glm::dmat3 worldToCamera = glm::transpose(glm::dmat3(camera.c2w));
    const glm::dvec3 cam = worldToCamera * (world - glm::dvec3(camera.c2w[3]));
    if (!(cam.z > kNear)) {
        return std::nullopt;
    }
    const cam::Intrinsics k = cam::scaledTo(camera.intrinsics, width, height);
    return glm::dvec3(k.fx * cam.x / cam.z + k.cx, k.fy * cam.y / cam.z + k.cy, cam.z);
}

std::array<glm::dvec3, 8> corners(const Beacon& beacon) {
    const double a = beacon.halfWidth;
    const double s = a * kTopScale;
    const glm::dvec3 p = beacon.position;
    return {
        p + glm::dvec3(-a, 0.0, -a), p + glm::dvec3(a, 0.0, -a), p + glm::dvec3(a, 0.0, a), p + glm::dvec3(-a, 0.0, a),
        p + glm::dvec3(-s, -beacon.height, -s), p + glm::dvec3(s, -beacon.height, -s),
        p + glm::dvec3(s, -beacon.height, s), p + glm::dvec3(-s, -beacon.height, s),
    };
}

glm::vec3 light(void) {
    return glm::normalize(glm::vec3(-0.3f, -0.45f, -0.84f));
}

namespace {
float smoothstep(float low, float high, float x) {
    const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
} // namespace

glm::vec3 shade(const glm::vec3& color, const glm::vec3& normal, const glm::vec3& toCamera,
                double height, float glow) {
    const glm::vec3 n = glm::normalize(normal);
    const glm::vec3 v = glm::normalize(toCamera);
    const float diffuse = std::max(glm::dot(n, light()), 0.0f);
    const float rim = std::pow(1.0f - std::max(glm::dot(n, v), 0.0f), 3.0f);
    const glm::vec3 body = color * (0.25f + 0.75f * diffuse) + color * 0.15f * rim;
    const float h = static_cast<float>(height);
    const float band = smoothstep(0.80f, 0.86f, h) * (1.0f - smoothstep(0.94f, 1.0f, h));
    return glm::mix(body, color * (1.2f + 1.6f * glow), band);
}

} // namespace fg

// 一根上细下粗的柱子：四个侧面加一个顶面，10 个三角形、30 个顶点。每个面的法线是常量，顶点各归各的面。
// a-b-c-d 绕一圈。outward 只用来认方向：从柱子的轴指向这个面的外侧。绕反了就掉过来，让 (b − a) × (c − a)
// 和法线同向，也就是从外面看去顶点是逆时针的（右手系，y 向下）。
std::vector<Foreground::Vertex> Foreground::makePylon() {
    const glm::dvec3 b0(-1.0, 0.0, -1.0), b1(1.0, 0.0, -1.0), b2(1.0, 0.0, 1.0), b3(-1.0, 0.0, 1.0);
    const double s = fg::kTopScale;
    const glm::dvec3 t0(-s, 1.0, -s), t1(s, 1.0, -s), t2(s, 1.0, s), t3(-s, 1.0, s);
    std::vector<Vertex> out;
    out.reserve(30);
    const auto quad = [&out](glm::dvec3 a, glm::dvec3 b, glm::dvec3 c, glm::dvec3 d, const glm::dvec3& outward) {
        glm::dvec3 n = glm::cross(b - a, c - a);
        if (glm::dot(n, outward) < 0.0) {
            std::swap(b, d);
            n = -n;
        }
        const glm::vec3 nf = glm::vec3(glm::normalize(n));
        for (const glm::dvec3& v : { a, b, c, a, c, d }) {
            out.push_back(Vertex{ glm::vec3(v), nf });
        }
    };
    quad(b0, b1, t1, t0, glm::dvec3(0.0, 0.0, -1.0));
    quad(b1, b2, t2, t1, glm::dvec3(1.0, 0.0, 0.0));
    quad(b2, b3, t3, t2, glm::dvec3(0.0, 0.0, 1.0));
    quad(b3, b0, t0, t3, glm::dvec3(-1.0, 0.0, 0.0));
    quad(t0, t1, t2, t3, glm::dvec3(0.0, 1.0, 0.0));     // 模型坐标里 +y 是上
    return out;
}

Foreground::Foreground(O5MDevice& device, vk::Format targetFormat)
    : m_vs("penelopeia_foreground.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_foreground.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_pipeline(device, [&] {
          const uint32_t maxPush = device.getPhysicalDevice().getProperties().limits.maxPushConstantsSize;
          if (maxPush < 128) {
              throw std::runtime_error("Foreground：设备的 push constant 只有 " + std::to_string(maxPush) +
                                       " 字节，信标的着色器要 128");
          }
          O5MPipelineSpec spec;
          spec.colorFormats = { targetFormat };
          spec.colorBlends = { ColorBlend::Alpha };
          spec.depthStencilFormat = fg::kDepthFormat;
          spec.depthTestEnable = true;
          spec.depthWriteEnable = true;
          spec.depthCompareOp = vk::CompareOp::eLess;
          spec.vertexBindings = { vk::VertexInputBindingDescription(
              0, sizeof(Vertex), vk::VertexInputRate::eVertex) };
          spec.vertexAttributes = {
              vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, position)),
              vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, normal)),
          };
          // 剔除背面。模型是按“从外面看逆时针”排的顶点（右手系，y 向下）。Vulkan 按帧缓冲坐标（y 向下）里的
          // 面积定正反，帧缓冲里 y 是反的，所以从外面看是逆时针的那个是 VK_FRONT_FACE_CLOCKWISE。12 月 13 日在
          // MoltenVK 上两个都试过：设成 COUNTER_CLOCKWISE 以后画出来的是背面，foreground_test 的第 2 项
          // （从上面看得见顶面）拦住了它。
          spec.cullMode = vk::CullModeFlagBits::eBack;
          spec.frontFace = vk::FrontFace::eClockwise;
          spec.pushConstants = { vk::PushConstantRange(
              vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, 128) };
          return spec;
      }()) {
    m_vs.setData(const_cast<char*>(kVert), std::strlen(kVert) + 1);
    m_fs.setData(const_cast<char*>(kFrag), std::strlen(kFrag) + 1);
    m_vs.load();
    m_fs.load();
    m_pipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());

    const std::vector<Vertex> mesh = makePylon();
    const vk::DeviceSize bytes = mesh.size() * sizeof(Vertex);
    m_vertices = device.createBuffer(bytes, vk::BufferUsageFlagBits::eVertexBuffer,
                                     vk::MemoryPropertyFlagBits::eHostVisible |
                                     vk::MemoryPropertyFlagBits::eHostCoherent);
    void* mapped = m_vertices.second.mapMemory(0, bytes);
    std::memcpy(mapped, mesh.data(), static_cast<size_t>(bytes));
    m_vertices.second.unmapMemory();
    m_vertexCount = static_cast<uint32_t>(mesh.size());
}

void Foreground::record(vk::raii::CommandBuffer& cmd, const fg::Camera& camera, const vk::Rect2D& rect,
                        const std::vector<fg::Beacon>& beacons) {
    if (rect.extent.width == 0 || rect.extent.height == 0 || beacons.empty()) {
        return;
    }
    // 世界 → 相机：c2w 的旋转的转置，平移是 −(它乘相机的位置)。着色器里是“每一行点乘世界坐标”：
    // 世界 → 相机的第 i 行，就是 c2w 的旋转的第 i 列（GLM 按列存，[i] 取的是列）
    const glm::dmat3 c2wRotation(camera.c2w);
    const glm::dmat3 worldToCamera = glm::transpose(c2wRotation);
    const glm::dvec3 c(camera.c2w[3]);
    const glm::dvec3 t = -worldToCamera * c;
    const cam::Intrinsics k = cam::scaledTo(camera.intrinsics, rect.extent.width, rect.extent.height);
    const CameraPush cameraPush{
        glm::vec4(glm::vec3(c2wRotation[0]), static_cast<float>(t.x)),
        glm::vec4(glm::vec3(c2wRotation[1]), static_cast<float>(t.y)),
        glm::vec4(glm::vec3(c2wRotation[2]), static_cast<float>(t.z)),
        glm::vec4(static_cast<float>(k.fx), static_cast<float>(k.fy), static_cast<float>(k.cx), static_cast<float>(k.cy)),
        glm::vec4(static_cast<float>(rect.extent.width), static_cast<float>(rect.extent.height),
                  static_cast<float>(fg::kNear), 0.0f),
    };
    // 由远及近：半透明的信标要远的先画，近的盖在远的上面
    std::vector<fg::Beacon> sorted = beacons;
    std::sort(sorted.begin(), sorted.end(), [&c](const fg::Beacon& a, const fg::Beacon& b) {
        return glm::dot(a.position - c, a.position - c) > glm::dot(b.position - c, b.position - c);
    });

    const vk::ShaderStageFlags stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
    const std::array<vk::Buffer, 1> buffers{ *m_vertices.first };
    const std::array<vk::DeviceSize, 1> offsets{ 0 };
    m_pipeline.bindPipeline(cmd);
    cmd.bindVertexBuffers(0, buffers, offsets);
    m_pipeline.pushConstant(cmd, stages, cameraPush, 0);
    for (const fg::Beacon& b : sorted) {
        if (!(b.alpha > 0.0f)) {
            continue;
        }
        const BeaconPush push{
            glm::vec4(static_cast<float>(b.position.x), static_cast<float>(b.position.y), static_cast<float>(b.position.z), b.alpha),
            glm::vec4(static_cast<float>(b.height), static_cast<float>(b.halfWidth), b.glow, 0.0f),
            glm::vec4(b.color, 0.0f),
        };
        m_pipeline.pushConstant(cmd, stages, push, kBeaconOffset);
        cmd.draw(m_vertexCount, 1, 0, 0);
    }
}
