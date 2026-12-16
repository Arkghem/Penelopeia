#include "render/Composer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "RenderGraph/O5MRendergraph.h"
#include "render/WarpTarget.h"

namespace {

// 全屏三角形：3 个顶点盖住整个视口，不要顶点缓冲。
// Vulkan 里 NDC 的 (-1, -1) 在视口左上角，正对应纹理的 uv = (0, 0)。
const char* kFullscreenVert = R"GLSL(
#version 450
layout(location = 0) out vec2 vUV;
void main() {
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    vUV = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// 神经纹理和后台缓冲都是 sRGB 格式：采样解码、写出编码，画面原样通过。
// alpha 固定写 1：采样的可能是重投影的中间图，它的 alpha 是有效位，不是透明度（见 WarpTarget.h）。
const char* kFullscreenFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uFrame;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vec4(texture(uFrame, vUV).rgb, 1.0);
}
)GLSL";

// 重投影（数学见 camera/Reproject.h）：输出像素 → 玩家相机里的射线 → 帧相机里的射线 → 取自神经帧的位置。
// 视口就是保持宽高比的那个矩形，vUV 是矩形里的位置，乘上神经帧的宽高就是帧坐标系里的像素，那里像素中心在
// +0.5，所以连续坐标 u 对应的纹理坐标是 u/宽（不是 (u − 0.5)/宽）。
// params.x > 0 时，越出源图边界的像素做切向 4 点柔化并平滑暗淡进深色雾（边缘雾化），替代刺眼硬拉伸；
// params.x == 0 时原样 CLAMP_TO_EDGE（给 warp_test 和 --warp-edge clamp 对照用）。alpha 始终写有效位 inside。
const char* kWarpFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uFrame;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform WarpPush {
    vec4 c0;     // 旋转的三列：把玩家相机里的射线换到帧相机里
    vec4 c1;
    vec4 c2;
    vec4 k;      // fx fy cx cy，神经帧的像素单位；像素中心在 +0.5
    vec4 size;   // 神经帧的宽、高
    vec4 params; // x: edgeFadePx（0 = 硬拉伸，>0 = 边缘雾化的过渡宽）
} pc;
void main() {
    vec2 p = vUV * pc.size.xy;
    vec3 ray = vec3((p - pc.k.zw) / pc.k.xy, 1.0);
    vec3 inFrame = mat3(pc.c0.xyz, pc.c1.xyz, pc.c2.xyz) * ray;
    // 射线落在帧相机的背后时没有来源：给它一个画面外面的坐标
    bool front = inFrame.z > 0.0;
    vec2 src = front ? pc.k.xy * inFrame.xy / inFrame.z + pc.k.zw : vec2(-1.0);
    vec2 uv = src / pc.size.xy;
    vec3 color = texture(uFrame, uv).rgb;
    float inside = step(0.0, src.x) * step(src.x, pc.size.x) * step(0.0, src.y) * step(src.y, pc.size.y);
    if (pc.params.x > 0.0 && inside < 0.5) {
        vec2 over = max(max(-src, src - pc.size.xy), vec2(0.0));
        float outDist = front ? length(over) : pc.params.x * 2.5;
        vec2 halfTexel = vec2(0.5) / pc.size.xy;
        vec2 clampedUv = clamp(uv, halfTexel, vec2(1.0) - halfTexel);
        float spread = min(outDist * 0.25 + 3.0, 18.0);
        vec2 stepUv = vec2(spread) / pc.size.xy;
        vec3 soft = 0.25 * (
            texture(uFrame, clamp(clampedUv + vec2(0.0,  stepUv.y), halfTexel, vec2(1.0) - halfTexel)).rgb +
            texture(uFrame, clamp(clampedUv + vec2(0.0, -stepUv.y), halfTexel, vec2(1.0) - halfTexel)).rgb +
            texture(uFrame, clamp(clampedUv + vec2( stepUv.x, 0.0), halfTexel, vec2(1.0) - halfTexel)).rgb +
            texture(uFrame, clamp(clampedUv + vec2(-stepUv.x, 0.0), halfTexel, vec2(1.0) - halfTexel)).rgb
        );
        float fade = smoothstep(0.0, pc.params.x, outDist);
        float deepFade = smoothstep(0.0, pc.params.x * 2.2, outDist);
        vec3 fog = vec3(0.012, 0.016, 0.024);
        color = mix(mix(color, soft, fade), fog, 0.35 * fade + 0.60 * deepFade);
    }
    outColor = vec4(color, inside);
}
)GLSL";

// ---- 后处理（C20）。数学的 CPU 版在 render/PostChain.cpp，两处是同一套采样 ----

// 降采样：13 点（Call of Duty 的泛光）。采样点以源图的像素为单位，按“源图比输出大几倍的一半”缩放。
// params.z > 0.5 时（第一级）每个采样点先过软阈值。
const char* kBloomDownFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uSrc;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform DownPush {
    vec4 texel;    // xy: 1 / 源图的尺寸；zw: 采样点的偏移在两个方向上各乘多少
    vec4 params;   // x: 阈值  y: 膝  z: 先过软阈值
} pc;
vec3 fetch(vec2 off) {
    vec3 c = texture(uSrc, vUV + off * pc.texel.zw * pc.texel.xy).rgb;
    if (pc.params.z > 0.5) {
        float br = max(c.r, max(c.g, c.b));
        float knee = max(pc.params.y, 1e-4);
        float soft = clamp(br - pc.params.x + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee);
        c *= max(soft, br - pc.params.x) / max(br, 1e-4);
    }
    return c;
}
void main() {
    vec3 a = fetch(vec2(-2.0,  2.0)), c = fetch(vec2( 2.0,  2.0)), g = fetch(vec2(-2.0, -2.0)), i = fetch(vec2( 2.0, -2.0));
    vec3 b = fetch(vec2( 0.0,  2.0)), d = fetch(vec2(-2.0,  0.0)), f = fetch(vec2( 2.0,  0.0)), h = fetch(vec2( 0.0, -2.0));
    vec3 e = fetch(vec2( 0.0)), j = fetch(vec2(-1.0,  1.0)), k = fetch(vec2( 1.0,  1.0));
    vec3 l = fetch(vec2(-1.0, -1.0)), m = fetch(vec2( 1.0, -1.0));
    outColor = vec4(e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125, 1.0);
}
)GLSL";

// 升采样：小一级的图按帐篷核（中心 4、边 2、角 1）放大，加同尺寸的降采样图
const char* kBloomUpFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uLower;
layout(set = 0, binding = 1) uniform sampler2D uSame;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform UpPush {
    vec4 texel;    // xy: 1 / 小一级的图的尺寸
} pc;
vec3 tent() {
    vec3 sum = 4.0 * texture(uLower, vUV).rgb;
    sum += 2.0 * (texture(uLower, vUV + vec2( 1.0,  0.0) * pc.texel.xy).rgb + texture(uLower, vUV + vec2(-1.0,  0.0) * pc.texel.xy).rgb
                + texture(uLower, vUV + vec2( 0.0,  1.0) * pc.texel.xy).rgb + texture(uLower, vUV + vec2( 0.0, -1.0) * pc.texel.xy).rgb);
    sum += texture(uLower, vUV + vec2( 1.0,  1.0) * pc.texel.xy).rgb + texture(uLower, vUV + vec2(-1.0,  1.0) * pc.texel.xy).rgb
         + texture(uLower, vUV + vec2( 1.0, -1.0) * pc.texel.xy).rgb + texture(uLower, vUV + vec2(-1.0, -1.0) * pc.texel.xy).rgb;
    return sum / 16.0;
}
void main() {
    outColor = vec4(tent() + texture(uSame, vUV).rgb, 1.0);
}
)GLSL";

// 合成：场景 + 强度 × 帐篷(up0)，色调映射（Khronos 的 PBR Neutral 的高光压缩，Apache 2.0，
// github.com/KhronosGroup/ToneMapping 的 PBR_Neutral/pbrNeutral.glsl；去掉它减 offset 的那一步）。目标是 sRGB，固定功能编码。
// params.y 大于 0.5 才做色调映射（--no-tonemap 关）。
const char* kPostFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uScene;
layout(set = 0, binding = 1) uniform sampler2D uBloom;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform PostPush {
    vec4 texel;    // xy: 1 / up0 的尺寸
    vec4 params;   // x: 泛光的强度  y: 做不做色调映射
} pc;
vec3 tent() {
    vec3 sum = 4.0 * texture(uBloom, vUV).rgb;
    sum += 2.0 * (texture(uBloom, vUV + vec2( 1.0,  0.0) * pc.texel.xy).rgb + texture(uBloom, vUV + vec2(-1.0,  0.0) * pc.texel.xy).rgb
                + texture(uBloom, vUV + vec2( 0.0,  1.0) * pc.texel.xy).rgb + texture(uBloom, vUV + vec2( 0.0, -1.0) * pc.texel.xy).rgb);
    sum += texture(uBloom, vUV + vec2( 1.0,  1.0) * pc.texel.xy).rgb + texture(uBloom, vUV + vec2(-1.0,  1.0) * pc.texel.xy).rgb
         + texture(uBloom, vUV + vec2( 1.0, -1.0) * pc.texel.xy).rgb + texture(uBloom, vUV + vec2(-1.0, -1.0) * pc.texel.xy).rgb;
    return sum / 16.0;
}
vec3 pbrNeutral(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, newPeak * vec3(1.0, 1.0, 1.0), g);
}
void main() {
    vec3 color = texture(uScene, vUV).rgb + pc.params.x * tent();
    if (pc.params.y > 0.5) {
        color = pbrNeutral(color);
    }
    outColor = vec4(color, 1.0);
}
)GLSL";

struct BloomDownPush {
    glm::vec4 texel{ 0.0f };
    glm::vec4 params{ 0.0f };
};
static_assert(sizeof(BloomDownPush) == 32);
struct BloomUpPush {
    glm::vec4 texel{ 0.0f };
};
static_assert(sizeof(BloomUpPush) == 16);
struct PostPush {
    glm::vec4 texel{ 0.0f };
    glm::vec4 params{ 0.0f };
};
static_assert(sizeof(PostPush) == 32);

// push constant：六个 vec4（96 字节 <= 规范保证的 128 字节下限）。不用 mat3，std140 和 std430 的排法就吵不起来。
struct WarpPush {
    glm::vec4 c0{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 c1{ 0.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 c2{ 0.0f, 0.0f, 1.0f, 0.0f };
    glm::vec4 k{ 1.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 size{ 1.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 params{ 0.0f, 0.0f, 0.0f, 0.0f };
};
static_assert(sizeof(WarpPush) == 96);

// 带着深度附件的 rendering 里绑的管线都要按深度格式建，场景通道画背景的这一条也是（深度测试和写入关着）
O5MPipelineSpec makePipelineSpec(vk::Format targetFormat, const std::vector<vk::DescriptorSetLayout>& setLayouts,
                                 const std::vector<vk::PushConstantRange>& pushConstants,
                                 std::optional<vk::Format> depthFormat = std::nullopt) {
    O5MPipelineSpec spec;
    spec.colorFormats = { targetFormat };
    spec.colorBlends = { ColorBlend::Off };
    spec.depthStencilFormat = depthFormat;
    spec.setLayouts = setLayouts;
    spec.pushConstants = pushConstants;
    return spec;
}

void setRect(vk::raii::CommandBuffer& cmd, const vk::Rect2D& rect) {
    cmd.setViewport(0, vk::Viewport(static_cast<float>(rect.offset.x),
                                    static_cast<float>(rect.offset.y),
                                    static_cast<float>(rect.extent.width),
                                    static_cast<float>(rect.extent.height),
                                    0.0f, 1.0f));
    cmd.setScissor(0, rect);
}

} // namespace

Composer::Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout)
    : m_device(device),
      m_targetFormat(targetFormat),
      m_vs("penelopeia_fullscreen.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_fullscreen.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_warpFs("penelopeia_warp.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_pipeline(device, makePipelineSpec(targetFormat, { textureLayout }, {})),
      m_warpPipeline(device, makePipelineSpec(WarpTarget::kFormat, { textureLayout },
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(WarpPush)) })),
      m_scenePipeline(device, makePipelineSpec(SceneTarget::kColorFormat, { textureLayout }, {}, SceneTarget::kDepthFormat)),
      // 后处理（C20）。两张图的布局：降采样读一张图的那些用调用方的 textureLayout，其余的用 m_pairLayout
      m_descriptors(device),
      m_pairLayout(m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
          BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
          BindingDesc{ .binding = 1, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
      } })),
      m_bloomDownFs("penelopeia_bloom_down.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_bloomUpFs("penelopeia_bloom_up.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_postFs("penelopeia_post.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_bloomDownPipeline(device, makePipelineSpec(PostChain::kFormat, { textureLayout },
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(BloomDownPush)) })),
      m_bloomUpPipeline(device, makePipelineSpec(PostChain::kFormat, { m_descriptors.getLayout(m_pairLayout) },
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(BloomUpPush)) })),
      m_postPipeline(device, makePipelineSpec(targetFormat, { m_descriptors.getLayout(m_pairLayout) },
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(PostPush)) })),
      m_uniformLayout(m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
          BindingDesc{ .binding = 0, .type = vk::DescriptorType::eUniformBuffer, .stages = vk::ShaderStageFlagBits::eFragment },
      } })),
      m_motionFs("penelopeia_motion.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_motionPipeline(device, makePipelineSpec(MotionChain::kFormat,
          { m_descriptors.getLayout(m_pairLayout), m_descriptors.getLayout(m_uniformLayout) },
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(MotionPush)) })) {
    m_vs.setData(const_cast<char*>(kFullscreenVert), std::strlen(kFullscreenVert) + 1);
    m_fs.setData(const_cast<char*>(kFullscreenFrag), std::strlen(kFullscreenFrag) + 1);
    m_warpFs.setData(const_cast<char*>(kWarpFrag), std::strlen(kWarpFrag) + 1);
    m_vs.load();
    m_fs.load();
    m_warpFs.load();
    m_pipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());
    // 顶点着色器是同一个全屏三角形；场景通道画背景的片元着色器和合成通道的是同一个
    m_warpPipeline.createPipeline(m_vs.getShaderModule(), m_warpFs.getShaderModule());
    m_scenePipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());

    m_bloomDownFs.setData(const_cast<char*>(kBloomDownFrag), std::strlen(kBloomDownFrag) + 1);
    m_bloomUpFs.setData(const_cast<char*>(kBloomUpFrag), std::strlen(kBloomUpFrag) + 1);
    m_postFs.setData(const_cast<char*>(kPostFrag), std::strlen(kPostFrag) + 1);
    m_bloomDownFs.load();
    m_bloomUpFs.load();
    m_postFs.load();
    m_bloomDownPipeline.createPipeline(m_vs.getShaderModule(), m_bloomDownFs.getShaderModule());
    m_bloomUpPipeline.createPipeline(m_vs.getShaderModule(), m_bloomUpFs.getShaderModule());
    m_postPipeline.createPipeline(m_vs.getShaderModule(), m_postFs.getShaderModule());
    // 动态模糊（C20 的后半）。模糊通道的描述符集有两套：两张图的（场景图和深度图，和 m_pairLayout 的定义相同）和
    // 一个 uniform buffer 的（这一拍的参数，m_uniformLayout）；MotionChain 用同样定义的布局分配，绑定时互相兼容
    m_motionFs.setData(const_cast<char*>(kMotionFrag), std::strlen(kMotionFrag) + 1);
    m_motionFs.load();
    m_motionPipeline.createPipeline(m_vs.getShaderModule(), m_motionFs.getShaderModule());
}

vk::Rect2D Composer::fitRect(vk::Extent2D source, vk::Extent2D target) {
    if (source.width == 0 || source.height == 0 || target.width == 0 || target.height == 0) {
        return vk::Rect2D({ 0, 0 }, target);
    }
    const uint64_t wideSide = static_cast<uint64_t>(target.width) * source.height;
    const uint64_t tallSide = static_cast<uint64_t>(target.height) * source.width;
    if (wideSide > tallSide) {
        // 目标更宽：上下贴满，左右留黑边
        const uint32_t height = target.height;
        const uint32_t width = std::clamp(
            static_cast<uint32_t>(std::lround(static_cast<double>(height) * source.width / source.height)),
            1u, target.width);
        return vk::Rect2D({ static_cast<int32_t>((target.width - width) / 2), 0 }, { width, height });
    }
    // 目标更高或宽高比相同：左右贴满，上下留黑边
    const uint32_t width = target.width;
    const uint32_t height = std::clamp(
        static_cast<uint32_t>(std::lround(static_cast<double>(width) * source.height / source.width)),
        1u, target.height);
    return vk::Rect2D({ 0, static_cast<int32_t>((target.height - height) / 2) }, { width, height });
}

void Composer::draw(const TextureRing& ring, std::optional<size_t> slot, bool upload,
                    const Target& target, const Overlay& overlay,
                    vk::raii::CommandBuffer& command, vk::raii::Fence* fence,
                    vk::raii::Semaphore* waitSemaphore, vk::raii::Semaphore* signalSemaphore,
                    const Readback* readback, const Timing* timing, const Warp* warp, const Scene* sceneSpec,
                    const Post* postSpec, const Motion* motionSpec) {
    if (target.format != m_targetFormat) {
        throw std::runtime_error("Composer::draw：目标图像的格式和管线不一致");
    }
    // 这一拍有画面、调用方给了场景才走场景通道；没有画面时合成通道只清屏、画叠层
    const bool scene = sceneSpec != nullptr && sceneSpec->targets != nullptr && slot.has_value();
    if (scene && sceneSpec->targets->extent() != target.extent) {
        throw std::runtime_error("Composer::draw：场景图要和目标图一样大");
    }
    if (readback != nullptr && target.present) {
        throw std::runtime_error("Composer::draw：交换链呈现和离屏读回不能同时做");
    }
    // 合成通道把中间图按 1:1 搬到目标图上，所以两张图要一样大
    const bool warping = warp != nullptr && slot.has_value();
    if (warping && (warp->extent.width != target.extent.width || warp->extent.height != target.extent.height)) {
        throw std::runtime_error("Composer::draw：重投影的中间图要和目标图一样大");
    }

    // 通道边界上的 GPU 时间戳。O5MRendergraph::execute 自己开始录命令缓冲，
    // 所以帧的开头（kFrameStart）由第一个通道的第一条命令打。
    GpuTimer* const timer = timing != nullptr ? timing->timer : nullptr;
    const bool uploading = slot.has_value() && upload;
    auto beginFrame = [timer, frameSlot = timing != nullptr ? timing->frameSlot : 0u](
                          vk::raii::CommandBuffer& cmd) {
        if (timer != nullptr) {
            timer->beginFrame(frameSlot, cmd);
        }
    };
    auto mark = [timer](vk::raii::CommandBuffer& cmd, GpuTimer::Mark which) {
        if (timer != nullptr) {
            timer->mark(cmd, which);
        }
    };

    O5MRendergraph graph(m_device);

    std::string targetName = "target";
    ResourceInfo targetInfo(targetName, target.extent, target.format, ResourceSource::Imported);
    graph.importTexture(targetName, target.image, target.view, target.format, target.extent,
                        target.usage, vk::ImageLayout::eUndefined);

    std::string stagingName = "staging";
    ResourceInfo stagingInfo(stagingName, ring.stagingBytes(), ResourceSource::Imported);
    std::string frameName = "neuralFrame";
    ResourceInfo frameInfo(frameName, ring.extent(), ring.format(), ResourceSource::Imported);

    vk::DescriptorSet textureSet = nullptr;
    if (slot.has_value()) {
        const TextureRing::Slot& s = ring.slot(*slot);
        textureSet = s.set.set;
        graph.importTexture(frameName, *s.image.first, *s.view, ring.format(), ring.extent(),
                            vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                            upload ? vk::ImageLayout::eUndefined : vk::ImageLayout::eShaderReadOnlyOptimal);
        if (upload) {
            graph.importBuffer(stagingName, *s.staging.first, ring.stagingBytes(),
                               vk::BufferUsageFlagBits::eTransferSrc);
            graph.addGraphicPass("upload",
                [&stagingInfo, &frameInfo](O5MPassBuilder& b) {
                    b.read(stagingInfo, BufRead::TransferSrc);
                    b.write(frameInfo, TexWrite::TransferDst);
                },
                [&stagingInfo, &frameInfo, extent = ring.extent(),
                 rowTexels = ring.rowPitch() / 4, beginFrame, mark,
                 uploadEnd = timing != nullptr && timing->uploadEnd](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                    beginFrame(cmd);
                    vk::BufferImageCopy region;
                    region.setBufferOffset(0)
                        .setBufferRowLength(rowTexels)
                        .setBufferImageHeight(0)
                        .setImageSubresource(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1))
                        .setImageOffset({ 0, 0, 0 })
                        .setImageExtent({ extent.width, extent.height, 1 });
                    cmd.copyBufferToImage(ctx.getBuffer(stagingInfo.handle),
                                          ctx.getImage(frameInfo.handle),
                                          vk::ImageLayout::eTransferDstOptimal, region);
                    if (uploadEnd) {
                        mark(cmd, GpuTimer::Mark::kUploadEnd);
                    }
                });
        }
    }

    const vk::ClearColorValue clear = slot.has_value()
        ? vk::ClearColorValue(std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f })
        : vk::ClearColorValue(std::array<float, 4>{ 0.02f, 0.02f, 0.03f, 1.0f });
    const vk::Rect2D drawRect = fitRect(ring.extent(), target.extent);

    // 重投影：神经纹理 → 中间图。中间图清成全 0，alpha 的有效位也是 0；绘制矩形之外一直是 0，
    // 搬到目标图上就是黑边，和直接画神经纹理时一样。
    std::string warpedName = "warpedFrame";
    ResourceInfo warpedInfo(warpedName, target.extent, WarpTarget::kFormat, ResourceSource::Imported);
    if (warping) {
        graph.importTexture(warpedName, warp->image, warp->view, WarpTarget::kFormat, warp->extent,
                            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                            vk::ImageLayout::eUndefined);
        const WarpPush push{
            glm::vec4(warp->rotation[0], 0.0f),
            glm::vec4(warp->rotation[1], 0.0f),
            glm::vec4(warp->rotation[2], 0.0f),
            glm::vec4(warp->fx, warp->fy, warp->cx, warp->cy),
            glm::vec4(static_cast<float>(ring.extent().width), static_cast<float>(ring.extent().height), 0.0f, 0.0f),
            glm::vec4(std::max(warp->edgeFadePx, 0.0f), 0.0f, 0.0f, 0.0f),
        };
        graph.addGraphicPass("warp",
            [&frameInfo, &warpedInfo](O5MPassBuilder& b) {
                b.read(frameInfo, TexRead::Sampled);
                b.write(warpedInfo, TexWrite::ColorStore);
            },
            [this, &warpedInfo, extent = warp->extent, drawRect, source = textureSet, push,
             uploading, beginFrame, mark](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                if (!uploading) {
                    // 这一拍没有 upload 通道：帧从这里开始，也就没有 kUploadEnd
                    beginFrame(cmd);
                }
                O5MPipeline::begin(cmd, O5MBeginInfo{
                    .colorViews = { ctx.getImageView(warpedInfo.handle) },
                    .extent = extent,
                    .colorClear = vk::ClearColorValue(std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 0.0f }),
                });
                setRect(cmd, drawRect);
                m_warpPipeline.bindPipeline(cmd);
                m_warpPipeline.bindDescriptorSet(cmd, source);
                m_warpPipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eFragment, push);
                cmd.draw(3, 1, 0, 0);
                O5MPipeline::end(cmd);
                mark(cmd, GpuTimer::Mark::kWarpEnd);
            });
    }

    // 场景（C18）：背景画进 RGBA16F 的场景图，同一个 rendering 里接着画无人机；深度图是场景图自己的。
    // 重投影的拍背景已经是铺满目标图的中间图，按 1:1 搬；其余的拍画神经纹理到保持宽高比的矩形里。
    std::string sceneColorName = "sceneColor";
    ResourceInfo sceneColorInfo(sceneColorName, target.extent, SceneTarget::kColorFormat, ResourceSource::Imported);
    std::string sceneDepthName = "sceneDepth";
    ResourceInfo sceneDepthInfo(sceneDepthName, target.extent, SceneTarget::kDepthFormat, ResourceSource::Imported);
    vk::DescriptorSet drawSet = warping ? warp->set : textureSet;
    vk::Rect2D blitRect = warping ? vk::Rect2D({ 0, 0 }, target.extent) : drawRect;
    if (scene) {
        const SceneTarget::Slot s = sceneSpec->targets->slot(sceneSpec->frameSlot);
        graph.importTexture(sceneColorName, s.color, s.colorView, SceneTarget::kColorFormat, s.extent,
                            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                            vk::ImageLayout::eUndefined);
        // 深度图多一个 eSampled：动态模糊的通道（C20 的后半）把它当掩膜读
        graph.importTexture(sceneDepthName, s.depth, s.depthView, SceneTarget::kDepthFormat, s.extent,
                            vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
                            vk::ImageLayout::eUndefined);
        graph.addGraphicPass("scene",
            [&frameInfo, &warpedInfo, &sceneColorInfo, &sceneDepthInfo, hasFrame = slot.has_value(), warping](O5MPassBuilder& b) {
                if (warping) {
                    b.read(warpedInfo, TexRead::Sampled);
                } else if (hasFrame) {
                    b.read(frameInfo, TexRead::Sampled);
                }
                b.write(sceneColorInfo, TexWrite::ColorStore);
                b.write(sceneDepthInfo, TexWrite::Depth);
            },
            [this, &sceneColorInfo, &sceneDepthInfo, extent = target.extent, drawRect, blitRect, source = drawSet,
             record = sceneSpec->record, envUpload = sceneSpec->envUpload, uploading, warping, beginFrame, mark](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                if (!uploading && !warping) {
                    // 这一拍前面没有别的通道：帧从这里开始，也就没有 kUploadEnd 和 kWarpEnd
                    beginFrame(cmd);
                }
                if (record && envUpload) {
                    // 镜面环境光（C22）：立方图的上传和 mip 拷贝在渲染通道外面、画无人机以前
                    envUpload(cmd);
                }
                O5MPipeline::begin(cmd, O5MBeginInfo{
                    .colorViews = { ctx.getImageView(sceneColorInfo.handle) },
                    .depthView = ctx.getImageView(sceneDepthInfo.handle),
                    .extent = extent,
                    .colorClear = vk::ClearColorValue(std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f }),
                });
                setRect(cmd, blitRect);
                m_scenePipeline.bindPipeline(cmd);
                m_scenePipeline.bindDescriptorSet(cmd, source);
                cmd.draw(3, 1, 0, 0);
                if (record) {
                    // 无人机的视口是绘制矩形，像素单位是目标图的
                    setRect(cmd, drawRect);
                    record(cmd);
                }
                O5MPipeline::end(cmd);
                mark(cmd, GpuTimer::Mark::kSceneEnd);
            });
        // 合成通道画场景图，按 1:1 铺满整张目标图（黑边已经在场景图里）
        drawSet = s.set;
        blitRect = vk::Rect2D({ 0, 0 }, target.extent);
    }

    // 动态模糊（C20 的后半）：场景通道之后、泛光之前，把场景图按位移模糊到一张模糊图上（render/MotionChain.h）。
    // 背景（深度是 1）按相机的旋转算位移，无人机（深度不到 1）从深度反推位置、按快门打开时的位姿再投影。
    // 后面的泛光和合成通道读的“场景”是这张模糊图；不开时是场景图
    const bool blurring = motionSpec != nullptr && motionSpec->chain != nullptr && scene;
    std::string blurName = "blurredScene";
    ResourceInfo blurInfo(blurName, target.extent, MotionChain::kFormat, ResourceSource::Imported);
    MotionChain::Slot blurSlot{};
    if (blurring) {
        blurSlot = motionSpec->chain->slot(motionSpec->frameSlot);
        graph.importTexture(blurName, blurSlot.image, blurSlot.view, MotionChain::kFormat, blurSlot.extent,
                            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                            vk::ImageLayout::eUndefined);
        graph.addGraphicPass("motion",
            [&sceneColorInfo, &sceneDepthInfo, &blurInfo](O5MPassBuilder& b) {
                b.read(sceneColorInfo, TexRead::Sampled);
                b.read(sceneDepthInfo, TexRead::Sampled);
                b.write(blurInfo, TexWrite::ColorStore);
            },
            [this, &blurInfo, extent = blurSlot.extent,
             sets = std::array<vk::DescriptorSet, 2>{ blurSlot.inputSet, blurSlot.uniformSet },
             push = motionSpec->push, mark](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                O5MPipeline::begin(cmd, O5MBeginInfo{ .colorViews = { ctx.getImageView(blurInfo.handle) }, .extent = extent });
                setRect(cmd, vk::Rect2D({ 0, 0 }, extent));
                m_motionPipeline.bindPipeline(cmd);
                m_motionPipeline.bindDescriptorSets(cmd, 0, sets);
                m_motionPipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eFragment, push);
                cmd.draw(3, 1, 0, 0);
                O5MPipeline::end(cmd);
                mark(cmd, GpuTimer::Mark::kMotionEnd);
            });
        // 不开后处理时合成通道直接画模糊图
        drawSet = blurSlot.outputSet;
    }
    // 泛光的第 0 级和合成通道读的“场景”：模糊图（开着动态模糊时）或者场景图
    ResourceInfo* const postScene = blurring ? &blurInfo : &sceneColorInfo;
    const vk::DescriptorSet postSceneSet = blurring ? blurSlot.outputSet : vk::DescriptorSet(nullptr);

    // 后处理（C20）：泛光。4 级降采样（第一级的采样点先过软阈值），3 级升采样（小一级的帐篷核加同尺寸的降采样图）。
    // 每个通道读一到两张图、写一张小图；图是 sceneColorInfo（第 0 级的源）或者 bloomInfos 里的
    const bool posting = postSpec != nullptr && postSpec->chain != nullptr && scene;
    PostChain::Slot postSlot{};
    std::vector<ResourceInfo> bloomInfos;      // 前 4 个是降采样的图，后 3 个是升采样的图
    std::vector<std::string> bloomNames;
    if (posting) {
        postSlot = postSpec->chain->slot(postSpec->frameSlot);
        for (size_t i = 0; i < PostChain::kDownLevels + PostChain::kUpLevels; ++i) {
            const bool down = i < PostChain::kDownLevels;
            bloomNames.push_back(std::string(down ? "bloomDown" : "bloomUp") + std::to_string(down ? i : i - PostChain::kDownLevels));
            bloomInfos.emplace_back(bloomNames.back(),
                                    (down ? postSlot.down[i] : postSlot.up[i - PostChain::kDownLevels]).extent,
                                    PostChain::kFormat, ResourceSource::Imported);
        }
    }
    // 最后一个升采样的末尾打 kBloomEnd
    // sources 是读的图（指向 sceneColorInfo 或者 bloomInfos 里的，两样都活到 graph.execute 以后）和它们在描述符集里的绑定次序；
    // set 是执行时绑的那一个描述符集（两张图的那条，绑定 0 是小一级的，绑定 1 是同尺寸的）
    const auto bloomPass = [&](size_t dstIndex, const std::vector<std::pair<ResourceInfo*, size_t>>& sources,
                               vk::DescriptorSet set, const auto& push, O5MPipeline& pipeline, bool last) {
        const bool down = dstIndex < PostChain::kDownLevels;
        const PostChain::Level& level = down ? postSlot.down[dstIndex] : postSlot.up[dstIndex - PostChain::kDownLevels];
        graph.importTexture(bloomNames[dstIndex], level.image, level.view, PostChain::kFormat, level.extent,
                            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                            vk::ImageLayout::eUndefined);
        graph.addGraphicPass(bloomNames[dstIndex],
            [&bloomInfos, dstIndex, sources](O5MPassBuilder& b) {
                for (const auto& [info, binding] : sources) {
                    b.read(*info, TexRead::Sampled);
                }
                b.write(bloomInfos[dstIndex], TexWrite::ColorStore);
            },
            [dst = bloomInfos[dstIndex], extent = level.extent, set, &pipeline, push, last, mark](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                O5MPipeline::begin(cmd, O5MBeginInfo{ .colorViews = { ctx.getImageView(dst.handle) }, .extent = extent });
                setRect(cmd, vk::Rect2D({ 0, 0 }, extent));
                pipeline.bindPipeline(cmd);
                pipeline.bindDescriptorSet(cmd, set);
                pipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eFragment, push);
                cmd.draw(3, 1, 0, 0);
                O5MPipeline::end(cmd);
                if (last) {
                    mark(cmd, GpuTimer::Mark::kBloomEnd);
                }
            });
    };
    if (posting) {
        const post::Config& config = postSpec->config;
        for (size_t i = 0; i < PostChain::kDownLevels; ++i) {
            // 第一级从场景图来（场景图自己的描述符集，一张图的布局）；采样点的偏移按“源图比输出大几倍的一半”缩放
            const vk::Extent2D srcExtent = i == 0 ? target.extent : postSlot.down[i - 1].extent;
            const vk::Extent2D dstExtent = postSlot.down[i].extent;
            BloomDownPush push{
                glm::vec4(1.0f / static_cast<float>(srcExtent.width), 1.0f / static_cast<float>(srcExtent.height), 0.0f, 0.0f),
                glm::vec4(config.threshold, config.knee, i == 0 ? 1.0f : 0.0f, 0.0f),
            };
            push.texel.z = 0.5f * static_cast<float>(srcExtent.width) / static_cast<float>(dstExtent.width);
            push.texel.w = 0.5f * static_cast<float>(srcExtent.height) / static_cast<float>(dstExtent.height);
            // 第一级读场景图，用场景图自己的描述符集（一张图的布局，和神经纹理的相同）
            ResourceInfo* src = i == 0 ? postScene : &bloomInfos[i - 1];
            const vk::DescriptorSet srcSet = i == 0
                ? (blurring ? postSceneSet : sceneSpec->targets->slot(sceneSpec->frameSlot).set)
                : postSlot.down[i - 1].set;
            bloomPass(i, { { src, 0 } }, srcSet, push, m_bloomDownPipeline, false);
        }
        for (size_t i = PostChain::kUpLevels; i-- > 0;) {
            const PostChain::Level& lower = i + 1 < PostChain::kUpLevels ? postSlot.up[i + 1] : postSlot.down[PostChain::kDownLevels - 1];
            ResourceInfo* lowerInfo = i + 1 < PostChain::kUpLevels ? &bloomInfos[PostChain::kDownLevels + i + 1]
                                                                   : &bloomInfos[PostChain::kDownLevels - 1];
            bloomPass(PostChain::kDownLevels + i, { { lowerInfo, 0 }, { &bloomInfos[i], 1 } },
                      postSlot.up[i].pairSet, BloomUpPush{ glm::vec4(1.0f / static_cast<float>(lower.extent.width),
                                                                     1.0f / static_cast<float>(lower.extent.height), 0.0f, 0.0f) },
                      m_bloomUpPipeline, i == 0);
        }
    }

    // 合成：场景的拍画场景图；重投影的拍画中间图；都按 1:1 铺满整张目标图。其余的拍画神经纹理。
    // 开着后处理（C20）时画的是“场景 + 泛光，色调映射”
    graph.addGraphicPass("composite",
        [&targetInfo, &frameInfo, &warpedInfo, &sceneColorInfo, &bloomInfos, &blurInfo, postScene, hasFrame = slot.has_value(), warping, scene,
         posting, blurring, present = target.present](O5MPassBuilder& b) {
            if (posting) {
                b.read(*postScene, TexRead::Sampled);
                b.read(bloomInfos[PostChain::kDownLevels], TexRead::Sampled);
            } else if (blurring) {
                // 开着动态模糊、不开后处理（逐像素的测试走这条）：合成画的是模糊图，要声明读它，次序才排在模糊通道之后
                b.read(blurInfo, TexRead::Sampled);
            } else if (scene) {
                b.read(sceneColorInfo, TexRead::Sampled);
            } else if (warping) {
                b.read(warpedInfo, TexRead::Sampled);
            } else if (hasFrame) {
                b.read(frameInfo, TexRead::Sampled);
            }
            b.write(targetInfo, present ? TexWrite::Present : TexWrite::ColorStore);
        },
        [this, &targetInfo, targetExtent = target.extent, blitRect, clear, drawSet, &overlay,
         uploading, warping, scene, posting, compositeSet = posting ? postSlot.compositeSet : vk::DescriptorSet(nullptr),
         bloomExtent = posting ? postSlot.up[0].extent : vk::Extent2D{}, strength = posting ? postSpec->config.strength : 0.0f,
         toneMapping = posting ? postSpec->config.toneMap : false,
         beginFrame, mark]
        (O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
            if (!uploading && !warping && !scene) {
                // 这一拍前面没有别的通道：帧从这里开始，也就没有 kUploadEnd、kWarpEnd 和 kSceneEnd
                beginFrame(cmd);
            }
            O5MPipeline::begin(cmd, O5MBeginInfo{
                .colorViews = { ctx.getImageView(targetInfo.handle) },
                .extent = targetExtent,
                .colorClear = clear,
            });
            if (posting) {
                setRect(cmd, vk::Rect2D({ 0, 0 }, targetExtent));
                m_postPipeline.bindPipeline(cmd);
                m_postPipeline.bindDescriptorSet(cmd, compositeSet);
                m_postPipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eFragment, PostPush{
                    glm::vec4(1.0f / static_cast<float>(bloomExtent.width), 1.0f / static_cast<float>(bloomExtent.height), 0.0f, 0.0f),
                    glm::vec4(strength, toneMapping ? 1.0f : 0.0f, 0.0f, 0.0f) });
                cmd.draw(3, 1, 0, 0);
            } else if (drawSet != vk::DescriptorSet(nullptr)) {
                setRect(cmd, blitRect);
                m_pipeline.bindPipeline(cmd);
                m_pipeline.bindDescriptorSet(cmd, drawSet);
                cmd.draw(3, 1, 0, 0);
            }
            // 叠层（HUD）画在整张目标图上
            if (overlay) {
                overlay(cmd);
            }
            O5MPipeline::end(cmd);
            mark(cmd, GpuTimer::Mark::kFrameEnd);
        });

    std::string readbackName = "readback";
    ResourceInfo readbackInfo(readbackName, readback != nullptr ? readback->size : 0, ResourceSource::Imported);
    if (readback != nullptr) {
        graph.importBuffer(readbackName, readback->buffer, readback->size,
                           vk::BufferUsageFlagBits::eTransferDst);
        graph.addGraphicPass("readback",
            [&targetInfo, &readbackInfo](O5MPassBuilder& b) {
                b.read(targetInfo, TexRead::TransferSrc);
                b.write(readbackInfo, BufWrite::TransferDst);
            },
            [&targetInfo, &readbackInfo, extent = target.extent](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                vk::BufferImageCopy region;
                region.setBufferOffset(0)
                    .setBufferRowLength(0)
                    .setBufferImageHeight(0)
                    .setImageSubresource(vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1))
                    .setImageOffset({ 0, 0, 0 })
                    .setImageExtent({ extent.width, extent.height, 1 });
                cmd.copyImageToBuffer(ctx.getImage(targetInfo.handle),
                                      vk::ImageLayout::eTransferSrcOptimal,
                                      ctx.getBuffer(readbackInfo.handle), region);
            });
        graph.markOutput(readbackInfo.handle);
    } else {
        graph.markOutput(targetInfo.handle);
    }

    graph.compile();
    // 每帧新建的图只执行一次，按第 0 帧的屏障来：从导入时声明的布局出发。
    graph.execute(command, *m_device.getQueue(), fence, 0, waitSemaphore, signalSemaphore);
}
