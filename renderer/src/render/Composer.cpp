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
O5MPipelineSpec makePipelineSpec(vk::Format targetFormat, vk::DescriptorSetLayout textureLayout,
                                 const std::vector<vk::PushConstantRange>& pushConstants,
                                 std::optional<vk::Format> depthFormat = std::nullopt) {
    O5MPipelineSpec spec;
    spec.colorFormats = { targetFormat };
    spec.colorBlends = { ColorBlend::Off };
    spec.depthStencilFormat = depthFormat;
    spec.setLayouts = { textureLayout };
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
      m_pipeline(device, makePipelineSpec(targetFormat, textureLayout, {})),
      m_warpPipeline(device, makePipelineSpec(WarpTarget::kFormat, textureLayout,
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(WarpPush)) })),
      m_scenePipeline(device, makePipelineSpec(SceneTarget::kColorFormat, textureLayout, {}, SceneTarget::kDepthFormat)) {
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
                    const Readback* readback, const Timing* timing, const Warp* warp, const Scene* sceneSpec) {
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
        graph.importTexture(sceneDepthName, s.depth, s.depthView, SceneTarget::kDepthFormat, s.extent,
                            vk::ImageUsageFlagBits::eDepthStencilAttachment, vk::ImageLayout::eUndefined);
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
             record = sceneSpec->record, uploading, warping, beginFrame, mark](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                if (!uploading && !warping) {
                    // 这一拍前面没有别的通道：帧从这里开始，也就没有 kUploadEnd 和 kWarpEnd
                    beginFrame(cmd);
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

    // 合成：场景的拍画场景图；重投影的拍画中间图；都按 1:1 铺满整张目标图。其余的拍画神经纹理
    graph.addGraphicPass("composite",
        [&targetInfo, &frameInfo, &warpedInfo, &sceneColorInfo, hasFrame = slot.has_value(), warping, scene,
         present = target.present](O5MPassBuilder& b) {
            if (scene) {
                b.read(sceneColorInfo, TexRead::Sampled);
            } else if (warping) {
                b.read(warpedInfo, TexRead::Sampled);
            } else if (hasFrame) {
                b.read(frameInfo, TexRead::Sampled);
            }
            b.write(targetInfo, present ? TexWrite::Present : TexWrite::ColorStore);
        },
        [this, &targetInfo, targetExtent = target.extent, blitRect, clear, drawSet, &overlay,
         uploading, warping, scene, beginFrame, mark]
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
            if (drawSet != vk::DescriptorSet(nullptr)) {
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
