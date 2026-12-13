#include "render/Composer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "RenderGraph/O5MRendergraph.h"
#include "render/Foreground.h"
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

// 重投影（数学见 camera/Reproject.h）与望远镜（C14）：输出像素 → 玩家相机里的射线（焦距乘以 zoom）
// → 帧相机里的射线 → 取自神经帧的位置。视口就是保持宽高比的那个矩形，vUV 是矩形里的位置，乘上神经帧的
// 宽高就是帧坐标系里的像素，那里像素中心在 +0.5，所以连续坐标 u 对应的纹理坐标是 u/宽（不是 (u − 0.5)/宽）。
// params.y > 0 时，越出源图边界的像素做切向 4 点柔化并平滑暗淡进深色“梦雾”，替代刺眼硬拉伸；
// params.y == 0 时原样 CLAMP_TO_EDGE（给 warp_test 和 --warp-edge clamp 对照用）。alpha 始终写有效位 inside。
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
    vec4 params; // x: zoom（>= 1），y: edgeFadePx（0 = 硬拉伸，>0 = 梦雾过渡宽）
} pc;
void main() {
    vec2 p = vUV * pc.size.xy;
    float zoom = max(pc.params.x, 1.0);
    vec3 ray = vec3((p - pc.k.zw) / (pc.k.xy * zoom), 1.0);
    vec3 inFrame = mat3(pc.c0.xyz, pc.c1.xyz, pc.c2.xyz) * ray;
    // 射线落在帧相机的背后时没有来源：给它一个画面外面的坐标
    bool front = inFrame.z > 0.0;
    vec2 src = front ? pc.k.xy * inFrame.xy / inFrame.z + pc.k.zw : vec2(-1.0);
    vec2 uv = src / pc.size.xy;
    vec3 color = texture(uFrame, uv).rgb;
    float inside = step(0.0, src.x) * step(src.x, pc.size.x) * step(0.0, src.y) * step(src.y, pc.size.y);
    if (pc.params.y > 0.0 && inside < 0.5) {
        vec2 over = max(max(-src, src - pc.size.xy), vec2(0.0));
        float outDist = front ? length(over) : pc.params.y * 2.5;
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
        float fade = smoothstep(0.0, pc.params.y, outDist);
        float deepFade = smoothstep(0.0, pc.params.y * 2.2, outDist);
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
    glm::vec4 params{ 1.0f, 0.0f, 0.0f, 0.0f };
};
static_assert(sizeof(WarpPush) == 96);

O5MPipelineSpec makePipelineSpec(vk::Format targetFormat, vk::DescriptorSetLayout textureLayout,
                                 const std::vector<vk::PushConstantRange>& pushConstants, bool withDepth) {
    O5MPipelineSpec spec;
    spec.colorFormats = { targetFormat };
    spec.colorBlends = { ColorBlend::Off };
    spec.setLayouts = { textureLayout };
    spec.pushConstants = pushConstants;
    // 合成通道带深度附件时，全屏的管线也要按带深度附件建（不测不写），动态渲染下同一个 rendering 里的
    // 管线都得和附件的格式对得上
    if (withDepth) {
        spec.depthStencilFormat = fg::kDepthFormat;
    }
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

Composer::Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout,
                   bool withDepth)
    : m_device(device),
      m_targetFormat(targetFormat),
      m_withDepth(withDepth),
      m_vs("penelopeia_fullscreen.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_fullscreen.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_warpFs("penelopeia_warp.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_pipeline(device, makePipelineSpec(targetFormat, textureLayout, {}, withDepth)),
      m_warpPipeline(device, makePipelineSpec(WarpTarget::kFormat, textureLayout,
          { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(WarpPush)) }, false)) {
    m_vs.setData(const_cast<char*>(kFullscreenVert), std::strlen(kFullscreenVert) + 1);
    m_fs.setData(const_cast<char*>(kFullscreenFrag), std::strlen(kFullscreenFrag) + 1);
    m_warpFs.setData(const_cast<char*>(kWarpFrag), std::strlen(kWarpFrag) + 1);
    m_vs.load();
    m_fs.load();
    m_warpFs.load();
    m_pipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());
    // 顶点着色器是同一个全屏三角形
    m_warpPipeline.createPipeline(m_vs.getShaderModule(), m_warpFs.getShaderModule());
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
                    const Readback* readback, const Timing* timing, const Warp* warp,
                    const Depth* depth, const ForegroundLayer& foreground,
                    const PostLayer& post) {
    if (target.format != m_targetFormat) {
        throw std::runtime_error("Composer::draw：目标图像的格式和管线不一致");
    }
    if (readback != nullptr && target.present) {
        throw std::runtime_error("Composer::draw：交换链呈现和离屏读回不能同时做");
    }
    // 合成通道把中间图按 1:1 搬到目标图上，所以两张图要一样大
    const bool warping = warp != nullptr && slot.has_value();
    if (warping && (warp->extent.width != target.extent.width || warp->extent.height != target.extent.height)) {
        throw std::runtime_error("Composer::draw：重投影的中间图要和目标图一样大");
    }
    // 深度附件的有无要和构造时一致：管线是按它建的，对不上就是调用方的错
    if (m_withDepth && depth == nullptr) {
        throw std::runtime_error("Composer::draw：这个 Composer 带深度附件，每一拍都要给 depth");
    }
    if (!m_withDepth && (depth != nullptr || foreground)) {
        throw std::runtime_error("Composer::draw：这个 Composer 不带深度附件，不能给 depth 或画前景");
    }
    if (depth != nullptr &&
        (depth->extent.width != target.extent.width || depth->extent.height != target.extent.height)) {
        throw std::runtime_error("Composer::draw：深度图要和目标图一样大");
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
            glm::vec4(std::max(warp->zoom, 1.0f), std::max(warp->edgeFadePx, 0.0f), 0.0f, 0.0f),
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

    // 合成：重投影的拍画中间图，按 1:1 铺满整张目标图（黑边已经在中间图里）；其余的拍画神经纹理
    const vk::DescriptorSet drawSet = warping ? warp->set : textureSet;
    const vk::Rect2D blitRect = warping ? vk::Rect2D({ 0, 0 }, target.extent) : drawRect;
    // 深度附件：每拍清成 1，只在信标之间起作用；画完没有谁再读它，不留
    const bool hasDepth = depth != nullptr;
    std::string depthName = "depth";
    ResourceInfo depthInfo(depthName, hasDepth ? depth->extent : vk::Extent2D{}, fg::kDepthFormat,
                           ResourceSource::Imported);
    if (hasDepth) {
        graph.importTexture(depthName, depth->image, depth->view, fg::kDepthFormat, depth->extent,
                            vk::ImageUsageFlagBits::eDepthStencilAttachment, vk::ImageLayout::eUndefined);
    }
    graph.addGraphicPass("composite",
        [&targetInfo, &frameInfo, &warpedInfo, &depthInfo, hasFrame = slot.has_value(), warping, hasDepth,
         present = target.present](O5MPassBuilder& b) {
            if (warping) {
                b.read(warpedInfo, TexRead::Sampled);
            } else if (hasFrame) {
                b.read(frameInfo, TexRead::Sampled);
            }
            if (hasDepth) {
                b.write(depthInfo, TexWrite::Depth);
            }
            b.write(targetInfo, present ? TexWrite::Present : TexWrite::ColorStore);
        },
        [this, &targetInfo, &depthInfo, targetExtent = target.extent, blitRect, drawRect, clear, drawSet, &overlay,
         &foreground, &post, hasDepth, uploading, warping, beginFrame, mark]
        (O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
            if (!uploading && !warping) {
                // 这一拍前面没有别的通道：帧从这里开始，也就没有 kUploadEnd 和 kWarpEnd
                beginFrame(cmd);
            }
            vk::ImageView depthView = nullptr;
            if (hasDepth) {
                depthView = ctx.getImageView(depthInfo.handle);
            }
            O5MPipeline::begin(cmd, O5MBeginInfo{
                .colorViews = { ctx.getImageView(targetInfo.handle) },
                .depthView = depthView,
                .extent = targetExtent,
                .colorClear = clear,
                .depthStoreOp = vk::AttachmentStoreOp::eDontCare,
            });
            if (drawSet != vk::DescriptorSet(nullptr)) {
                setRect(cmd, blitRect);
                m_pipeline.bindPipeline(cmd);
                m_pipeline.bindDescriptorSet(cmd, drawSet);
                cmd.draw(3, 1, 0, 0);
                // 前景和后处理画在背景上面、绘制矩形里；叠层（HUD）画在整张目标图上
                setRect(cmd, drawRect);
                if (foreground) {
                    foreground(cmd);
                }
                if (post) {
                    post(cmd);
                }
                setRect(cmd, vk::Rect2D({ 0, 0 }, targetExtent));
            } else if (post) {
                setRect(cmd, drawRect);
                post(cmd);
                setRect(cmd, vk::Rect2D({ 0, 0 }, targetExtent));
            }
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
