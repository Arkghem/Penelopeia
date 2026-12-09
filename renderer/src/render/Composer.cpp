#include "render/Composer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "RenderGraph/O5MRendergraph.h"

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
const char* kFullscreenFrag = R"GLSL(
#version 450
layout(set = 0, binding = 0) uniform sampler2D uFrame;
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = texture(uFrame, vUV);
}
)GLSL";

O5MPipelineSpec makePipelineSpec(vk::Format targetFormat, vk::DescriptorSetLayout textureLayout) {
    O5MPipelineSpec spec;
    spec.colorFormats = { targetFormat };
    spec.colorBlends = { ColorBlend::Off };
    spec.setLayouts = { textureLayout };
    return spec;
}

} // namespace

Composer::Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout)
    : m_device(device),
      m_targetFormat(targetFormat),
      m_vs("penelopeia_fullscreen.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_fullscreen.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_pipeline(device, makePipelineSpec(targetFormat, textureLayout)) {
    m_vs.setData(const_cast<char*>(kFullscreenVert), std::strlen(kFullscreenVert) + 1);
    m_fs.setData(const_cast<char*>(kFullscreenFrag), std::strlen(kFullscreenFrag) + 1);
    m_vs.load();
    m_fs.load();
    m_pipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());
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
                    const Readback* readback, const Timing* timing) {
    if (target.format != m_targetFormat) {
        throw std::runtime_error("Composer::draw：目标图像的格式和管线不一致");
    }
    if (readback != nullptr && target.present) {
        throw std::runtime_error("Composer::draw：交换链呈现和离屏读回不能同时做");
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

    graph.addGraphicPass("composite",
        [&targetInfo, &frameInfo, hasFrame = slot.has_value(), present = target.present](O5MPassBuilder& b) {
            if (hasFrame) {
                b.read(frameInfo, TexRead::Sampled);
            }
            b.write(targetInfo, present ? TexWrite::Present : TexWrite::ColorStore);
        },
        [this, &targetInfo, targetExtent = target.extent, drawRect, clear, textureSet, &overlay,
         uploading, beginFrame, mark]
        (O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
            if (!uploading) {
                // 这一拍没有 upload 通道：帧从这里开始，也就没有 kUploadEnd
                beginFrame(cmd);
            }
            O5MPipeline::begin(cmd, O5MBeginInfo{
                .colorViews = { ctx.getImageView(targetInfo.handle) },
                .extent = targetExtent,
                .colorClear = clear,
            });
            if (textureSet != vk::DescriptorSet(nullptr)) {
                cmd.setViewport(0, vk::Viewport(static_cast<float>(drawRect.offset.x),
                                                static_cast<float>(drawRect.offset.y),
                                                static_cast<float>(drawRect.extent.width),
                                                static_cast<float>(drawRect.extent.height),
                                                0.0f, 1.0f));
                cmd.setScissor(0, drawRect);
                m_pipeline.bindPipeline(cmd);
                m_pipeline.bindDescriptorSet(cmd, textureSet);
                cmd.draw(3, 1, 0, 0);
                // 叠层（HUD）画在整张目标图上，把视口和裁剪还回去
                cmd.setViewport(0, vk::Viewport(0.0f, 0.0f,
                                                static_cast<float>(targetExtent.width),
                                                static_cast<float>(targetExtent.height),
                                                0.0f, 1.0f));
                cmd.setScissor(0, vk::Rect2D({ 0, 0 }, targetExtent));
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
