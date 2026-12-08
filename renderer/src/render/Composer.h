#pragma once

// 每一拍的渲染图：换了神经帧时先录上传通道，再录合成通道把纹理画到保持宽高比的矩形里，
// 同一个 rendering 里紧接着画叠层（HUD）。离屏截图时在后面再接一个读回通道。

#include <cstddef>
#include <functional>
#include <optional>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDevice.h"
#include "RHI/O5MPipeline.h"
#include "Resources/O5MShaderResource.h"
#include "video/TextureRing.h"

class Composer {
public:
    Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout);

    Composer(const Composer&) = delete;
    Composer& operator=(const Composer&) = delete;

    struct Target {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Extent2D extent{};
        vk::Format format = vk::Format::eUndefined;
        vk::ImageUsageFlags usage{};
        bool present = true;    // true：交换链后台缓冲；false：离屏目标
    };

    struct Readback {
        vk::Buffer buffer = nullptr;
        vk::DeviceSize size = 0;
    };

    // 在同一个 dynamic rendering 里画到目标图像上的回调，用来画 HUD。
    using Overlay = std::function<void(vk::raii::CommandBuffer&)>;

    void draw(const TextureRing& ring, std::optional<size_t> slot, bool upload,
              const Target& target, const Overlay& overlay,
              vk::raii::CommandBuffer& command, vk::raii::Fence* fence,
              vk::raii::Semaphore* waitSemaphore = nullptr,
              vk::raii::Semaphore* signalSemaphore = nullptr,
              const Readback* readback = nullptr);

    // 保持宽高比的绘制区域，放在目标图像正中，多余部分留黑边。
    static vk::Rect2D fitRect(vk::Extent2D source, vk::Extent2D target);

    vk::Format targetFormat(void) const { return m_targetFormat; }

private:
    O5MDevice& m_device;
    vk::Format m_targetFormat;
    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    O5MPipeline m_pipeline;
};
