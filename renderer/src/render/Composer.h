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
#include "render/GpuTimer.h"
#include "video/TextureRing.h"

class Composer {
public:
    Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout);

    Composer(const Composer&) = delete;
    Composer& operator=(const Composer&) = delete;

    // GPU 时间戳打在哪。O5MRendergraph::execute 在它自己里面开始录命令缓冲，
    // 所以第一个标记只能写在第一个通道的执行函数里，由这里代劳。
    struct Timing {
        GpuTimer* timer = nullptr;    // 空：不量
        uint32_t frameSlot = 0;       // GpuTimer 的帧槽
        // 只给 gpu_timer_test 用（第 3 项：不打它，量带上传的拍比不带的贵多少）。渲染器里一直是真。
        bool uploadEnd = true;
    };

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

    // timing 非空时在通道的边界上打 GPU 时间戳（见 GpuTimer.h）：
    //   upload 通道的第一条命令是 kFrameStart，最后是 kUploadEnd；
    //   没有 upload 通道时 kFrameStart 打在 composite 通道的开头；composite 通道的最后是 kFrameEnd。
    // 所以“合成”是上传之后到这一拍结束，包括叠层。带读回通道的那一帧不要量，
    // 那一帧多一个截图用的通道，不代表常规帧。
    void draw(const TextureRing& ring, std::optional<size_t> slot, bool upload,
              const Target& target, const Overlay& overlay,
              vk::raii::CommandBuffer& command, vk::raii::Fence* fence,
              vk::raii::Semaphore* waitSemaphore = nullptr,
              vk::raii::Semaphore* signalSemaphore = nullptr,
              const Readback* readback = nullptr, const Timing* timing = nullptr);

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
