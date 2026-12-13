#pragma once

// 每一拍的渲染图：换了神经帧时先录上传通道；这一拍做重投影（B4）时再录 warp 通道，把神经纹理按旋转
// 重新采样画进一张中间图；然后是合成通道，把要显示的那张图画到保持宽高比的矩形里，同一个 rendering
// 里紧接着画前景（三维的信标，C1，对着深度附件），再画叠层（HUD）。离屏截图时在后面再接一个读回通道。
//
// 不重投影的拍和以前一样：合成通道直接画神经纹理。

#include <cstddef>
#include <functional>
#include <optional>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <glm/glm.hpp>

#include "RHI/O5MDevice.h"
#include "RHI/O5MPipeline.h"
#include "Resources/O5MShaderResource.h"
#include "render/GpuTimer.h"
#include "video/TextureRing.h"

class Composer {
public:
    // withDepth：合成通道带深度附件（画前景的三维物体，C1）。动态渲染下一个 rendering 里的管线都得按
    // 它的附件格式建，所以这是一开工就定下的事：给了 withDepth，全屏的管线按带深度附件建，每一拍都要
    // 给 depth；没给，就永远不带。HUD 给 Dear ImGui 建的管线也要跟着选对（render/Foreground.h 的
    // fg::kDepthFormat）。
    Composer(O5MDevice& device, vk::Format targetFormat, vk::DescriptorSetLayout textureLayout,
             bool withDepth = false);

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

    // 重投影（B4）与望远镜（C14）。非空、而且这一拍有画面时，在 upload 和 composite 之间多一个 warp 通道。
    // 数学见 camera/Reproject.h；中间图见 render/WarpTarget.h。
    struct Warp {
        vk::Image image = nullptr;            // 中间图，大小等于目标图
        vk::ImageView view = nullptr;
        vk::DescriptorSet set = nullptr;      // 指向中间图的描述符集，和神经纹理同一个布局
        vk::Extent2D extent{};
        glm::mat3 rotation{ 1.0f };           // 帧相机 ← 玩家相机，cam::reproject 给的
        float fx = 0.0f;                      // 内参，神经帧的像素单位，像素中心在 +0.5
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        float zoom = 1.0f;                    // 望远镜放大倍率（1.0 = 原视角，2.0 = 2× 放大）
        float edgeFadePx = 0.0f;              // 画外边缘雾化过渡宽（像素）；0 = 原样 CLAMP_TO_EDGE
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

    // 前景的深度附件（C1，render/Foreground.h）：每个帧槽一张，和目标图一样大（render/DepthTarget.h）。
    // 构造时给了 withDepth 才有；那时每一拍都要给，合成通道把它带进同一个 rendering，清成 1。
    struct Depth {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Extent2D extent{};
    };

    // 在同一个 dynamic rendering 里、背景之后、后处理与叠层之前调用的回调，用来画前景的三维物体。
    // 调用它的时候视口和裁剪是保持宽高比的绘制矩形（画信标要的内参按它缩放）。
    using ForegroundLayer = std::function<void(vk::raii::CommandBuffer&)>;

    // 在同一个 dynamic rendering 里、前景之后、HUD 之前调用的回调，用来画 C2 全屏后处理。
    // 视口和裁剪仍是保持宽高比的绘制矩形。
    using PostLayer = std::function<void(vk::raii::CommandBuffer&)>;

    // 在同一个 dynamic rendering 里画到目标图像上的回调，用来画 HUD。
    using Overlay = std::function<void(vk::raii::CommandBuffer&)>;

    // 通道的边界上打 GPU 时间戳（见 GpuTimer.h）：
    //   kFrameStart 打在这一拍第一个通道的开头（upload，没有就是 warp，再没有就是 composite）；
    //   upload 通道的最后是 kUploadEnd，warp 通道的最后是 kWarpEnd，composite 通道的最后是 kFrameEnd。
    // 所以“合成”是重投影之后（没有就是上传之后）到这一拍结束，包括前景、后处理和叠层。带读回通道的那一帧不要量，
    // 那一帧多一个截图用的通道，不代表常规帧。
    // warp 非空但这一拍没有画面时不重投影；中间图和目标图不一样大是调用方的错，抛异常。
    // depth：合成通道的深度附件，只在构造时给了 withDepth 的前提下才能给，而且每一拍都要给（那时的
    // 管线都是按带深度附件建的）。foreground、post：按序在背景之后、叠层之前调，空的就不调。
    void draw(const TextureRing& ring, std::optional<size_t> slot, bool upload,
              const Target& target, const Overlay& overlay,
              vk::raii::CommandBuffer& command, vk::raii::Fence* fence,
              vk::raii::Semaphore* waitSemaphore = nullptr,
              vk::raii::Semaphore* signalSemaphore = nullptr,
              const Readback* readback = nullptr, const Timing* timing = nullptr,
              const Warp* warp = nullptr, const Depth* depth = nullptr,
              const ForegroundLayer& foreground = ForegroundLayer{},
              const PostLayer& post = PostLayer{});

    // 保持宽高比的绘制区域，放在目标图像正中，多余部分留黑边。
    static vk::Rect2D fitRect(vk::Extent2D source, vk::Extent2D target);

    vk::Format targetFormat(void) const { return m_targetFormat; }

private:
    O5MDevice& m_device;
    vk::Format m_targetFormat;
    const bool m_withDepth;
    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    O5MShaderResource m_warpFs;
    O5MPipeline m_pipeline;
    O5MPipeline m_warpPipeline;
};
