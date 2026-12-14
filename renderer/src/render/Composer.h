#pragma once

// 每一拍的渲染图：换了神经帧时先录上传通道；这一拍做重投影（B4）时再录 warp 通道，把神经纹理按旋转
// 重新采样画进一张中间图；然后是合成通道，把要显示的那张图画到保持宽高比的矩形里，同一个 rendering
// 里接着画叠层（HUD）。离屏截图时在后面再接一个读回通道。
//
// 不重投影的拍和以前一样：合成通道直接画神经纹理。
//
// 开着无人机（Scene，C18）时合成之前多一个场景通道：背景画进 RGBA16F 的场景图，同一个 rendering 里接着画
// 无人机（深度只在画出来的三维物体之间起作用），合成通道再把场景图 1:1 搬到目标图上、画叠层。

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
#include "render/SceneTarget.h"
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

    // 重投影（B4）。非空、而且这一拍有画面时，在 upload 和 composite 之间多一个 warp 通道。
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
        float edgeFadePx = 0.0f;              // 画外边缘雾化的过渡宽（像素）；0 = 原样 CLAMP_TO_EDGE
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

    // 三维物体（无人机，C18）。非空、而且这一拍有画面时，重投影之后多一个场景通道：背景画进场景图
    // （render/SceneTarget.h），接着在同一个 rendering 里调用 record 画无人机（视口和裁剪已经设成绘制矩形，
    // 像素单位是目标图的），然后合成通道把场景图搬到目标图上、画叠层。为空、或者这一拍没有画面时走原来的路。
    struct Scene {
        SceneTarget* targets = nullptr;
        size_t frameSlot = 0;
        std::function<void(vk::raii::CommandBuffer&)> record;
    };

    // 通道的边界上打 GPU 时间戳（见 GpuTimer.h）：
    //   kFrameStart 打在这一拍第一个通道的开头（upload，没有就是 warp，再没有就是 composite）；
    //   upload 通道的最后是 kUploadEnd，warp 通道的最后是 kWarpEnd，场景通道的最后是 kSceneEnd，
    //   composite 通道的最后是 kFrameEnd。
    // 所以“合成”是场景通道之后（没有就是重投影之后，再没有就是上传之后）到这一拍结束，包括叠层。带读回通道的
    // 那一帧不要量，那一帧多一个截图用的通道，不代表常规帧。
    // warp 非空但这一拍没有画面时不重投影；中间图和目标图不一样大是调用方的错，抛异常。
    void draw(const TextureRing& ring, std::optional<size_t> slot, bool upload,
              const Target& target, const Overlay& overlay,
              vk::raii::CommandBuffer& command, vk::raii::Fence* fence,
              vk::raii::Semaphore* waitSemaphore = nullptr,
              vk::raii::Semaphore* signalSemaphore = nullptr,
              const Readback* readback = nullptr, const Timing* timing = nullptr,
              const Warp* warp = nullptr, const Scene* scene = nullptr);

    // 保持宽高比的绘制区域，放在目标图像正中，多余部分留黑边。
    static vk::Rect2D fitRect(vk::Extent2D source, vk::Extent2D target);

    vk::Format targetFormat(void) const { return m_targetFormat; }

private:
    O5MDevice& m_device;
    vk::Format m_targetFormat;
    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    O5MShaderResource m_warpFs;
    O5MPipeline m_pipeline;
    O5MPipeline m_warpPipeline;
    O5MPipeline m_scenePipeline;    // 场景通道里画背景的那条：目标换成 RGBA16F 的场景图，带着深度附件
};
