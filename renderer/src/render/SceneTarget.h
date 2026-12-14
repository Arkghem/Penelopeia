#pragma once

// 场景图（C18）：每个帧槽一张 RGBA16F 的颜色图和一张 32 位浮点的深度图，和目标图一样大。
//
// 开着无人机时，合成之前多一个场景通道（Composer::draw 的 Scene）：背景（神经帧或者重投影的中间图）先画进
// 场景图，线性的；接着在同一个 rendering 里画无人机，深度只在画出来的三维物体之间起作用（神经背景没有深度，
// 不做对背景的遮挡）。合成通道再把场景图搬到目标图上（sRGB 的后台缓冲，固定功能编码），画叠层。
// 用 16 位浮点是为了后面的后处理（泛光、动态模糊，C20）和超过 1 的亮度：8 位的图放不下。
//
// 和重投影的中间图（render/WarpTarget.h）一样预先建好、每拍导入渲染图；同时在飞的帧各用自己的帧槽，所以导入时
// 的初始布局是 eUndefined。换了目标图的大小（交换链重建）就整个重建。

#include <cstddef>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"
#include "render/DepthTarget.h"

class SceneTarget {
public:
    SceneTarget(O5MDevice& device, vk::Extent2D extent, vk::Sampler sampler, uint32_t frameSlots);

    SceneTarget(const SceneTarget&) = delete;
    SceneTarget& operator=(const SceneTarget&) = delete;

    static constexpr vk::Format kColorFormat = vk::Format::eR16G16B16A16Sfloat;
    static constexpr vk::Format kDepthFormat = depth::kFormat;

    // 一张场景图。frameSlot 是同时在飞的帧的槽。
    struct Slot {
        vk::Image color = nullptr;
        vk::ImageView colorView = nullptr;
        vk::DescriptorSet set = nullptr;    // 指向颜色图的描述符集，和神经纹理同一个布局（合成通道用它画）
        vk::Image depth = nullptr;
        vk::ImageView depthView = nullptr;
        vk::Extent2D extent{};
    };
    Slot slot(size_t frameSlot) const;

    vk::Extent2D extent(void) const { return m_colors.empty() ? vk::Extent2D{} : m_colors.front().extent; }

private:
    struct Image {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> color = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
        DescriptorSet set;
        vk::Extent2D extent{};
    };

    O5MDescriptorAllocator m_descriptors;
    DepthTarget m_depth;
    std::vector<Image> m_colors;
};
