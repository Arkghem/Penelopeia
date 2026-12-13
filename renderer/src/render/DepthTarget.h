#pragma once

// 前景用的深度图（C1，render/Foreground.h）：每个帧槽一张，和目标图一样大，32 位浮点。
//
// Composer 的合成通道把它当深度附件带进同一个 rendering，每拍清成 1，只在信标之间起作用：神经背景没有
// 深度，不做遮挡。预先建好、每拍导入渲染图，和重投影的中间图（render/WarpTarget.h）一样；同时在飞的帧
// 各用自己的帧槽，所以导入时的初始布局是 eUndefined。换了目标图的大小（交换链重建）就整个重建。

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDevice.h"
#include "render/Foreground.h"

class DepthTarget {
public:
    DepthTarget(O5MDevice& device, vk::Extent2D extent, uint32_t frameSlots);

    DepthTarget(const DepthTarget&) = delete;
    DepthTarget& operator=(const DepthTarget&) = delete;

    // 给 Composer::Depth 用的。frameSlot 是同时在飞的帧的槽。
    struct Slot {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Extent2D extent{};
    };
    Slot slot(size_t frameSlot) const;

    vk::Extent2D extent(void) const { return m_extent; }

private:
    struct Image {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
    };

    vk::Extent2D m_extent;
    std::vector<Image> m_images;
};
