#pragma once

// 网格用的深度图：每个帧槽一张，和目标图一样大，32 位浮点。给画三维物体的通道当深度附件（无人机，C18）。
//
// 神经背景没有深度，深度只在画出来的三维物体之间起作用，不做对背景的遮挡。预先建好、每拍导入渲染图，
// 和重投影的中间图（render/WarpTarget.h）一样；同时在飞的帧各用自己的帧槽，所以导入时的初始布局是
// eUndefined。换了目标图的大小（交换链重建）就整个重建。

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDevice.h"

namespace depth {
constexpr vk::Format kFormat = vk::Format::eD32Sfloat;
}

class DepthTarget {
public:
    DepthTarget(O5MDevice& device, vk::Extent2D extent, uint32_t frameSlots);

    DepthTarget(const DepthTarget&) = delete;
    DepthTarget& operator=(const DepthTarget&) = delete;

    // 一张深度图。frameSlot 是同时在飞的帧的槽。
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
