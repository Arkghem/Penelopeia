#include "render/DepthTarget.h"

#include <stdexcept>

DepthTarget::DepthTarget(O5MDevice& device, vk::Extent2D extent, uint32_t frameSlots)
    : m_extent(extent) {
    if (extent.width == 0 || extent.height == 0 || frameSlots == 0) {
        throw std::invalid_argument("DepthTarget：尺寸和帧槽数都不能是 0");
    }
    // eSampled：动态模糊的通道（C20 的后半）把深度图当无人机的掩膜读，背景不写深度、是 1.0
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled;
    m_images.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Image image;
        image.image = device.createImage2D(depth::kFormat, extent, 1, vk::ImageTiling::eOptimal, usage,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
        image.view = device.createImageView2D(*image.image.first, depth::kFormat);
        m_images.push_back(std::move(image));
    }
}

DepthTarget::Slot DepthTarget::slot(size_t frameSlot) const {
    const Image& image = m_images[frameSlot % m_images.size()];
    return Slot{ .image = *image.image.first, .view = *image.view, .extent = m_extent };
}
