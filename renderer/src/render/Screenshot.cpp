#include "render/Screenshot.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include <stb_image_write.h>

OffscreenTarget::OffscreenTarget(O5MDevice& device, vk::Extent2D extent, vk::Format format, uint32_t imageCount)
    : m_extent(extent),
      m_format(format),
      m_bytes(static_cast<vk::DeviceSize>(extent.width) * extent.height * 4),
      m_readback(device.createBuffer(m_bytes, vk::BufferUsageFlagBits::eTransferDst,
                                     vk::MemoryPropertyFlagBits::eHostVisible |
                                         vk::MemoryPropertyFlagBits::eHostCoherent)) {
    if (extent.width == 0 || extent.height == 0 || imageCount == 0) {
        throw std::invalid_argument("OffscreenTarget：尺寸和图像数都不能是 0");
    }
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment |
                                      vk::ImageUsageFlagBits::eTransferSrc;
    m_images.reserve(imageCount);
    for (uint32_t i = 0; i < imageCount; ++i) {
        ImageSlot slot;
        slot.image = device.createImage2D(m_format, m_extent, 1, vk::ImageTiling::eOptimal, usage,
                                          vk::MemoryPropertyFlagBits::eDeviceLocal);
        slot.view = device.createImageView2D(*slot.image.first, m_format);
        m_images.push_back(std::move(slot));
    }
    for (uint32_t i = 0; i < imageCount; ++i) {
        m_beatReadbacks.push_back(device.createBuffer(m_bytes, vk::BufferUsageFlagBits::eTransferDst,
                                                      vk::MemoryPropertyFlagBits::eHostVisible |
                                                          vk::MemoryPropertyFlagBits::eHostCoherent));
    }
}

Composer::Target OffscreenTarget::target(size_t frameSlot) const {
    const ImageSlot& slot = m_images[frameSlot % m_images.size()];
    return Composer::Target{
        .image = *slot.image.first,
        .view = *slot.view,
        .extent = m_extent,
        .format = m_format,
        .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
        .present = false,
    };
}

Composer::Readback OffscreenTarget::readback(void) const {
    return Composer::Readback{
        .buffer = *m_readback.first,
        .size = m_bytes,
    };
}

Composer::Readback OffscreenTarget::beatReadback(size_t frameSlot) const {
    const Buffer& buffer = m_beatReadbacks[frameSlot % m_beatReadbacks.size()];
    return Composer::Readback{
        .buffer = *buffer.first,
        .size = m_bytes,
    };
}

std::vector<uint8_t> OffscreenTarget::readBeatPixels(size_t frameSlot) const {
    return copyPixels(m_beatReadbacks[frameSlot % m_beatReadbacks.size()], m_extent, m_format);
}

std::vector<uint8_t> OffscreenTarget::readPixels(void) const {
    return copyPixels(m_readback, m_extent, m_format);
}

std::vector<uint8_t> OffscreenTarget::copyPixels(const Buffer& buffer, vk::Extent2D extent, vk::Format format) {
    const vk::DeviceSize bytes = static_cast<vk::DeviceSize>(extent.width) * extent.height * 4;
    const uint8_t* raw = static_cast<const uint8_t*>(buffer.second.mapMemory(0, bytes));
    const size_t pixels = static_cast<size_t>(extent.width) * extent.height;
    std::vector<uint8_t> rgba(pixels * 4);
    const bool bgra = format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eB8G8R8A8Unorm;
    if (bgra) {
        for (size_t i = 0; i < pixels; ++i) {
            rgba[i * 4 + 0] = raw[i * 4 + 2];
            rgba[i * 4 + 1] = raw[i * 4 + 1];
            rgba[i * 4 + 2] = raw[i * 4 + 0];
            rgba[i * 4 + 3] = raw[i * 4 + 3];
        }
    } else {
        std::copy(raw, raw + pixels * 4, rgba.begin());
    }
    buffer.second.unmapMemory();
    return rgba;
}

void OffscreenTarget::savePng(const std::string& path) {
    const std::filesystem::path outPath(path);
    if (outPath.has_parent_path()) {
        std::filesystem::create_directories(outPath.parent_path());
    }

    const std::vector<uint8_t> rgba = readPixels();

    if (stbi_write_png(path.c_str(), static_cast<int>(m_extent.width), static_cast<int>(m_extent.height), 4,
                       rgba.data(), static_cast<int>(m_extent.width * 4)) == 0) {
        throw std::runtime_error("写不出截图文件 " + path);
    }
}
