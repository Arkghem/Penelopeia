#pragma once

// 离屏绘制的目标和读回缓冲：不开窗口就能跑整条 GPU 通路（上传、采样、合成、HUD），
// 并在结束时把最后一帧读回存成 PNG。

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDevice.h"
#include "render/Composer.h"

class OffscreenTarget {
public:
    OffscreenTarget(O5MDevice& device, vk::Extent2D extent,
                    vk::Format format = vk::Format::eB8G8R8A8Srgb, uint32_t imageCount = 2);

    OffscreenTarget(const OffscreenTarget&) = delete;
    OffscreenTarget& operator=(const OffscreenTarget&) = delete;

    Composer::Target target(size_t frameSlot) const;
    Composer::Readback readback(void) const;
    vk::Format format(void) const { return m_format; }
    vk::Extent2D extent(void) const { return m_extent; }

    // 读回缓冲里的像素，RGBA 的顺序，每像素 4 个字节。调用之前要先等带读回通道的那一帧 fence 完成。
    std::vector<uint8_t> readPixels(void) const;

    // 读回缓冲里的像素写成 PNG。调用之前要先等带读回通道的那一帧 fence 完成。
    void savePng(const std::string& path);

private:
    struct ImageSlot {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
    };

    vk::Extent2D m_extent;
    vk::Format m_format;
    vk::DeviceSize m_bytes;
    std::vector<ImageSlot> m_images;
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> m_readback;
};
