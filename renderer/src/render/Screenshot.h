#pragma once

// 离屏绘制的目标和读回缓冲：不开窗口就能跑整条 GPU 通路（上传、采样、合成、HUD），
// 并在结束时把最后一帧读回存成 PNG。逐拍留图（render/BeatDump.h）另有每个帧槽一份的读回缓冲。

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
    // 截图用的那一份读回缓冲（GPU 用的那一份）。逐拍留图用下面按帧槽分的那些，两边互不干扰
    Composer::Readback readback(void) const;
    vk::Format format(void) const { return m_format; }
    vk::Extent2D extent(void) const { return m_extent; }

    // 读回缓冲里的像素，RGBA 的顺序，每像素 4 个字节。调用之前要先等带读回通道的那一帧 fence 完成。
    std::vector<uint8_t> readPixels(void) const;

    // 读回缓冲里的像素写成 PNG。调用之前要先等带读回通道的那一帧 fence 完成。
    void savePng(const std::string& path);

    // 逐拍留图（G3 的第 6 步）：第 frameSlot 拍专用的读回缓冲。两拍同时在飞时各写各的，
    // 所以第 N 拍留的图要到第 N + 帧槽数 那一拍开头（那一槽的 fence 等过了）才读得回来。
    Composer::Readback beatReadback(size_t frameSlot) const;
    // 这一槽的读回缓冲里的像素，RGBA。调用之前要先等带读回通道的那一帧 fence 完成。
    std::vector<uint8_t> readBeatPixels(size_t frameSlot) const;

private:
    struct ImageSlot {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
    };

    vk::Extent2D m_extent;
    vk::Format m_format;
    vk::DeviceSize m_bytes;
    std::vector<ImageSlot> m_images;
    using Buffer = std::pair<vk::raii::Buffer, vk::raii::DeviceMemory>;

    static std::vector<uint8_t> copyPixels(const Buffer& buffer, vk::Extent2D extent, vk::Format format);

    std::vector<Buffer> m_beatReadbacks;     // 每个帧槽一份
    Buffer m_readback;
};
