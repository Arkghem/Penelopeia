#pragma once

// GPU 一侧的环：若干个槽位，每个槽位一块常驻映射的上传缓冲和一张 sRGB 纹理，外加一个描述符集。
// 换神经帧时把解码好的像素拷进下一个槽位的上传缓冲，这一帧的渲染图里把它传进纹理。
//
// 槽位按轮转用。同时在飞的帧最多两帧（见 Composer），所以四个槽位轮转一圈回到同一个槽位时，
// 上一次用它的那一帧早已完成，CPU 可以放心改写它的上传缓冲。
//
// 纹理是 sRGB 格式：采样时硬件解码成线性值，写进同样是 sRGB 格式的后台缓冲时再编码，
// 神经帧原样通过。以后的重投影和后处理都在线性空间里做。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"
#include "video/Decoder.h"
#include "video/FrameBuffer.h"

class TextureRing {
public:
    static constexpr size_t kSlots = 4;

    TextureRing(O5MDevice& device, uint32_t width, uint32_t height);

    TextureRing(const TextureRing&) = delete;
    TextureRing& operator=(const TextureRing&) = delete;

    // 把一帧拷进下一个槽位的上传缓冲，返回槽位号。拷贝就是一次 memcpy。
    size_t stage(const VideoFrame& frame);

    struct Slot {
        std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> staging = { nullptr, nullptr };
        uint8_t* mapped = nullptr;              // 上传缓冲的常驻映射
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
        DescriptorSet set;
    };

    const Slot& slot(size_t index) const { return *m_slots.at(index); }
    vk::Format format(void) const { return m_format; }
    vk::Extent2D extent(void) const { return m_extent; }
    uint32_t rowPitch(void) const { return Decoder::pitchedRowBytes(m_extent.width); }
    size_t stagingBytes(void) const { return static_cast<size_t>(rowPitch()) * m_extent.height; }
    vk::DescriptorSetLayout setLayout(void) const { return m_descriptors.getLayout(m_layout); }
    vk::Sampler sampler(void) const { return *m_sampler; }

private:
    vk::Extent2D m_extent;
    vk::Format m_format = vk::Format::eR8G8B8A8Srgb;
    std::vector<std::unique_ptr<Slot>> m_slots;
    size_t m_next = 0;
    vk::raii::Sampler m_sampler = nullptr;
    O5MDescriptorAllocator m_descriptors;
    DescriptorSetLayoutHandle m_layout = 0;
};
