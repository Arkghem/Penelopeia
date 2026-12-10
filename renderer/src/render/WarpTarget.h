#pragma once

// 重投影的中间图（B4）：每个帧槽一张，大小和目标图一样，8 位 sRGB，和神经纹理同一个格式。Composer 的
// warp 通道把重采样过的神经帧写进来，composite 通道再把它原样搬到目标图上（1:1，没有第二次重采样）。
//
// 精度：神经帧本来就是 8 位的，重投影只是对它重采样，更宽的格式留不住更多东西。2026-12-10 在 Apple M5
// 上实测（renderer/test/warp_test.cpp，MoltenVK 和 KosmicKrisp 结果相同）：单位旋转时和原来的合成
// 逐字节相同；换成 RGBA16F 反而有 0.075% 的字节差 1，亮部还有 −0.005 个灰阶的系统偏差，内存和带宽
// 多一倍。以后加了后处理、要在中间图上做多步合成时，再考虑线性浮点的格式。
//
// 预先建好、每拍导入渲染图，和神经纹理一样：渲染图自己创建的资源每帧都会新建一次，不适合放在热路径上。
// 每张图同时只有一个通道在写（同时在飞的帧各用自己的帧槽），所以导入时的初始布局是 eUndefined。
//
// alpha 通道不是画面的透明度，是“这个像素取自神经帧内部”的有效位：转出神经帧的那一侧是 0。
// composite 通道画到目标图时把 alpha 固定写成 1；有效位留给以后的混合合成（C1）。

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"

class WarpTarget {
public:
    static constexpr vk::Format kFormat = vk::Format::eR8G8B8A8Srgb;

    // sampler 是采样神经帧用的那一个（TextureRing::sampler()）。
    WarpTarget(O5MDevice& device, vk::Extent2D extent, vk::Sampler sampler, uint32_t frameSlots);

    WarpTarget(const WarpTarget&) = delete;
    WarpTarget& operator=(const WarpTarget&) = delete;

    // 给 Composer::Warp 用的三样东西。frameSlot 是同时在飞的帧的槽。
    struct Slot {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::DescriptorSet set = nullptr;
    };
    Slot slot(size_t frameSlot) const;

    vk::Extent2D extent(void) const { return m_extent; }

private:
    struct Image {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
        DescriptorSet set;
    };

    vk::Extent2D m_extent;
    O5MDescriptorAllocator m_descriptors;
    std::vector<Image> m_images;
};
