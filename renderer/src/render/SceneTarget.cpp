#include "render/SceneTarget.h"

#include <stdexcept>

SceneTarget::SceneTarget(O5MDevice& device, vk::Extent2D extent, vk::Sampler sampler, uint32_t frameSlots)
    : m_descriptors(device), m_depth(device, extent, frameSlots) {
    // DepthTarget 的构造函数查过尺寸和帧槽数不为 0

    // 和 TextureRing 的布局相同：set 0 的 binding 0 是一个 combined image sampler。绑定相同的布局互相兼容，
    // 合成通道画背景的那条管线可以直接拿它画场景图。
    const DescriptorSetLayoutHandle layout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0,
                      .type = vk::DescriptorType::eCombinedImageSampler,
                      .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
    m_colors.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Image image;
        image.extent = extent;
        image.color = device.createImage2D(kColorFormat, extent, 1, vk::ImageTiling::eOptimal, usage,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
        image.view = device.createImageView2D(*image.color.first, kColorFormat);
        m_colors.push_back(std::move(image));
    }
    const std::vector<DescriptorSet> sets = m_descriptors.allocate(layout, frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        m_colors[i].set = sets[i];
        m_descriptors.writeImage(sets[i], 0, vk::DescriptorType::eCombinedImageSampler,
                                 *m_colors[i].view, sampler);
    }
}

SceneTarget::Slot SceneTarget::slot(size_t frameSlot) const {
    const Image& color = m_colors[frameSlot % m_colors.size()];
    const DepthTarget::Slot depth = m_depth.slot(frameSlot);
    return Slot{
        .color = *color.color.first,
        .colorView = *color.view,
        .set = color.set.set,
        .depth = depth.image,
        .depthView = depth.view,
        .extent = color.extent,
    };
}
