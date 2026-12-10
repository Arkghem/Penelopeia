#include "render/WarpTarget.h"

#include <stdexcept>

WarpTarget::WarpTarget(O5MDevice& device, vk::Extent2D extent, vk::Sampler sampler, uint32_t frameSlots)
    : m_extent(extent), m_descriptors(device) {
    if (extent.width == 0 || extent.height == 0 || frameSlots == 0) {
        throw std::invalid_argument("WarpTarget：尺寸和帧槽数都不能是 0");
    }

    // 和 TextureRing 的布局相同：set 0 的 binding 0 是一个 combined image sampler，片元着色器用。
    // 绑定相同的布局互相兼容，这里的描述符集可以用在 Composer 合成通道的管线上。
    const DescriptorSetLayoutHandle layout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0,
                      .type = vk::DescriptorType::eCombinedImageSampler,
                      .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
    m_images.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Image image;
        image.image = device.createImage2D(kFormat, extent, 1, vk::ImageTiling::eOptimal, usage,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
        image.view = device.createImageView2D(*image.image.first, kFormat);
        m_images.push_back(std::move(image));
    }
    const std::vector<DescriptorSet> sets = m_descriptors.allocate(layout, frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        m_images[i].set = sets[i];
        m_descriptors.writeImage(sets[i], 0, vk::DescriptorType::eCombinedImageSampler,
                                 *m_images[i].view, sampler);
    }
}

WarpTarget::Slot WarpTarget::slot(size_t frameSlot) const {
    const Image& image = m_images[frameSlot % m_images.size()];
    return Slot{ .image = *image.image.first, .view = *image.view, .set = image.set.set };
}
