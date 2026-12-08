#include "video/TextureRing.h"

#include <cstring>
#include <stdexcept>

TextureRing::TextureRing(O5MDevice& device, uint32_t width, uint32_t height)
    : m_extent(vk::Extent2D{ width, height }), m_descriptors(device) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("TextureRing：画面的宽高不能是 0");
    }

    // 线性过滤、夹到边缘：把 832x464 放大到窗口的大小
    vk::SamplerCreateInfo samplerInfo;
    samplerInfo.setMagFilter(vk::Filter::eLinear)
        .setMinFilter(vk::Filter::eLinear)
        .setMipmapMode(vk::SamplerMipmapMode::eLinear)
        .setAddressModeU(vk::SamplerAddressMode::eClampToEdge)
        .setAddressModeV(vk::SamplerAddressMode::eClampToEdge)
        .setAddressModeW(vk::SamplerAddressMode::eClampToEdge)
        .setMaxLod(0.0f);
    m_sampler = vk::raii::Sampler(device.getDevice(), samplerInfo);

    m_layout = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0,
                      .type = vk::DescriptorType::eCombinedImageSampler,
                      .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    for (size_t i = 0; i < kSlots; ++i) {
        auto slot = std::make_unique<Slot>();
        slot->staging = device.createBuffer(stagingBytes(), vk::BufferUsageFlagBits::eTransferSrc,
                                            vk::MemoryPropertyFlagBits::eHostVisible |
                                                vk::MemoryPropertyFlagBits::eHostCoherent);
        slot->mapped = static_cast<uint8_t*>(slot->staging.second.mapMemory(0, stagingBytes()));
        slot->image = device.createImage2D(m_format, m_extent, 1, vk::ImageTiling::eOptimal,
                                           vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
        slot->view = device.createImageView2D(*slot->image.first, m_format);
        m_slots.push_back(std::move(slot));
    }
    const std::vector<DescriptorSet> sets = m_descriptors.allocate(m_layout, static_cast<uint32_t>(kSlots));
    for (size_t i = 0; i < kSlots; ++i) {
        m_slots[i]->set = sets[i];
        m_descriptors.writeImage(sets[i], 0, vk::DescriptorType::eCombinedImageSampler,
                                 *m_slots[i]->view, *m_sampler);
    }
}

size_t TextureRing::stage(const VideoFrame& frame) {
    if (frame.rgba.size() < stagingBytes()) {
        throw std::runtime_error("TextureRing::stage：这一帧的像素不够 " + std::to_string(stagingBytes()) +
                                 " 个字节，只有 " + std::to_string(frame.rgba.size()));
    }
    const size_t index = m_next;
    m_next = (m_next + 1) % kSlots;
    std::memcpy(m_slots[index]->mapped, frame.rgba.data(), stagingBytes());
    return index;
}
