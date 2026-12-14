#include "render/PostChain.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace post {

glm::vec3 prefilter(const glm::vec3& linear, const Config& config) {
    const float brightness = std::max({ linear.x, linear.y, linear.z });
    const float knee = std::max(config.knee, 1e-4f);
    float soft = std::clamp(brightness - config.threshold + knee, 0.0f, 2.0f * knee);
    soft = soft * soft / (4.0f * knee);
    const float contribution = std::max(soft, brightness - config.threshold) / std::max(brightness, 1e-4f);
    return linear * contribution;
}

glm::vec3 toneMap(const glm::vec3& linear) {
    constexpr float kStartCompression = 0.8f - 0.04f;
    constexpr float kDesaturation = 0.15f;
    const float peak = std::max({ linear.x, linear.y, linear.z });
    if (peak < kStartCompression) {
        return linear;
    }
    const float d = 1.0f - kStartCompression;
    const float newPeak = 1.0f - d * d / (peak + d - kStartCompression);
    const glm::vec3 scaled = linear * (newPeak / peak);
    const float g = 1.0f - 1.0f / (kDesaturation * (peak - newPeak) + 1.0f);
    return glm::mix(scaled, glm::vec3(newPeak), g);
}

glm::vec3 sampleBilinear(const Image& image, uint32_t width, uint32_t height, const glm::vec2& uv) {
    // 连续坐标 p 以像素的外沿为单位，像素 i 占 [i, i + 1]；线性过滤在 p − 0.5 处插值，边缘夹住
    const float px = std::clamp(uv.x * static_cast<float>(width) - 0.5f, 0.0f, static_cast<float>(width) - 1.0f);
    const float py = std::clamp(uv.y * static_cast<float>(height) - 0.5f, 0.0f, static_cast<float>(height) - 1.0f);
    const int x0 = static_cast<int>(px);
    const int y0 = static_cast<int>(py);
    const int x1 = std::min(x0 + 1, static_cast<int>(width) - 1);
    const int y1 = std::min(y0 + 1, static_cast<int>(height) - 1);
    const float fx = px - static_cast<float>(x0);
    const float fy = py - static_cast<float>(y0);
    const auto at = [&](int x, int y) { return image[static_cast<size_t>(y) * width + static_cast<size_t>(x)]; };
    const glm::vec3 top = glm::mix(at(x0, y0), at(x1, y0), fx);
    const glm::vec3 bottom = glm::mix(at(x0, y1), at(x1, y1), fx);
    return glm::mix(top, bottom, fy);
}

Image downsample(const Image& source, uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight,
                 bool prefilterFirst, const Config& config) {
    // 13 点的偏移以源图的像素为单位，再按“源图比输出大几倍的一半”缩放：输出的一个像素盖住源图里那么大的一个块
    const glm::vec2 scale(0.5f * static_cast<float>(width) / static_cast<float>(outWidth),
                          0.5f * static_cast<float>(height) / static_cast<float>(outHeight));
    const glm::vec2 texel(1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height));
    const auto fetch = [&](const Image& image, uint32_t w, uint32_t h, const glm::vec2& uv, const glm::vec2& offset,
                           bool prefilter) {
        const glm::vec3 c = sampleBilinear(image, w, h, uv + offset * scale * texel);
        return prefilter ? post::prefilter(c, config) : c;
    };
    Image out(static_cast<size_t>(outWidth) * outHeight);
    for (uint32_t y = 0; y < outHeight; ++y) {
        for (uint32_t x = 0; x < outWidth; ++x) {
            const glm::vec2 uv((static_cast<float>(x) + 0.5f) / static_cast<float>(outWidth),
                               (static_cast<float>(y) + 0.5f) / static_cast<float>(outHeight));
            const glm::vec3 e = fetch(source, width, height, uv, glm::vec2(0.0f, 0.0f), prefilterFirst);
            const glm::vec3 a = fetch(source, width, height, uv, glm::vec2(-2.0f, 2.0f), prefilterFirst);
            const glm::vec3 c = fetch(source, width, height, uv, glm::vec2(2.0f, 2.0f), prefilterFirst);
            const glm::vec3 g = fetch(source, width, height, uv, glm::vec2(-2.0f, -2.0f), prefilterFirst);
            const glm::vec3 i = fetch(source, width, height, uv, glm::vec2(2.0f, -2.0f), prefilterFirst);
            const glm::vec3 b = fetch(source, width, height, uv, glm::vec2(0.0f, 2.0f), prefilterFirst);
            const glm::vec3 d = fetch(source, width, height, uv, glm::vec2(-2.0f, 0.0f), prefilterFirst);
            const glm::vec3 f = fetch(source, width, height, uv, glm::vec2(2.0f, 0.0f), prefilterFirst);
            const glm::vec3 h = fetch(source, width, height, uv, glm::vec2(0.0f, -2.0f), prefilterFirst);
            const glm::vec3 j = fetch(source, width, height, uv, glm::vec2(-1.0f, 1.0f), prefilterFirst);
            const glm::vec3 k = fetch(source, width, height, uv, glm::vec2(1.0f, 1.0f), prefilterFirst);
            const glm::vec3 l = fetch(source, width, height, uv, glm::vec2(-1.0f, -1.0f), prefilterFirst);
            const glm::vec3 m = fetch(source, width, height, uv, glm::vec2(1.0f, -1.0f), prefilterFirst);
            out[static_cast<size_t>(y) * outWidth + x] =
                e * 0.125f + (a + c + g + i) * 0.03125f + (b + d + f + h) * 0.0625f + (j + k + l + m) * 0.125f;
        }
    }
    return out;
}

namespace {

// 帐篷核 3×3：中心 4、边 2、角 1，除以 16
glm::vec3 tent(const Image& image, uint32_t width, uint32_t height, const glm::vec2& uv) {
    const glm::vec2 texel(1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height));
    glm::vec3 sum(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const float weight = (dx == 0 ? 2.0f : 1.0f) * (dy == 0 ? 2.0f : 1.0f);
            sum += weight * sampleBilinear(image, width, height, uv + glm::vec2(static_cast<float>(dx), static_cast<float>(dy)) * texel);
        }
    }
    return sum / 16.0f;
}

} // namespace

Image upsample(const Image& lower, uint32_t lowerWidth, uint32_t lowerHeight,
               const Image& same, uint32_t width, uint32_t height) {
    Image out(static_cast<size_t>(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const glm::vec2 uv((static_cast<float>(x) + 0.5f) / static_cast<float>(width),
                               (static_cast<float>(y) + 0.5f) / static_cast<float>(height));
            out[static_cast<size_t>(y) * width + x] =
                tent(lower, lowerWidth, lowerHeight, uv) + same[static_cast<size_t>(y) * width + x];
        }
    }
    return out;
}

glm::vec3 compose(const glm::vec3& scene, const Image& bloom, uint32_t width, uint32_t height, const glm::vec2& uv,
                  const Config& config) {
    return scene + config.strength * tent(bloom, width, height, uv);
}

vk::Extent2D levelExtent(vk::Extent2D scene, size_t level) {
    const auto halve = [](uint32_t v) { return std::max<uint32_t>(1u, v / 2u); };
    vk::Extent2D extent{ std::max<uint32_t>(1u, scene.width / 4u), std::max<uint32_t>(1u, scene.height / 4u) };
    for (size_t i = 0; i < level; ++i) {
        extent.width = halve(extent.width);
        extent.height = halve(extent.height);
    }
    return extent;
}

} // namespace post

PostChain::PostChain(O5MDevice& device, vk::Extent2D sceneExtent, vk::Sampler sampler, uint32_t frameSlots,
                     const std::vector<vk::ImageView>& sceneViews)
    : m_descriptors(device) {
    if (frameSlots == 0 || sceneViews.size() < frameSlots) {
        throw std::runtime_error("PostChain：帧槽数和场景图的视图对不上");
    }
    constexpr size_t kCount = kDownLevels + kUpLevels;
    // eTransferSrc 只给测试用（把各级小图拷回来对 CPU 的实现）
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled |
                                      vk::ImageUsageFlagBits::eTransferSrc;
    // 两套布局，都是 fragment 阶段的 combined image sampler：一张图的（和神经纹理的布局相同），两张图的
    const DescriptorSetLayoutHandle single = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
    } });
    const DescriptorSetLayoutHandle pair = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 1, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    m_images.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        std::array<Image, kCount> images;
        for (size_t level = 0; level < kCount; ++level) {
            const vk::Extent2D extent = post::levelExtent(sceneExtent, level < kDownLevels ? level : level - kDownLevels);
            images[level].extent = extent;
            images[level].image = device.createImage2D(kFormat, extent, 1, vk::ImageTiling::eOptimal, usage,
                                                        vk::MemoryPropertyFlagBits::eDeviceLocal);
            images[level].view = device.createImageView2D(*images[level].image.first, kFormat);
        }
        m_images.push_back(std::move(images));
    }

    // 描述符集：每槽 4 张只有一张图的（down0 到 down3，每级是下一级降采样的源；down0 的那一张只在这一对里是绑定 1）、
    // 3 张两张图的（升采样的输入）、1 张两张图的（合成的输入）
    const uint32_t singleCount = frameSlots * static_cast<uint32_t>(kDownLevels);
    const uint32_t pairCount = frameSlots * static_cast<uint32_t>(kUpLevels + 1);
    const std::vector<DescriptorSet> singleSets = m_descriptors.allocate(single, singleCount);
    const std::vector<DescriptorSet> pairSets = m_descriptors.allocate(pair, pairCount);
    m_compositeSets.reserve(frameSlots);
    const auto write = [&](const DescriptorSet& set, uint32_t binding, const vk::raii::ImageView& view) {
        m_descriptors.writeImage(set, binding, vk::DescriptorType::eCombinedImageSampler, *view, sampler);
    };
    size_t nextSingle = 0, nextPair = 0;
    for (uint32_t i = 0; i < frameSlots; ++i) {
        std::array<Image, kCount>& images = m_images[i];
        for (size_t level = 0; level < kDownLevels; ++level) {
            images[level].set = singleSets[nextSingle++];
            write(images[level].set, 0, images[level].view);
        }
        // up[i] 的输入：小一级的图（up[i + 1]，最后一级是 down 的末尾）和同尺寸的 down[i]
        for (size_t iUp = 0; iUp < kUpLevels; ++iUp) {
            const size_t upIndex = kDownLevels + iUp;
            const size_t lowerIndex = iUp + 1 < kUpLevels ? kDownLevels + iUp + 1 : kDownLevels - 1;
            images[upIndex].pairSet = pairSets[nextPair++];
            write(images[upIndex].pairSet, 0, images[lowerIndex].view);
            write(images[upIndex].pairSet, 1, images[iUp].view);
        }
        m_compositeSets.push_back(pairSets[nextPair++].set);
        m_descriptors.writeImage(pairSets[nextPair - 1], 0, vk::DescriptorType::eCombinedImageSampler, sceneViews[i], sampler);
        write(pairSets[nextPair - 1], 1, images[kDownLevels].view);
    }
}

PostChain::Slot PostChain::slot(size_t frameSlot) const {
    const std::array<Image, kDownLevels + kUpLevels>& images = m_images[frameSlot % m_images.size()];
    Slot s;
    const auto level = [](const Image& image, bool pair) {
        return Level{ .image = *image.image.first, .view = *image.view, .extent = image.extent,
                      .set = pair ? vk::DescriptorSet(nullptr) : image.set.set,
                      .pairSet = pair ? image.pairSet.set : vk::DescriptorSet(nullptr) };
    };
    for (size_t i = 0; i < kDownLevels; ++i) {
        s.down[i] = level(images[i], false);
    }
    for (size_t i = 0; i < kUpLevels; ++i) {
        s.up[i] = level(images[kDownLevels + i], true);
    }
    s.compositeSet = m_compositeSets[frameSlot % m_compositeSets.size()];
    return s;
}
