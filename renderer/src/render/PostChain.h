#pragma once

// 后处理链（C20）：泛光的 7 张小图（每个帧槽一套）和它们的描述符集；CPU 版的数学给测试对拍。
//
// 输入是场景图（render/SceneTarget.h，RGBA16F，线性）。通道在 Composer::draw 里录：
//   降采样 down0 到 down3：场景图 → 1/4 → 1/8 → 1/16 → 1/32，每级 13 点；down0 的采样点先过软阈值
//   升采样 up2 到 up0：小一级的图按帐篷核放大，加到同尺寸的降采样图上（up2 = 帐篷(down3) + down2，依次）
//   合成：场景 + 强度 × 帐篷(up0)，色调映射（PBR Neutral 的高光压缩，0.76 以下原样），写到 sRGB 的目标图
// 各级小图预先建好、每拍导入渲染图，和场景图一样；同时在飞的帧各用自己的帧槽。换了目标图的大小就整个重建。
//
// 着色器和下面的 CPU 版是同一套采样：输出像素中心的 uv 落在源图上的位置是 uv × 源图的尺寸，像素中心在 +0.5，
// 采样器是线性过滤、边缘夹住（CLAMP_TO_EDGE）。改一处要改另一处。

#include <array>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <glm/glm.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"

namespace post {

struct Config {
    float threshold = 0.8f;    // 软阈值的起点，线性的亮度
    float knee = 0.4f;         // 软阈值的膝有多宽
    float strength = 0.15f;    // 泛光加到场景上的比例
    bool toneMap = true;       // 合成时做不做色调映射（--no-tonemap 关：背景是 8 位的视频、最大的分量已经到 1，
                               // 色调映射会把它最亮的那一半压掉最多 14 个灰阶，12 月 15 日试跑量到的）
};

// 软阈值（Call of Duty 的泛光）作用在一种颜色上的结果：亮度的 threshold − knee 以下是 0，threshold 以上原样，
// 中间是二次的过渡。按亮度算出“留下几分”，三种颜色一起乘
glm::vec3 prefilter(const glm::vec3& linear, const Config& config);

// 色调映射：Khronos 的 PBR Neutral 的高光压缩（Apache 2.0，github.com/KhronosGroup/ToneMapping，
// PBR_Neutral/pbrNeutral.glsl），照原式抄，去掉它减 offset 的那一步（那一步让 0.08 以上的像素整体暗 0.04）。
// 最大的分量不到 0.76 时原样返回
glm::vec3 toneMap(const glm::vec3& linear);

// ---- CPU 版的链，给测试对拍。图像是按行存的线性 RGB ----
using Image = std::vector<glm::vec3>;

// 线性过滤、边缘夹住的一次采样。uv 是输出像素中心在图里的位置（0 到 1），像素中心在 (i + 0.5) / 宽
glm::vec3 sampleBilinear(const Image& image, uint32_t width, uint32_t height, const glm::vec2& uv);

// 一级 13 点降采样。源图 w×h，输出 outW×outH（调用方按 levelExtent 给），首采样点要不要先过软阈值
Image downsample(const Image& source, uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight,
                 bool prefilterFirst, const Config& config);

// 一级升采样：小一级的图（帐篷核 3×3，中心 4、边 2、角 1）加同尺寸的降采样图，输出和降采样图一样大
Image upsample(const Image& lower, uint32_t lowerWidth, uint32_t lowerHeight,
               const Image& same, uint32_t width, uint32_t height);

// 合成：场景图的一个采样加上强度乘小一级的图的帐篷核
glm::vec3 compose(const glm::vec3& scene, const Image& bloom, uint32_t width, uint32_t height, const glm::vec2& uv,
                  const Config& config);

// 第 level 级降采样图的尺寸：四分之一，再逐级减半，至少 1
vk::Extent2D levelExtent(vk::Extent2D scene, size_t level);

} // namespace post

class PostChain {
public:
    // sceneViews 是每个帧槽的场景图的视图（SceneTarget::slot(i).colorView），合成通道的描述符集要它们
    PostChain(O5MDevice& device, vk::Extent2D sceneExtent, vk::Sampler sampler, uint32_t frameSlots,
              const std::vector<vk::ImageView>& sceneViews);
    PostChain(const PostChain&) = delete;
    PostChain& operator=(const PostChain&) = delete;

    static constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;
    static constexpr size_t kDownLevels = 4;    // 1/4、1/8、1/16、1/32
    static constexpr size_t kUpLevels = 3;      // 1/16、1/8、1/4

    struct Level {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Extent2D extent{};
        vk::DescriptorSet set = nullptr;         // 降采样的图：指向它自己的一张图的描述符集（下一级降采样读它）
        vk::DescriptorSet pairSet = nullptr;     // 升采样的图：binding 0 是小一级的图，binding 1 是同尺寸的降采样图
    };

    struct Slot {
        std::array<Level, kDownLevels> down;
        std::array<Level, kUpLevels> up;
        vk::DescriptorSet compositeSet = nullptr;    // binding 0 是场景图，binding 1 是 up[0]
    };

    Slot slot(size_t frameSlot) const;

private:
    struct Image {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
        vk::Extent2D extent{};
        DescriptorSet set;
        DescriptorSet pairSet;
    };
    O5MDescriptorAllocator m_descriptors;
    std::vector<std::array<Image, kDownLevels + kUpLevels>> m_images;    // 前 kDownLevels 张是降采样，后 kUpLevels 张是升采样
    std::vector<vk::DescriptorSet> m_compositeSets;
};
