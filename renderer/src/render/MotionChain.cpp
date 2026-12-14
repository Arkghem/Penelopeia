#include "render/MotionChain.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace motion {

glm::vec2 backgroundVelocity(const glm::dmat3& openToNow, const cam::Intrinsics& k, const glm::vec2& pixel, bool rotating) {
    if (!rotating) {
        return glm::vec2(0.0);
    }
    const glm::vec3 now((pixel.x - k.cx) / k.fx, (pixel.y - k.cy) / k.fy, 1.0);
    const glm::vec3 open = glm::transpose(openToNow) * now;      // 现在的相机坐标 → 那时的相机坐标
    if (open.z <= 1e-6) {
        return glm::vec2(0.0);
    }
    return glm::vec2(k.fx * open.x / open.z + k.cx, k.fy * open.y / open.z + k.cy) - pixel;
}

float jitter(uint32_t x, uint32_t y, uint32_t beat, uint32_t i) {
    uint32_t h = x * 1973u + y * 9277u + beat * 26699u + i * 31337u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

} // namespace motion

// 模糊通道的片元着色器。顶点着色器是 Composer 的全屏三角形。和上面的 CPU 版是同一套采样，改一处要改另一处。
const char* kMotionFrag = R"GLSL(
#version 450
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uScene;
layout(set = 0, binding = 1) uniform sampler2D uDepth;
layout(set = 1, binding = 0) uniform Motion {
    mat4 camToBaseNow;
    mat4 baseToCamOpen;
    mat4 baseToBodyNow;
    mat4 bodyToBaseOpen;
} motion;

layout(push_constant) uniform Push {
    vec4 k;         // fx fy cx cy
    vec4 size;      // 宽、高、拍号、采样点数
    vec4 params;    // 位移的上限、近平面、背景转没转、无人机动没动
    vec4 r0; vec4 r1; vec4 r2;    // “快门打开时”的相机 → “现在”的相机的旋转，三列
} pc;

float jitter(uint x, uint y, uint beat, uint i) {
    uint h = x * 1973u + y * 9277u + beat * 26699u + i * 31337u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return float(h & 0xFFFFFFu) / 16777216.0;
}

void main() {
    vec2 p = gl_FragCoord.xy;
    float depth = texelFetch(uDepth, ivec2(int(p.x), int(p.y)), 0).r;
    vec2 velocity = vec2(0.0);
    if (depth < 1.0) {
        if (pc.params.w > 0.5) {
            float z = pc.params.y / (1.0 - depth);
            vec3 dir = vec3((p.x - pc.k.z) / pc.k.x, (p.y - pc.k.w) / pc.k.y, 1.0);
            vec4 baseNow = motion.camToBaseNow * vec4(dir * z, 1.0);
            vec4 local = motion.baseToBodyNow * baseNow;
            vec4 baseOpen = motion.bodyToBaseOpen * local;
            vec3 camOpen = (motion.baseToCamOpen * vec4(baseOpen.xyz, 1.0)).xyz;
            if (camOpen.z > 1e-4) {
                velocity = vec2(pc.k.x * camOpen.x / camOpen.z + pc.k.z, pc.k.y * camOpen.y / camOpen.z + pc.k.w) - p;
            }
        }
    } else if (pc.params.z > 0.5) {
        vec3 now = vec3((p.x - pc.k.z) / pc.k.x, (p.y - pc.k.w) / pc.k.y, 1.0);
        vec3 open = transpose(mat3(pc.r0.xyz, pc.r1.xyz, pc.r2.xyz)) * now;
        if (open.z > 1e-6) {
            velocity = vec2(pc.k.x * open.x / open.z + pc.k.z, pc.k.y * open.y / open.z + pc.k.w) - p;
        }
    }
    float len = length(velocity);
    if (len > pc.params.x) {
        velocity *= pc.params.x / len;
    }
    if (dot(velocity, velocity) < 1e-12) {
        outColor = texelFetch(uScene, ivec2(int(p.x), int(p.y)), 0);
        return;
    }
    uint samples = uint(pc.size.w + 0.5);
    uint beat = uint(pc.size.z + 0.5);
    vec3 sum = vec3(0.0);
    for (uint i = 0u; i < 64u; ++i) {
        if (i >= samples) {
            break;
        }
        float t = (float(i) + jitter(uint(p.x), uint(p.y), beat, i)) / float(samples);
        sum += texture(uScene, (p + velocity * t) / pc.size.xy).rgb;
    }
    outColor = vec4(sum / float(samples), 1.0);
}
)GLSL";

post::Image motionBlur(const post::Image& scene, uint32_t width, uint32_t height, const glm::dmat3& openToNow,
                       const cam::Intrinsics& k, uint32_t beat, const motion::Config& config, bool rotating, bool droneMoving,
                       const std::function<std::optional<glm::vec2>(uint32_t x, uint32_t y)>& droneVelocity) {
    post::Image out(static_cast<size_t>(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const glm::vec2 pixel(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
            const std::optional<glm::vec2> drone = droneMoving && droneVelocity ? droneVelocity(x, y) : std::nullopt;
            glm::vec2 velocity = drone.has_value() ? *drone : motion::backgroundVelocity(openToNow, k, pixel, rotating);
            const float len = glm::length(velocity);
            if (len > config.maxPx) {
                velocity *= config.maxPx / len;
            }
            if (glm::dot(velocity, velocity) < 1e-12f) {
                out[static_cast<size_t>(y) * width + x] = scene[static_cast<size_t>(y) * width + x];
                continue;
            }
            glm::vec3 sum(0.0f);
            for (uint32_t i = 0; i < config.samples; ++i) {
                const float t = (static_cast<float>(i) + motion::jitter(x, y, beat, i)) / static_cast<float>(config.samples);
                const glm::vec2 q = (pixel + velocity * t) / glm::vec2(static_cast<float>(width), static_cast<float>(height));
                sum += post::sampleBilinear(scene, width, height, q);
            }
            out[static_cast<size_t>(y) * width + x] = sum / static_cast<float>(config.samples);
        }
    }
    return out;
}

MotionChain::MotionChain(O5MDevice& device, vk::Extent2D extent, vk::Sampler sceneSampler, uint32_t frameSlots,
                         const std::vector<vk::ImageView>& sceneViews, const std::vector<vk::ImageView>& depthViews)
    : m_descriptors(device),
      m_depthSampler(device.getDevice(), [] {
          vk::SamplerCreateInfo info;
          info.setMagFilter(vk::Filter::eNearest).setMinFilter(vk::Filter::eNearest)
              .setMipmapMode(vk::SamplerMipmapMode::eNearest)
              .setAddressModeU(vk::SamplerAddressMode::eClampToEdge)
              .setAddressModeV(vk::SamplerAddressMode::eClampToEdge)
              .setAddressModeW(vk::SamplerAddressMode::eClampToEdge);
          return info;
      }()) {
    if (frameSlots == 0 || sceneViews.size() < frameSlots || depthViews.size() < frameSlots) {
        throw std::runtime_error("MotionChain：帧槽数和场景图、深度图的视图对不上");
    }
    // 三套布局，都是 fragment 阶段的：两张图的（场景图和深度图，和 Composer 的两张图的布局相同）、一张图的（和神经纹理的
    // 布局相同，泛光的第 0 级和合成通道读模糊图用）、一个 uniform buffer 的
    const DescriptorSetLayoutHandle pair = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
        BindingDesc{ .binding = 1, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
    } });
    const DescriptorSetLayoutHandle single = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eCombinedImageSampler, .stages = vk::ShaderStageFlagBits::eFragment },
    } });
    const DescriptorSetLayoutHandle uniform = m_descriptors.createLayout(DescriptorSetLayoutDesc{ {
        BindingDesc{ .binding = 0, .type = vk::DescriptorType::eUniformBuffer, .stages = vk::ShaderStageFlagBits::eFragment },
    } });

    // eTransferSrc 只给测试用（把模糊图拷回来对 CPU 的实现）
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled |
                                      vk::ImageUsageFlagBits::eTransferSrc;
    m_images.reserve(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Image image;
        image.extent = extent;
        image.image = device.createImage2D(kFormat, extent, 1, vk::ImageTiling::eOptimal, usage,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
        image.view = device.createImageView2D(*image.image.first, kFormat);
        image.uniforms = device.createBuffer(sizeof(MotionUniforms), vk::BufferUsageFlagBits::eUniformBuffer,
                                             vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        m_images.push_back(std::move(image));
    }

    const std::vector<DescriptorSet> pairSets = m_descriptors.allocate(pair, frameSlots);
    const std::vector<DescriptorSet> singleSets = m_descriptors.allocate(single, frameSlots);
    const std::vector<DescriptorSet> uniformSets = m_descriptors.allocate(uniform, frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        Image& image = m_images[i];
        image.inputSet = pairSets[i];
        m_descriptors.writeImage(image.inputSet, 0, vk::DescriptorType::eCombinedImageSampler, sceneViews[i], sceneSampler);
        m_descriptors.writeImage(image.inputSet, 1, vk::DescriptorType::eCombinedImageSampler, depthViews[i], *m_depthSampler);
        image.outputSet = singleSets[i];
        m_descriptors.writeImage(image.outputSet, 0, vk::DescriptorType::eCombinedImageSampler, *image.view, sceneSampler);
        image.uniformSet = uniformSets[i];
        m_descriptors.writeBuffer(image.uniformSet, 0, vk::DescriptorType::eUniformBuffer,
                                 BufferBinding{ *image.uniforms.first, 0, sizeof(MotionUniforms) });
    }
}

MotionChain::Slot MotionChain::slot(size_t frameSlot) const {
    const Image& image = m_images[frameSlot % m_images.size()];
    return Slot{
        .image = *image.image.first,
        .view = *image.view,
        .extent = image.extent,
        .inputSet = image.inputSet.set,
        .uniformSet = image.uniformSet.set,
        .outputSet = image.outputSet.set,
    };
}

void MotionChain::setUp(size_t frameSlot, const MotionUniforms& uniforms) {
    Image& image = m_images[frameSlot % m_images.size()];
    void* mapped = image.uniforms.second.mapMemory(0, sizeof(MotionUniforms));
    std::memcpy(mapped, &uniforms, sizeof(MotionUniforms));
    image.uniforms.second.unmapMemory();
}

std::vector<vk::ImageView> MotionChain::views(void) const {
    std::vector<vk::ImageView> out;
    out.reserve(m_images.size());
    for (const Image& image : m_images) {
        out.push_back(*image.view);
    }
    return out;
}
