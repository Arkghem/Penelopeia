#pragma once

// 动态模糊（C20 的后半）：每个帧槽一张 RGBA16F 的模糊图（和场景图一样大）、描述符集和一拍的参数；CPU 版的数学给测试对拍。
//
// 位置：场景通道之后、泛光之前，在线性的 HDR 上做（泛光和色调映射跟在后面，读的是这张模糊图）。
//
// 位移 v 的定义：这一点在快门打开时的屏幕位置减去现在的（“从哪里拖过来”）。曝光期间经过像素 p 的是现在位于
// p − v·s（s 从 0 到 1）的点，所以每个输出像素在现在的画面里沿位移的反方向取 N 个点平均（N 是 samples，每点用像素和
// 拍号的哈希抖动，去条带），采样器是线性过滤、边缘夹住；位移有上限（maxPx），超了按比例缩。
//
// 位移从哪里来：
//   背景  没有深度，只做旋转：相机从“快门打开时”转到“现在”的相对旋转 R（MotionPush 的 r0、r1、r2），像素的射线转回
//         那时的相机再投回屏幕，差就是位移（motion::backgroundVelocity）。平移不做。纯旋转下位移和深度无关，所以相机
//         转的时候无人机上的点也用它。
//   无人机 不另写速度图。场景通道的深度图就是它的掩膜（背景不写深度，是 1.0）：从深度反推这一点在相机里的位置，换到
//         机体的坐标（这一拍的机体位姿），按“快门打开时”的机体位姿放回去，再用那时的相机投影一次（MotionUniforms，
//         motion::droneVelocity）。
//   拖影  无人机身后（运动的反方向）的背景像素在曝光期间被它盖过，也要采到它。现在位于 q 的点在 s 时经过 p 的条件
//         是 q = p − v·s，所以背景的像素也是沿位移的反方向找：先按机体中心的位移（MotionUniforms 的 centre）猜一个落点，
//         没落在无人机上再按它的两倍猜一次（离相机近的部分在屏幕上走得比中心快，快不到一倍）；落在无人机上就用那一点
//         自己的位移再算一次，还在无人机上才采它。
//
// 着色器和下面的 CPU 版是同一套采样，改一处要改另一处。
//
// 图预先建好、每拍导入渲染图，和场景图一样；同时在飞的帧各用自己的帧槽。换了目标图的大小就整个重建。

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <glm/glm.hpp>

#include "RHI/O5MDescriptorAllocator.h"
#include "RHI/O5MDevice.h"
#include "camera/Reproject.h"
#include "render/PostChain.h"

namespace motion {

// 拖影不到半个像素的拍不做模糊，整拍原样拷贝（逐字节不变）：这么小的位移只是在重新采样，看不出拖影，却会让
// 悬停、巡航时相机的微小晃动把整幅背景都改掉（12 月 15 日的数据里匀速巡航时开和关差了上百万个像素）。转动的门槛
// 按它换算成度：atan(kMinStreakPx / fx)；机体挪动的门槛是它在机体那么远的距离上对应的长度
constexpr float kMinStreakPx = 0.5f;

struct Config {
    float shutterDeg = 180.0f;    // 快门的角度：180 是两拍之间的一半；0 是关
    uint32_t samples = 8;         // 沿拖影取几个点
    float maxPx = 40.0f;          // 位移的上限（像素），超了按比例缩
};

// 相机从“快门打开时”转到“现在”的旋转：把那时的相机坐标换到现在的相机坐标。像素 pixel（连续坐标，像素中心在 +0.5）上
// 的射线转到那时的相机里再投回屏幕，和 pixel 的差就是这一点从哪里拖过来。射线的 z 不是正的时是 0。
// rotating 是假时一律是 0（转角不到门槛的那一拍整拍原样拷贝，逐字节不变）
glm::vec2 backgroundVelocity(const glm::dmat3& openToNow, const cam::Intrinsics& k, const glm::vec2& pixel, bool rotating);

// 像素 (x, y)、拍号 beat、第 i 个采样点的抖动，[0, 1)。GLSL 里是同一个哈希
float jitter(uint32_t x, uint32_t y, uint32_t beat, uint32_t i);

} // namespace motion

// push constant：六个 vec4（96 字节，在规范保证的 128 字节以内）
struct MotionPush {
    glm::vec4 k{ 1.0f, 1.0f, 0.0f, 0.0f };    // fx fy cx cy，目标图的像素单位，主点已经加上绘制矩形左上角的偏移
    glm::vec4 size{ 1.0f, 1.0f, 0.0f, 8.0f }; // 目标图的宽、高、拍号（抖动用）、采样点数
    glm::vec4 params{ 40.0f, 0.05f, 0.0f, 0.0f }; // 位移的上限（像素）、近平面（u，和 Drone 的一样）、背景转没转、无人机动没动
    glm::vec4 r0{ 1.0f, 0.0f, 0.0f, 0.0f };    // “快门打开时”的相机 → “现在”的相机的旋转，三列
    glm::vec4 r1{ 0.0f, 1.0f, 0.0f, 0.0f };
    glm::vec4 r2{ 0.0f, 0.0f, 1.0f, 0.0f };
};
static_assert(sizeof(MotionPush) == 96);

// 无人机的位移要的四张矩阵（基准是上屏那一帧所属那一轮的；无人机画的时候用的相机、机体的缩放都和 Drone::record 一样）
struct MotionUniforms {
    glm::mat4 camToBaseNow{ 1.0f };     // 这一刻的相机 → 基准
    glm::mat4 baseToCamOpen{ 1.0f };    // 基准 → 快门打开时的相机
    glm::mat4 baseToBodyNow{ 1.0f };    // 基准 → 这一刻的机体（米；Drone::record 的机体矩阵的逆）
    glm::mat4 bodyToBaseOpen{ 1.0f };   // 快门打开时的机体（米） → 基准
    glm::vec4 centre{ 0.0f };           // xy：机体中心（原点）的位移（像素，没有按上限缩），给背景的拖影当第一步的猜测
};
static_assert(sizeof(MotionUniforms) == 272);

namespace motion {

// 着色器里无人机那一段的 CPU 版：像素 pixel（连续坐标）上深度是 depth 的点，在快门打开时的屏幕位置减去现在的位置。
// 内参 k 和 near 跟 push constant 里的是同一套（k 按目标图的像素）。射线转到相机后面时是空
std::optional<glm::vec2> droneVelocity(const MotionUniforms& uniforms, const cam::Intrinsics& k, const glm::vec2& pixel,
                                       float depth, float near);
// 机体中心（原点）的位移，给 MotionUniforms::centre 用；射线转到相机后面时是 0
glm::vec2 centreVelocity(const MotionUniforms& uniforms, const cam::Intrinsics& k);

} // namespace motion

// 模糊通道的片元着色器（MotionChain.cpp；顶点着色器是 Composer 的全屏三角形）
extern const char* kMotionFrag;

// CPU 版的一拍，给测试对拍。scene 是场景图（线性 RGB，按行存），输出同样的一张。
// drone 是空指针时整幅都是背景；不是空指针时按它给的深度和位移做无人机那一段：
//   depth(像素)            这个像素的深度（着色器里是 texelFetch 深度图，连续坐标先夹到图里再取整）
//   velocity(像素, 深度)   无人机上的一点的位移（motion::droneVelocity）；背景是空
//   moving                 无人机动没动（MotionPush 的 params.w）；false 时无人机上的点也只用相机的旋转
//   centre、near           MotionUniforms 的 centre 和 push 里的近平面
// rotating 是假时背景的位移是 0（和着色器一样）。
struct DroneField {
    bool moving = false;
    glm::vec2 centre{ 0.0f };
    float near = 0.05f;
    std::function<float(const glm::vec2& pixel)> depth;
    std::function<std::optional<glm::vec2>(const glm::vec2& pixel, float depth)> velocity;
};
post::Image motionBlur(const post::Image& scene, uint32_t width, uint32_t height, const glm::dmat3& openToNow,
                       const cam::Intrinsics& k, uint32_t beat, const motion::Config& config, bool rotating,
                       const DroneField* drone);

class MotionChain {
public:
    // sceneViews、depthViews 是每个帧槽的场景图和深度图的视图（SceneTarget::slot(i).colorView、depthView）
    MotionChain(O5MDevice& device, vk::Extent2D extent, vk::Sampler sceneSampler, uint32_t frameSlots,
                const std::vector<vk::ImageView>& sceneViews, const std::vector<vk::ImageView>& depthViews);
    MotionChain(const MotionChain&) = delete;
    MotionChain& operator=(const MotionChain&) = delete;

    static constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;

    struct Slot {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Extent2D extent{};
        vk::DescriptorSet inputSet = nullptr;     // 模糊通道读的：binding 0 是场景图，binding 1 是深度图
        vk::DescriptorSet uniformSet = nullptr;   // 模糊通道读的：binding 0 是这一拍的 MotionUniforms
        vk::DescriptorSet outputSet = nullptr;    // 指向模糊图的一张图的描述符集（和神经纹理的布局相同，泛光的第 0 级和合成通道读它）
    };
    Slot slot(size_t frameSlot) const;

    // 写这一拍无人机的四张矩阵（在录这一拍的命令以前调用）
    void setUp(size_t frameSlot, const MotionUniforms& uniforms);

    // 模糊图的视图，每个帧槽一个。泛光和合成通道的描述符集要指向它们：这一拍模糊图就是它们眼里的“场景图”
    std::vector<vk::ImageView> views(void) const;

private:
    struct Image {
        std::pair<vk::raii::Image, vk::raii::DeviceMemory> image = { nullptr, nullptr };
        vk::raii::ImageView view = nullptr;
        vk::Extent2D extent{};
        DescriptorSet outputSet;
        DescriptorSet inputSet;
        DescriptorSet uniformSet;
        std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> uniforms = { nullptr, nullptr };
    };
    O5MDescriptorAllocator m_descriptors;
    vk::raii::Sampler m_depthSampler;
    std::vector<Image> m_images;
};
