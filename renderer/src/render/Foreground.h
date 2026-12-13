#pragma once

// 前景（C1）：客户端坐标里的三维信标，画在神经背景上（提案第三版，路线图的 C1）。
//
// 两层世界：信标的位置是客户端的几何，精确；背景是引擎出的画面，不承诺几何。两层只在一处相接：
// 背景的朝向跟着客户端的相机（重投影，camera/Reproject.h），信标按同一个相机、同一份内参投影。
// 调用方给“背景此刻对应的相机”：这一拍重投影了，背景是帧的朝向右乘实际转过去的旋转（钳制时只转了
// 一部分），位置是玩家此刻的；没重投影，背景就是上屏那一帧的朝向。取错了，转向时信标和背景朝相反的
// 方向错开。camera/Reproject.h 的 foregroundCamera 给的就是这个。
//
// 投影是针孔模型，和重投影同一条：
//   像素 (u, v) = (fx·x/z + cx, fy·y/z + cy)，(x, y, z) 是相机坐标，OpenCV 轴：x 右、y 下、z 前。
// 内参按 832x464 给（引擎的场景目录），画的时候按绘制区域的大小缩放。连续坐标 u 对应视口的左边缘 0 到
// 右边缘宽，像素中心在 +0.5。
//
// 深度图只在信标之间起作用：神经背景没有深度，不做遮挡（要等单目深度，可选项）。半透明的信标由远及近画。
//
// 着色简单，是为了能对拍：柱身是漫反射加一圈边缘的光，顶部一圈亮带随时间呼吸。常量在 fg::light 和
// shade 里，片元着色器（Foreground.cpp）照它写，改一处要改另一处。颜色按线性给，写进 sRGB 的目标图时
// 由固定功能编码。

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>
#include <glm/glm.hpp>

#include "RHI/O5MDevice.h"
#include "RHI/O5MPipeline.h"
#include "Resources/O5MShaderResource.h"
#include "camera/Reproject.h"

namespace fg {

// 深度附件的格式。合成通道里带着深度附件，同一个 rendering 里绑的管线都要按它建（动态渲染的要求）：
// 背景的全屏管线、这里的管线、HUD 给 Dear ImGui 建的管线。
constexpr vk::Format kDepthFormat = vk::Format::eD32Sfloat;

// 平面不被裁掉的最小深度（u）。近处没有东西要画，取一个小数。
constexpr double kNear = 0.05;

// 一个信标：一根上细下粗的柱子。位置和尺寸在客户端坐标里（u），y 向下，所以柱子从 position 往 −y 长。
struct Beacon {
    glm::dvec3 position{ 0.0 };               // 底面的中心
    double height = 6.0;                      // 多高
    double halfWidth = 0.35;                  // 底面的半宽；顶面是它的 kTopScale 倍
    glm::vec3 color{ 1.0f, 0.72f, 0.25f };    // 线性的颜色
    float alpha = 1.0f;                       // 不透明度；不大于 0 时不画
    float glow = 0.5f;                        // 顶部亮带的亮度，0 到 1
};

constexpr double kTopScale = 0.4;             // 顶面的半宽是底面的多少

// 投影用的相机：c2w，和信标在同一套坐标里。
struct Camera {
    glm::dmat4 c2w{ 1.0 };
    cam::Intrinsics intrinsics = cam::kLakeIntrinsics;   // 按 832x464 给
};

// 世界坐标的一点在 width x height 的绘制区域上的位置：连续的像素坐标 (u, v) 和相机里的深度（u）。
// 点在相机背后（或太平面之前）时返回空。
std::optional<glm::dvec3> project(const Camera& camera, const glm::dvec3& world, uint32_t width, uint32_t height);

// 信标的八个角：底面四个（x、z 取 ±halfWidth），顶面四个（±halfWidth·kTopScale，y 减 height）。
std::array<glm::dvec3, 8> corners(const Beacon& beacon);

// 光的方向（世界坐标，y 向下，指向光源）：从左上方、偏玩家起步时的背后照过来。
glm::vec3 light(void);

// 片元着色器的 CPU 版本，给测试对拍。normal 是世界坐标里的法线（模型坐标的轴和世界坐标对齐），
// toCamera 是从这个点指向光心的方向，height 是模型坐标里的 0 到 1，返回线性的颜色。
glm::vec3 shade(const glm::vec3& color, const glm::vec3& normal, const glm::vec3& toCamera,
                double height, float glow);

} // namespace fg

// 画信标的那一套：着色器、管线、顶点缓冲。深度图不在这里（render/DepthTarget.h），由合成通道带进 rendering。
class Foreground {
public:
    // targetFormat 是目标图（交换链的后台缓冲或离屏目标）的格式。
    Foreground(O5MDevice& device, vk::Format targetFormat);

    Foreground(const Foreground&) = delete;
    Foreground& operator=(const Foreground&) = delete;

    // 在 Composer 合成通道的 rendering 里、背景之后调用。rect 是保持宽高比的绘制矩形（目标图的像素），
    // 视口和裁剪要已经设成它。beacons 按需要排，调用方不必排序。
    // 不是 const：o-5M 的管线绑定要非 const 的管线。
    void record(vk::raii::CommandBuffer& cmd, const fg::Camera& camera, const vk::Rect2D& rect,
                const std::vector<fg::Beacon>& beacons);

private:
    struct Vertex {
        glm::vec3 position;   // 模型坐标：x、z 在 −1 到 1 之间，y 从 0（底）到 1（顶）
        glm::vec3 normal;     // 模型坐标
    };

    static std::vector<Vertex> makePylon();

    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> m_vertices = { nullptr, nullptr };
    uint32_t m_vertexCount = 0;
    O5MPipeline m_pipeline;
};
