#pragma once

// 镜面环境光（C22）的立方图。CPU 上从神经帧画（paint），Drone 拿去上传成 samplerCube；sample() 给 CPU 的
// 对拍和测试。持久：这一轮里看到过的方向一直留着（covered 记录），没看到的用一阶模型（C19 的 env0/env1）补，
// 方向表按 GLSL 的 cubemap 面序和 uv 公式排（+X、−X、+Y、−Y、+Z、−Z；Vulkan 的 cube 采样和 GL 是同一套）。
// 预过滤是盒滤波的 mip 链（32 到 1，六级）：着色器按粗糙度取 lod = 粗糙度 × (级数 − 1)。是近似，正规的
// 预过滤按 GGX 重要性采样，报告里写明。
// 纯 CPU、不用 GPU、不开窗口，测试在 lighting_test。

#include <cstdint>
#include <glm/glm.hpp>

#include "camera/Reproject.h"

namespace light {

struct Estimate;         // ImageLight.h；paint 只拿引用，不用完整定义

struct SpecCube {
    static constexpr uint32_t kSize = 32;
    static constexpr int kLevels = 6;                     // 32、16、8、4、2、1

    // 每级每面一张，行优先；第 l 级的宽高是 kSize >> l，索引 [v * 宽 + u]
    glm::vec3 levels[kLevels][6][kSize * kSize] = {};
    bool covered[6][kSize * kSize] = {};                  // 只记最细的一级：这个方向这一轮里看到过没有
    uint64_t generation = 0;                              // 每画一次加一；reset 不清它（Drone 只在新的一代才上传）

    // 从一张神经帧画。rgba 是解码后的 8 位 sRGB，w×h，内参 k（流的像素），frameToBase 是这一帧相机→基准的
    // 旋转（OpenCV：x 右、y 下、z 前），sh 是这一帧解算的估计（没看到的方向用它的一阶模型补）
    void paint(const uint8_t* rgba, uint32_t w, uint32_t h, const cam::Intrinsics& k,
               const glm::dmat3& frameToBase, const Estimate& sh);

    // 重新起飞：覆盖的记录清掉（画面回到一阶模型，下一次 paint 生效）；已有的一级不动，反正会被重画
    void reset(void);

    // 采一个方向（基准的坐标，不用归一）：面内双线性、跨级按 lod（0 到 kLevels−1，整数部分两级之间线性混）。
    // 面的边缘不做跨面的无缝混（GPU 那边是无缝的），对拍取面上的中间
    glm::vec3 sample(const glm::vec3& direction, float lod) const;

    // 第 l 级一面的宽
    static uint32_t levelSize(int level) { return kSize >> level; }
};

}  // namespace light
