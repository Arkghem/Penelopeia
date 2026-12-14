#pragma once

// 重投影（B4），只做旋转。上屏的这一帧是按相机 A 生成的，玩家此刻的相机在 B：把 A 的画面按 A→B 的
// 旋转重新采样，画面的方向一拍之内就跟上玩家，不用等下一个 chunk。纯旋转的重投影和场景的深度无关，
// 所以不需要深度；平移带来的视差不管，留给以后的代理深度。
//
// 数学是针孔模型，和引擎的 reference/wan/utils/cam_utils.py（get_plucker_embeddings）同一条：
//   1. 帧的像素 (u, v) 换成相机里的射线：d = ((u − cx)/fx, (v − cy)/fy, 1)。像素中心在 +0.5。
//   2. 两个朝向放在同一套基准里（c2w 的 3×3）：d_A = R_A⁻¹ · R_B · d_B。
//   3. 射线换回像素：(u, v) = (fx·x/z + cx, fy·y/z + cy)；z ≤ 0 是射线落在相机 A 的背后，无效。
// 三步合起来是单应 H = K·R_A⁻¹·R_B·K⁻¹。渲染器逐像素在片元着色器里算（render/Composer.cpp 的
// warp 通道），这里的 sourcePixel 是同一件事的 CPU 版本，给测试和对拍用。
//
// 方向的自检：向右转 θ（yaw 增加）时，画面中心的来源是 u = cx + fx·tan θ，也就是原画面向左移。
//
// 内参必须有：要把转角换成像素就得知道焦距。引擎从场景目录读 intrinsics.npy，按 832x480 标定，
// 再按生成的分辨率缩放（get_Ks_transformed：fx、cx 乘宽的比，fy、cy 乘高的比）。下面的常数取自
// 上游 examples/03（默认场景 lake，提交 89e8b7f，269 行全同），取回和换算的记录在
// data/metrics/2026-12-10_B4_reproject/intrinsics.txt。pod 上那份要到 GPU 会话 G3 才能对，
// 不对就用渲染器的 --intrinsics，或者改这里的常数。
//
// 纯数学：不开窗口，不用 GPU。

#include <cstdint>
#include <optional>

#include <glm/glm.hpp>

namespace cam {

// 针孔相机的内参，像素单位。像素中心在 +0.5，所以连续坐标 (cx, cy) 正对光轴。
struct Intrinsics {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

// 照引擎的规则（cam_utils.py 的 get_Ks_transformed）把内参从 fromWidth x fromHeight 换到 width x height。
constexpr Intrinsics scaledTo(const Intrinsics& k, double fromWidth, double fromHeight,
                              double width, double height) {
    const double scaleX = width / fromWidth;
    const double scaleY = height / fromHeight;
    return Intrinsics{ k.fx * scaleX, k.fy * scaleY, k.cx * scaleX, k.cy * scaleY };
}

// 默认场景 lake 的内参，832x464 上：水平 90°、竖直 60° 的针孔相机。
// 四个数是上游 examples/03/intrinsics.npy 第一行的原值（float32，832x480 上）。
constexpr Intrinsics kLakeIntrinsics = scaledTo(
    Intrinsics{ 415.529785f, 415.6922f, 415.777863f, 239.777786f }, 832.0, 480.0, 832.0, 464.0);

// 帧不是 832x464 时，把内参换到帧的尺寸上。
constexpr Intrinsics scaledTo(const Intrinsics& k, uint32_t width, uint32_t height) {
    return scaledTo(k, 832.0, 464.0, static_cast<double>(width), static_cast<double>(height));
}

struct ReprojectConfig {
    double maxDeg = 10.0;        // 位姿差的钳制：要转的角度超过它就只转这么多。C16（2026-12-14）从占位的 15 压到 10：
                                // 重投影只有旋转没有补全，转 10 度时偏航右边一条占宽的 16%、俯仰下面一条占高的 20%
    double epsilonDeg = 0.01;    // 比这小的差角不做重投影，免得白白重采样一次
};

struct Warp {
    glm::dmat3 rotation{ 1.0 };  // R_A⁻¹·R_B：玩家相机里的方向换成帧相机里的
    double askedDeg = 0.0;       // 需要盖住的角度
    double appliedDeg = 0.0;     // 钳制之后实际用的角度
    bool clamped = false;
};

// frameC2w：上屏的这一帧生成时相机的位姿；cameraC2w：玩家此刻的位姿。两者要在同一套基准里
// （EngineTrack.h 的 poseView 给的就是）。平移不参与。差角小于 epsilonDeg 时返回空：不用重投影。
std::optional<Warp> reproject(const glm::dmat4& frameC2w, const glm::dmat4& cameraC2w,
                              const ReprojectConfig& config = {});

// 输出帧里的像素 (u, v)（像素中心在 +0.5）取自源帧的哪个位置。射线落在源相机的背后时返回空；
// 落在源画面之外由调用方判断（和 0、画面的宽高比）。
std::optional<glm::dvec2> sourcePixel(const Warp& warp, const Intrinsics& k, const glm::dvec2& outPixel);

// 无人机（客户端的三维物体）按“背景此刻对应的相机”投影（render/Drone.h）。frameC2w：上屏的这一帧生成时的
// 相机；warp：这一拍实际做的重投影，空是没做；cameraPosition：玩家此刻的位置，和 frameC2w 在同一套基准里。
// 重投影了，背景的朝向是帧的朝向右乘实际转过去的旋转（钳制时只转了一部分）；没重投影，就是帧的朝向。
// 位置都用玩家此刻的：平移没有重投影，但无人机是客户端自己的东西，按玩家真实的位置画。
glm::dmat4 backgroundCamera(const glm::dmat4& frameC2w, const std::optional<Warp>& warp,
                            const glm::dvec3& cameraPosition);

} // namespace cam
