#include "camera/Reproject.h"

#include <glm/gtc/quaternion.hpp>

#include "camera/Camera.h"

namespace cam {

std::optional<Warp> reproject(const glm::dmat4& frameC2w, const glm::dmat4& cameraC2w,
                              const ReprojectConfig& config) {
    const double asked = rotationBetweenDeg(frameC2w, cameraC2w);
    if (!(asked >= config.epsilonDeg)) {
        return std::nullopt;        // 差得太小：重采样一次反而不清楚
    }
    Warp w;
    w.askedDeg = asked;
    // A⁻¹·B：玩家相机里的方向换到帧相机里。帧的位姿带着 float32 的噪声，不是严格的旋转，所以旋转部分先
    // 归一到最接近的旋转，交给着色器的才是干净的。boundPose 绕同一个轴把转角限到上限，平移这里不用。
    glm::dmat4 relative = glm::inverse(frameC2w) * cameraC2w;
    relative = glm::dmat4(glm::dmat3(glm::normalize(glm::quat_cast(glm::dmat3(relative)))));
    const glm::dmat4 bounded = boundPose(relative, config.maxDeg);
    w.rotation = glm::dmat3(bounded);
    w.appliedDeg = rotationBetweenDeg(glm::dmat4(1.0), glm::dmat4(w.rotation));
    w.clamped = asked > config.maxDeg;
    return w;
}

std::optional<glm::dvec2> sourcePixel(const Warp& warp, const Intrinsics& k, const glm::dvec2& outPixel) {
    const glm::dvec3 ray((outPixel.x - k.cx) / k.fx, (outPixel.y - k.cy) / k.fy, 1.0);
    const glm::dvec3 inFrame = warp.rotation * ray;
    if (!(inFrame.z > 0.0)) {
        return std::nullopt;        // 这条射线在帧相机的背后
    }
    return glm::dvec2(k.fx * inFrame.x / inFrame.z + k.cx, k.fy * inFrame.y / inFrame.z + k.cy);
}

glm::dmat4 foregroundCamera(const glm::dmat4& frameC2w, const std::optional<Warp>& warp,
                            const glm::dvec3& cameraPosition) {
    // 帧相机里的方向换到“背景现在朝着的相机”里是 R_A⁻¹·R_B'，所以 R_B' = R_A·(R_A⁻¹·R_B')
    glm::dmat3 rotation(frameC2w);
    if (warp.has_value()) {
        rotation = rotation * warp->rotation;
    }
    glm::dmat4 c2w(rotation);
    c2w[3] = glm::dvec4(cameraPosition, 1.0);
    return c2w;
}

} // namespace cam
