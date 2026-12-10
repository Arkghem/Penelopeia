#include "camera/Reproject.h"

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
    // A⁻¹·B：玩家相机里的方向换到帧相机里。boundPose 绕同一个轴把转角限到上限，平移这里不用
    const glm::dmat4 bounded = boundPose(glm::inverse(frameC2w) * cameraC2w, config.maxDeg);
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

} // namespace cam
