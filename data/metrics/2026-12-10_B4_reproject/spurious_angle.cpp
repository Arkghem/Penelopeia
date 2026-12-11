// 12 月 11 日的发现：帧的位姿带着 float32 的噪声时，用矩阵的迹算转角会量出 0.02 度上下的假转角，
// 越过重投影的门槛（0.01 度），转向结束以后每拍白重采样一次。
// 这里把 camera_test 第 6 项回归块里的那组位姿重算一遍：旧的迹公式（traceDeg）和现在的 cam::rotationDeg
// 各量出多大的转角。编译和运行的办法见同目录的 spurious_angle.txt。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <glm/gtc/quaternion.hpp>
#include "camera/Camera.h"
#include "net/Wire.h"

static glm::dmat4 level(double yawDeg, double pitchDeg) {
    return glm::dmat4(glm::rotate(glm::dmat4(1.0), glm::radians(yawDeg), glm::dvec3(0, 1, 0))
                    * glm::rotate(glm::dmat4(1.0), glm::radians(-pitchDeg), glm::dvec3(1, 0, 0)));
}
static double traceDeg(const glm::dmat3& r) {
    const double c = std::clamp((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0, -1.0, 1.0);
    return glm::degrees(std::acos(c));
}
int main() {
    constexpr int kSteps = 14;
    std::vector<glm::dmat4> path;
    for (int i = 0; i <= kSteps; ++i) path.push_back(level(-6.0 * i / kSteps, 8.0 * i / kSteps));
    const glm::dmat4 rest = path.back();
    double oldWorst = 0.0, newWorst = 0.0; int patterns = 0, oldFail = 0;
    for (int a = 1; a < kSteps; ++a) for (int b = a; b < kSteps; ++b) for (int c = b; c < kSteps; ++c) {
        glm::dmat4 frame(1.0); int start = 0;
        for (const int end : { a, b, c, kSteps }) {
            glm::dmat4 rel = glm::inverse(path[start]) * path[end];
            float flat[16]; cam::toRowMajor(rel, flat);
            for (int col = 0; col < 4; ++col) for (int row = 0; row < 4; ++row) rel[col][row] = flat[row * 4 + col];
            frame = frame * rel; start = end;
        }
        ++patterns;
        const glm::dmat3 rel = glm::inverse(glm::dmat3(frame)) * glm::dmat3(rest);
        const double o = traceDeg(rel), n = cam::rotationDeg(rel);
        oldWorst = std::max(oldWorst, o); newWorst = std::max(newWorst, n);
        oldFail += o >= 1e-5;
    }
    std::printf("%d 种落点：旧的迹公式 最大的假转角 %.6f 度（%d 种超过 10⁻⁵ 度）；新公式 %.2e 度\n", patterns, oldWorst, oldFail, newWorst);
}
