#include "camera/Camera.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/quaternion.hpp>

namespace cam {

namespace {

// 绕三个轴的旋转，元素和引擎的 _rotation_x、_rotation_y、_rotation_z 逐个对应。GLM 按列给。
glm::dmat3 rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

glm::dmat3 rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

glm::dmat3 rotZ(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return glm::dmat3(c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0);
}

// 引擎的 _bounded_vector：模长超过 1 就缩到 1。
glm::dvec3 bounded(glm::dvec3 v) {
    const double n = glm::length(v);
    return n > 1.0 ? v / n : v;
}

// 没有滚转的朝向：先绕世界的 y 偏航，再绕相机自己的 x 俯仰。
glm::dmat4 compose(double yawDeg, double pitchDeg, const glm::dvec3& position) {
    glm::dmat4 m(rotY(glm::radians(yawDeg)) * rotX(-glm::radians(pitchDeg)));
    m[3] = glm::dvec4(position, 1.0);
    return m;
}

double wrap180(double deg) {
    double d = std::fmod(deg + 180.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

// 临界阻尼弹簧从 1 到 0 的余差是 (1 + ωt)·e^(−ωt)，降到 2% 时 ωt ≈ 5.834。
double omegaOf(double settleSeconds) {
    return 5.834 / std::max(settleSeconds, 1e-3);
}

// 临界阻尼弹簧走一步的解析解：x'' = −ω²(x − u) − 2ωx'。解析解和步长无关，帧率变了轨迹不变。
// 返回这一步里走过的量 ∫x dt，位置也按它累加，所以位置同样和步长无关。
double springStep(double& x, double& v, double u, double omega, double dt) {
    const double e = std::exp(-omega * dt);
    const double y = x - u;
    const double a = v + omega * y;
    const double travelled =
        u * dt + y * (1.0 - e) / omega + a * (1.0 - (1.0 + omega * dt) * e) / (omega * omega);
    x = u + (y + a * dt) * e;
    v = (v - omega * a * dt) * e;
    return travelled;
}

} // namespace

glm::dmat4 deltaFromAxes(const Axes& axes, double seconds) {
    // 时间相对一个隐帧的比例就是引擎的 time_scale：平移按它放大，放大以后再限一次模长；旋转只放大。
    const double scale = seconds / kSlotSeconds;
    const glm::dvec3 translation =
        bounded(bounded(glm::dvec3(axes.strafe, -axes.vertical, axes.forward)) * scale);
    const glm::dvec3 rotation = bounded(glm::dvec3(axes.pitch, axes.yaw, axes.roll));
    const double step = glm::radians(kDegPerSecond) * seconds;
    glm::dmat4 delta(rotZ(rotation.z * step) * rotY(rotation.y * step) * rotX(-rotation.x * step));
    delta[3] = glm::dvec4(translation, 1.0);
    return delta;
}

ClientCamera::ClientCamera(const Config& config) : m_config(config) {}

void ClientCamera::reset(int64_t nowNs, uint32_t rollout) {
    if (rollout != m_rollout) {
        if (m_started) {
            while (m_bases.size() >= kMaxBases) {
                m_bases.pop_front();
            }
            m_bases.push_back(Base{ rollout, m_pose });
        }
        m_rollout = rollout;
    }
    m_pose = glm::dmat4(1.0);
    m_yawDeg = 0.0;
    m_pitchDeg = 0.0;
    m_springX = glm::dvec3(0.0);
    m_springV = glm::dvec3(0.0);
    m_turnRate = glm::dvec2(0.0);
    m_history.clear();
    m_history.push_back(Sample{ nowNs, m_pose });
    m_lastNs = nowNs;
    m_started = true;
}

glm::dmat4 ClientCamera::poseInBase(uint32_t rollout) const {
    glm::dmat4 out = m_pose;
    // 从最近的一次归零往回走，走到要的那一轮为止：每一轮记的位姿把坐标系换回上一轮
    for (auto it = m_bases.rbegin(); it != m_bases.rend(); ++it) {
        if (it->rollout <= rollout) {
            break;
        }
        out = it->poseBefore * out;
    }
    return out;
}

void ClientCamera::update(int64_t nowNs, uint16_t keys, float dx, float dy) {
    if (!m_started) {
        reset(nowNs);       // 第一拍只记起点，这一拍的输入不要
        return;
    }
    // 一拍最多按 100 毫秒算：卡住以后追上来的一拍不让相机猛冲。
    const double dt = std::clamp(static_cast<double>(nowNs - m_lastNs) / kNsPerSecond, 0.0, 0.1);
    m_lastNs = nowNs;
    step(nowNs, dt, keys, dx, dy);
    record(nowNs);
}

void ClientCamera::record(int64_t nowNs) {
    m_history.push_back(Sample{ nowNs, m_pose });
    while (m_history.size() > kMaxSamples ||
           (m_history.size() > 2 && m_history.front().tNs < nowNs - kHistoryNs)) {
        m_history.pop_front();
    }
}

void ClientCamera::drive(int64_t nowNs, const glm::dmat4& c2w) {
    if (!m_started) {
        reset(nowNs);       // 第一拍只记起点
        return;
    }
    m_lastNs = nowNs;
    m_pose = c2w;
    const Look look = lookOf(c2w);
    m_yawDeg = look.yawDeg;
    m_pitchDeg = look.pitchDeg;
    // 步行的那套状态不用了：axes() 报零。
    m_springX = glm::dvec3(0.0);
    m_springV = glm::dvec3(0.0);
    m_turnRate = glm::dvec2(0.0);
    record(nowNs);
}

void ClientCamera::step(int64_t /*nowNs*/, double dt, uint16_t keyBits, float dx, float dy) {
    const Config& c = m_config;
    const auto held = [keyBits](uint16_t bit) { return (keyBits & bit) != 0 ? 1.0 : 0.0; };

    // 平移：目标是指令乘步行或奔跑的幅度，弹簧把起步和停步抹圆。顺序是 strafe、vertical、forward。
    const double scale = (keyBits & wire::keys::kShift) != 0 ? c.runScale : c.walkScale;
    const glm::dvec3 target((held(wire::keys::kD) - held(wire::keys::kA)) * scale,
                            (held(wire::keys::kE) - held(wire::keys::kQ)) * scale,
                            (held(wire::keys::kW) - held(wire::keys::kS)) * scale);
    const double omega = omegaOf(c.settleSeconds);
    glm::dvec3 travelled(0.0);
    for (int i = 0; i < 3; ++i) {
        travelled[i] = springStep(m_springX[i], m_springV[i], target[i], omega, dt);
    }
    // 位置沿着这一拍开始时的朝向移动。
    // 一拍的位移是“平均轴值 × 这一拍占一个隐帧的比例”，平均轴值按引擎的规则限制模长（最多 1，即每秒 4 u）。
    const glm::dvec3 mean = dt > 0.0
        ? glm::dvec3(travelled.x, -travelled.y, travelled.z) / dt
        : glm::dvec3(0.0);
    const glm::dvec3 localMove = bounded(mean) * (dt / kSlotSeconds);
    const glm::dvec3 moved = glm::dvec3(m_pose * glm::dvec4(localMove, 0.0));

    // 转向：鼠标的位移直接变成角度，不滞后；方向键按转速走。鼠标的符号同引擎：pitch −= dy。
    double yawStep = static_cast<double>(dx) * c.mouseDegPerPixel +
                     (held(wire::keys::kRight) - held(wire::keys::kLeft)) * c.keyDegPerSecond * dt;
    double pitchStep = -static_cast<double>(dy) * c.mouseDegPerPixel +
                       (held(wire::keys::kUp) - held(wire::keys::kDown)) * c.keyDegPerSecond * dt;
    // 角速度上限：合起来算。超出的位移丢掉，不排队，不然手停了画面还在转。
    const double want = std::hypot(yawStep, pitchStep);
    const double maxStep = c.maxDegPerSecond * dt;
    if (want > maxStep && want > 0.0) {
        yawStep *= maxStep / want;
        pitchStep *= maxStep / want;
    }
    const double newPitch = std::clamp(m_pitchDeg + pitchStep, -c.pitchLimitDeg, c.pitchLimitDeg);
    pitchStep = newPitch - m_pitchDeg;
    m_pitchDeg = newPitch;
    m_yawDeg = wrap180(m_yawDeg + yawStep);

    m_pose = compose(m_yawDeg, m_pitchDeg, position() + moved);

    // 实际的转速，在一小段时间上取平均，给 axes() 用。
    if (dt > 0.0) {
        const glm::dvec2 rate(yawStep / dt, pitchStep / dt);
        m_turnRate = m_turnRate + (rate - m_turnRate) * std::min(1.0, dt / 0.1);
    }
}

Axes ClientCamera::axes(void) const {
    Axes a;
    a.strafe = m_springX.x;
    a.vertical = m_springX.y;
    a.forward = m_springX.z;
    a.yaw = std::clamp(m_turnRate.x / kDegPerSecond, -1.0, 1.0);
    a.pitch = std::clamp(m_turnRate.y / kDegPerSecond, -1.0, 1.0);
    return a;
}

std::array<glm::dmat4, kSlots> ClientCamera::windowPoses(
    int64_t sinceNs, int64_t nowNs, const std::optional<glm::dmat4>& startPose) const {
    std::array<glm::dmat4, kSlots> out;
    out.fill(glm::dmat4(1.0));
    const auto& h = m_history;
    if (h.empty()) {
        return out;
    }
    // 历史不够长就只算有的那一段，四等分仍然铺满这一段。
    const int64_t start = std::max(sinceNs, h.front().tNs);
    const double span = static_cast<double>(nowNs - start);
    if (!startPose.has_value() && span <= 0.0) {
        return out;
    }
    const auto poseAt = [&h](int64_t t) {
        // 第一个不早于 t 的样本；都比 t 早就用最后一个。一段运动记在它发生的那一段里。
        const auto it = std::lower_bound(h.begin(), h.end(), t,
                                         [](const Sample& s, int64_t time) { return s.tNs < time; });
        return it == h.end() ? h.back().pose : it->pose;
    };
    if (!startPose.has_value()) {
        glm::dmat4 previous = poseAt(start);
        for (int i = 1; i <= kSlots; ++i) {
            const glm::dmat4 next = poseAt(start + static_cast<int64_t>(span * i / kSlots));
            out[static_cast<size_t>(i - 1)] = boundPose(glm::inverse(previous) * next);
            previous = next;
        }
        return out;
    }
    // 闭环模式：从引擎上一个已确认的终点位姿出发，逐步追赶客户端轨迹。每一步按实际能执行的
    // boundPose 推进 cur，前一步被限掉的角度、平移或滚转偏差自动留给下一步和下一个 chunk 补齐。
    glm::dmat4 cur = *startPose;
    for (int i = 1; i <= kSlots; ++i) {
        const glm::dmat4 next = span > 0.0
            ? poseAt(start + static_cast<int64_t>(span * i / kSlots))
            : h.back().pose;
        const glm::dmat4 delta = boundPose(glm::inverse(cur) * next);
        out[static_cast<size_t>(i - 1)] = delta;
        cur = cur * delta;
    }
    return out;
}

glm::dmat4 boundPose(const glm::dmat4& relative, double maxDeg) {
    glm::dmat4 out = relative;
    glm::dquat q(relative);
    if (q.w < 0.0) {
        q = -q;       // 四元数的两种写法是同一个旋转，取转角在 180° 以内的那个
    }
    const double maxAngle = glm::radians(maxDeg);
    if (glm::angle(q) > maxAngle) {
        // 绕同一个轴，只转 maxDeg；平移留着，下面单独限
        out = glm::dmat4(glm::dmat3(glm::angleAxis(maxAngle, glm::axis(q))));
        out[3] = relative[3];
    }
    glm::dvec3 translation(out[3]);
    const double n = glm::length(translation);
    if (n > 1.0) {
        translation /= n;
    }
    out[3] = glm::dvec4(translation, 1.0);
    return out;
}

Look lookOf(const glm::dmat4& c2w) {
    const glm::dvec3 forward = glm::normalize(glm::dvec3(c2w[2]));     // 第三列是相机的 z 轴，向前
    return Look{ glm::degrees(std::atan2(forward.x, forward.z)),
                 glm::degrees(std::asin(std::clamp(forward.y, -1.0, 1.0))) };
}

glm::dmat4 blendPoses(const glm::dmat4& a, const glm::dmat4& b, double t) {
    if (t <= 0.0) {
        return a;
    }
    if (t >= 1.0) {
        return b;
    }
    // 用四元数 slerp 在 SO(3) 上插值，而不是拆出 yaw/pitch 重建零滚转矩阵：
    // 引擎累乘的位姿在俯仰转向或限幅后可能带滚转，拆成零滚转会让 t=0.25/0.5/0.75 与 t=1.0 之间每 4 帧跳一次。
    glm::dquat qa = glm::normalize(glm::quat_cast(glm::dmat3(a)));
    glm::dquat qb = glm::normalize(glm::quat_cast(glm::dmat3(b)));
    if (glm::dot(qa, qb) < 0.0) {
        qb = -qb;
    }
    glm::dmat4 out(glm::mat3_cast(glm::slerp(qa, qb, t)));
    out[3] = glm::dvec4(glm::mix(glm::dvec3(a[3]), glm::dvec3(b[3]), t), 1.0);
    return out;
}


double rotationDeg(const glm::dmat3& r) {
    // 不能用迹算：(tr − 1)/2 = cos θ 里，迹偏离 3 的量是转角的平方，矩阵元带着 ε 的噪声时会算出 √ε 大小的
    // 假转角。帧的位姿是 float32 的相对位姿乘出来的，矩阵元的噪声是 10⁻⁷，迹的公式把它放大成 0.02 度
    // （2026-12-11 实测 0.0114 度，转向结束以后差角越过重投影的门槛，每拍都白重采样一次）。转成四元数、
    // 归一，再用 2·atan2(|v|, w)：它对噪声是一阶的，同样的位姿算出来是 10⁻⁷ 度。
    glm::dquat q = glm::normalize(glm::quat_cast(r));
    if (q.w < 0.0) {
        q = -q;        // 四元数的两种写法是同一个旋转，取转角在 180° 以内的那个
    }
    return glm::degrees(2.0 * std::atan2(glm::length(glm::dvec3(q.x, q.y, q.z)), q.w));
}

double rotationBetweenDeg(const glm::dmat4& a, const glm::dmat4& b) {
    return rotationDeg(glm::inverse(glm::dmat3(a)) * glm::dmat3(b));
}

void toRowMajor(const glm::dmat4& pose, float out[16]) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[row * 4 + col] = static_cast<float>(pose[col][row]);
        }
    }
}

} // namespace cam
