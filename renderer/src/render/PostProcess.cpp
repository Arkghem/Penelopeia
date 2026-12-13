#include "render/PostProcess.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "render/Foreground.h"

namespace {

// 全屏三角形：与 Composer 相同，无需顶点缓冲，NDC (-1, -1) 对应 uv = (0, 0)。
const char* kVert = R"GLSL(
#version 450
layout(location = 0) out vec2 vUV;
void main() {
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    vUV = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

// 四项后处理叠层的数学与 post::evaluate 逐项对应，改一处要改另一处。
// 内部按预乘 alpha 顺序叠合四层，最后反除回直 alpha 交给固定功能 ColorBlend::Alpha。
const char* kFrag = R"GLSL(
#version 450
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform PostPush {
    vec4 timing;   // x: fixPulseAge, y: winPulseAge, z: lowTimeUrgency, w: clockSeconds
    vec4 view;     // x: telescopeBlend, y: dreamDim, z: aspect, w: unused
} pc;

void blendOver(inout vec3 accRgb, inout float accA, vec3 c, float a) {
    a = clamp(a, 0.0, 1.0);
    accRgb = c * a + accRgb * (1.0 - a);
    accA = a + accA * (1.0 - a);
}

void main() {
    float aspect = max(pc.view.z, 0.1);
    vec2 centered = vUV - vec2(0.5);
    float r = length(vec2(centered.x * aspect, centered.y));
    float rNorm = length(centered * 2.0);

    vec3 accRgb = vec3(0.0);
    float accA = 0.0;

    // 1. 低时间呼吸暗角
    float urgency = clamp(pc.timing.z, 0.0, 1.0);
    if (urgency > 0.001) {
        float pulse = 0.72 + 0.28 * sin(pc.timing.w * (3.2 + 4.0 * urgency));
        float edge = smoothstep(0.55, 1.38, rNorm);
        float a = clamp(edge * urgency * 0.58 * pulse, 0.0, 0.72);
        blendOver(accRgb, accA, vec3(0.32, 0.015, 0.015), a);
    }

    // 2a. 定位径向扫描波与微光（0.85 s）
    float fixAge = pc.timing.x;
    if (fixAge >= 0.0 && fixAge < 0.85) {
        float t = fixAge / 0.85;
        float ringR = 0.06 + 1.05 * t;
        float dRing = (r - ringR) / 0.045;
        float ring = exp(-dRing * dRing);
        float flash = smoothstep(0.45, 1.25, rNorm) * (1.0 - t) * (1.0 - t);
        float env = (1.0 - t) * (1.0 - t);
        float a = clamp((0.52 * ring + 0.22 * flash) * env, 0.0, 0.65);
        blendOver(accRgb, accA, vec3(0.18, 0.92, 0.48), a);
    }

    // 2b. 交图胜利青白辉光（1.20 s）
    float winAge = pc.timing.y;
    if (winAge >= 0.0 && winAge < 1.20) {
        float t = winAge / 1.20;
        float ringR = 0.04 + 1.15 * t;
        float dRing = (r - ringR) / 0.065;
        float ring = exp(-dRing * dRing);
        float env = (1.0 - t) * (1.0 - t);
        float a = clamp((0.45 * ring + 0.16 * (1.0 - t)) * env, 0.0, 0.60);
        blendOver(accRgb, accA, vec3(0.35, 0.88, 1.0), a);
    }

    // 3. 望远镜圆形光学目镜遮罩（联动 C14）
    float scope = clamp(pc.view.x, 0.0, 1.0);
    if (scope > 0.001) {
        float scopeR = mix(0.95, 0.44, scope);
        float dRim = (r - scopeR) / 0.009;
        float rim = exp(-dRim * dRim) * scope;
        blendOver(accRgb, accA, vec3(0.22, 0.36, 0.48), 0.35 * rim);
        float mask = smoothstep(scopeR - 0.025, scopeR + 0.035, r) * scope;
        blendOver(accRgb, accA, vec3(0.004, 0.006, 0.010), 0.86 * mask);
    }

    // 4. 入梦等待过渡遮罩
    float dim = clamp(pc.view.y, 0.0, 0.85);
    if (dim > 0.001) {
        blendOver(accRgb, accA, vec3(0.012, 0.016, 0.024), dim);
    }

    outColor = accA > 1e-5 ? vec4(accRgb / accA, accA) : vec4(0.0);
}
)GLSL";

struct PostPush {
    glm::vec4 timing{ -1.0f, -1.0f, 0.0f, 0.0f };
    glm::vec4 view{ 0.0f, 0.0f, 16.0f / 9.0f, 0.0f };
};
static_assert(sizeof(PostPush) == 32);

float smoothstepCpu(float low, float high, float x) {
    const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void blendOverCpu(glm::vec3& accRgb, float& accA, const glm::vec3& c, float a) {
    a = std::clamp(a, 0.0f, 1.0f);
    accRgb = c * a + accRgb * (1.0f - a);
    accA = a + accA * (1.0f - a);
}

O5MPipelineSpec makePostSpec(vk::Format targetFormat, bool withDepth) {
    O5MPipelineSpec spec;
    spec.colorFormats = { targetFormat };
    spec.colorBlends = { ColorBlend::Alpha };
    spec.pushConstants = { vk::PushConstantRange(vk::ShaderStageFlagBits::eFragment, 0, sizeof(PostPush)) };
    if (withDepth) {
        spec.depthStencilFormat = fg::kDepthFormat;
        spec.depthTestEnable = false;
        spec.depthWriteEnable = false;
    }
    return spec;
}

} // namespace

namespace post {

bool Params::active() const {
    return (fixPulseAge >= 0.0f && fixPulseAge < kFixPulseDuration) ||
           (winPulseAge >= 0.0f && winPulseAge < kWinPulseDuration) ||
           lowTimeUrgency > 0.001f ||
           telescopeBlend > 0.001f ||
           dreamDim > 0.001f;
}

glm::vec4 evaluate(const Params& p, glm::vec2 uv) {
    const float aspect = std::max(p.aspect, 0.1f);
    const glm::vec2 centered = uv - glm::vec2(0.5f);
    const float r = std::hypot(centered.x * aspect, centered.y);
    const float rNorm = std::hypot(centered.x * 2.0f, centered.y * 2.0f);

    glm::vec3 accRgb(0.0f);
    float accA = 0.0f;

    const float urgency = std::clamp(p.lowTimeUrgency, 0.0f, 1.0f);
    if (urgency > 0.001f) {
        const float pulse = 0.72f + 0.28f * std::sin(p.clockSeconds * (3.2f + 4.0f * urgency));
        const float edge = smoothstepCpu(0.55f, 1.38f, rNorm);
        const float a = std::clamp(edge * urgency * 0.58f * pulse, 0.0f, 0.72f);
        blendOverCpu(accRgb, accA, glm::vec3(0.32f, 0.015f, 0.015f), a);
    }

    if (p.fixPulseAge >= 0.0f && p.fixPulseAge < kFixPulseDuration) {
        const float t = p.fixPulseAge / kFixPulseDuration;
        const float ringR = 0.06f + 1.05f * t;
        const float dRing = (r - ringR) / 0.045f;
        const float ring = std::exp(-dRing * dRing);
        const float flash = smoothstepCpu(0.45f, 1.25f, rNorm) * (1.0f - t) * (1.0f - t);
        const float env = (1.0f - t) * (1.0f - t);
        const float a = std::clamp((0.52f * ring + 0.22f * flash) * env, 0.0f, 0.65f);
        blendOverCpu(accRgb, accA, glm::vec3(0.18f, 0.92f, 0.48f), a);
    }

    if (p.winPulseAge >= 0.0f && p.winPulseAge < kWinPulseDuration) {
        const float t = p.winPulseAge / kWinPulseDuration;
        const float ringR = 0.04f + 1.15f * t;
        const float dRing = (r - ringR) / 0.065f;
        const float ring = std::exp(-dRing * dRing);
        const float env = (1.0f - t) * (1.0f - t);
        const float a = std::clamp((0.45f * ring + 0.16f * (1.0f - t)) * env, 0.0f, 0.60f);
        blendOverCpu(accRgb, accA, glm::vec3(0.35f, 0.88f, 1.0f), a);
    }

    const float scope = std::clamp(p.telescopeBlend, 0.0f, 1.0f);
    if (scope > 0.001f) {
        const float scopeR = 0.95f + (0.44f - 0.95f) * scope;
        const float dRim = (r - scopeR) / 0.009f;
        const float rim = std::exp(-dRim * dRim) * scope;
        blendOverCpu(accRgb, accA, glm::vec3(0.22f, 0.36f, 0.48f), 0.35f * rim);
        const float mask = smoothstepCpu(scopeR - 0.025f, scopeR + 0.035f, r) * scope;
        blendOverCpu(accRgb, accA, glm::vec3(0.004f, 0.006f, 0.010f), 0.86f * mask);
    }

    const float dim = std::clamp(p.dreamDim, 0.0f, 0.85f);
    if (dim > 0.001f) {
        blendOverCpu(accRgb, accA, glm::vec3(0.012f, 0.016f, 0.024f), dim);
    }

    return accA > 1e-5f ? glm::vec4(accRgb / accA, accA) : glm::vec4(0.0f);
}

} // namespace post

PostProcess::PostProcess(O5MDevice& device, vk::Format targetFormat, bool withDepth)
    : m_vs("penelopeia_post.vert", vk::ShaderStageFlagBits::eVertex, device),
      m_fs("penelopeia_post.frag", vk::ShaderStageFlagBits::eFragment, device),
      m_pipeline(device, makePostSpec(targetFormat, withDepth)) {
    m_vs.setData(const_cast<char*>(kVert), std::strlen(kVert) + 1);
    m_fs.setData(const_cast<char*>(kFrag), std::strlen(kFrag) + 1);
    m_vs.load();
    m_fs.load();
    m_pipeline.createPipeline(m_vs.getShaderModule(), m_fs.getShaderModule());
}

void PostProcess::record(vk::raii::CommandBuffer& cmd, const post::Params& params) {
    if (!params.active()) {
        return;
    }
    const PostPush push{
        glm::vec4(params.fixPulseAge, params.winPulseAge, params.lowTimeUrgency, params.clockSeconds),
        glm::vec4(params.telescopeBlend, params.dreamDim, params.aspect, 0.0f),
    };
    m_pipeline.bindPipeline(cmd);
    m_pipeline.pushConstant(cmd, vk::ShaderStageFlagBits::eFragment, push);
    cmd.draw(3, 1, 0, 0);
}
