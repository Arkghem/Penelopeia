#pragma once

// 后处理着色器（C2）：在 Composer 合成通道的同一个 dynamic rendering 里，紧接前景（C1）之后、
// 叠层（HUD）之前画一次全屏混合三角形，不建额外的离屏颜色目标，避免 TBDR 上多余的 tile 读写。
//
// 四项视觉反馈（线性空间混合，由 sRGB 目标图固定功能编码）：
//   1. 低时间呼吸暗角：剩余时间不到 25 秒时，边缘泛出柔和的暗红呼吸暗角，中心视野保持清晰。
//   2. 定位 / 胜利扫描波：按 F 定位信标时从画面中心向外扩散青绿扫描环与瞬时微光；交图胜利时扩散青白光环。
//   3. 望远镜目镜暗角（联动 C14）：按住右键开镜时平滑缩拢的圆形光学目镜遮罩与微弱镜缘高光。
//   4. 入梦过渡遮罩：等首帧（Armed）时柔和暗化画面，首帧到达后平滑淡出。
//
// CPU 解析参考 post::evaluate 与片元着色器逐项一致，供 penelopeia_post_test 逐像素对拍；改一处要改另一处。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>
#include <glm/glm.hpp>

#include "RHI/O5MDevice.h"
#include "RHI/O5MPipeline.h"
#include "Resources/O5MShaderResource.h"

namespace post {

struct Params {
    float fixPulseAge = -1.0f;    // >= 0 时触发定位扫描波（持续 0.85 s）
    float winPulseAge = -1.0f;    // >= 0 时触发交图胜利光环（持续 1.20 s）
    float lowTimeUrgency = 0.0f;  // 0 到 1：剩余 < 25 s 时随倒计时逼近 0 增大
    float clockSeconds = 0.0f;    // 呼吸动画的相位（秒）
    float telescopeBlend = 0.0f;  // 0 到 1：望远镜开镜平滑程度（(zoom - 1) / 1）
    float dreamDim = 0.0f;        // 0 到 1：入梦等待遮罩强度
    float aspect = 16.0f / 9.0f;  // 绘制区域的宽高比，保证扫描环和目镜是正圆

    bool active() const;
};

constexpr float kFixPulseDuration = 0.85f;
constexpr float kWinPulseDuration = 1.20f;

// 片元着色器的 CPU 解析版本（线性 RGB + alpha，对应 ColorBlend::Alpha）。uv 在 [0, 1]^2。
glm::vec4 evaluate(const Params& params, glm::vec2 uv);

} // namespace post

class PostProcess {
public:
    // targetFormat 和 withDepth 必须和同一个 rendering 里的 Composer 一致（动态渲染要求附件格式匹配）。
    PostProcess(O5MDevice& device, vk::Format targetFormat, bool withDepth);

    PostProcess(const PostProcess&) = delete;
    PostProcess& operator=(const PostProcess&) = delete;

    // 在 Composer 合成通道的 rendering 里、前景之后、HUD 之前调用；视口和裁剪应已设成绘制矩形。
    // 若 params.active() 为假则直接返回，不白画一次全屏三角形。
    void record(vk::raii::CommandBuffer& cmd, const post::Params& params);

private:
    O5MShaderResource m_vs;
    O5MShaderResource m_fs;
    O5MPipeline m_pipeline;
};
