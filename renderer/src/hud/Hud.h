#pragma once

// Dear ImGui 的初始化、sRGB 顶点色线性化、左上信息面板和底部输入叠层。
// 不使用 GLFW 后端：显示尺寸、缩放和帧间隔由主循环直接喂给 ImGuiIO。
// 后台缓冲是 sRGB 格式，所以每帧提交绘制前把 ImGui 顶点色经查表从显示空间转到线性空间。

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "flight/FlightSim.h"
#include "net/Wire.h"
#include "video/Pacer.h"

struct ImGuiContext;

struct HudData {
    // 1. 标题
    std::string source = "mock";
    std::string scene;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string codec;
    double streamFps = 16.0;
    std::string deviceName;
    bool validationEnabled = false;
    bool paused = false;

    // 2. 渲染
    double renderFps = 0.0;
    double frameMsP50 = 0.0;
    double frameMsP95 = 0.0;
    double frameMsP99 = 0.0;
    const float* frameMsHistory = nullptr;
    int frameMsHistoryCount = 0;
    // GPU 的时间（最近若干拍的中位数，单位毫秒）。gpuSupported 为假是这个运行时没有时间戳查询；
    // 那之后要等结果取回来才有数
    bool gpuSupported = false;
    bool hasGpu = false;
    double gpuFrameMsP50 = 0.0;
    double gpuFrameMsP95 = 0.0;
    double gpuUploadMsP50 = 0.0;
    double gpuCompositeMsP50 = 0.0;
    // 重投影通道的时间只在转了的拍上有，最近两秒一拍都没转时 hasGpuWarp 为假
    bool hasGpuWarp = false;
    double gpuWarpMsP50 = 0.0;
    // 场景通道（开着无人机）的时间同理，最近两秒一拍都没有时 hasGpuScene 为假
    bool hasGpuScene = false;
    double gpuSceneMsP50 = 0.0;
    bool hasGpuBloom = false;       // 泛光（开着后处理）的时间同理
    double gpuBloomMsP50 = 0.0;
    bool hasGpuMotion = false;      // 动态模糊（开着时）的时间同理
    double gpuMotionMsP50 = 0.0;

    // 无人机的光照（C19，light/ImageLight）：开着无人机、从画面解算时有。飞行 OSD 里印三行
    bool hasLight = false;
    bool lightManualSun = false;     // --sun：方向光的方向是手动的
    double lightAmbientScale = 1.0;  // 现场倍率：窗口里按 Z 减、X 加
    double lightSunScale = 1.0;      // C 减、V 加
    double lightEnvLum = 0.0;
    double lightEnv1Lum = 0.0;
    double lightSunLum = 0.0;
    double lightConc = 0.0;
    double lightMs = 0.0;

    // 无人机的材质（--drone）：现场旋钮（B/N 金属度的加成、F/G 粗糙度的缩放），HUD 印一行当前值
    bool hasDrone = false;
    float metallicBoost = 0.0f;
    float roughnessScale = 1.0f;

    // 3. 播放
    double neuralFps = 0.0;
    bool hasFrame = false;
    uint32_t currentChunk = 0;
    uint16_t currentIdx = 0;
    uint64_t currentFrameId = 0;    // chunk * stride + idx
    size_t bufferDepth = 0;
    uint32_t bufferTarget = 8;
    const float* depthHistory = nullptr;
    int depthHistoryCount = 0;
    Pacer::State pacerState = Pacer::State::Waiting;
    uint64_t underruns = 0;
    uint64_t repeats = 0;
    uint64_t clientDropped = 0;
    uint32_t serverDroppedChunks = 0;

    // 4. 延迟分段（最近若干帧的中位数，单位毫秒）
    bool hasLatency = false;
    double genMsP50 = 0.0;
    double encodeMsP50 = 0.0;
    double netMsP50 = 0.0;
    double bufferMsP50 = 0.0;
    double displayMsP50 = 0.0;
    bool hasOffset = false;
    double rttMsP50 = 0.0;
    double rttMsMin = 0.0;
    double clockOffsetMs = 0.0;

    // 5. 引擎（来自 STATS）
    std::optional<wire::Stats> latestStats;
    const float* chunkSecHistory = nullptr;
    int chunkSecHistoryCount = 0;

    // 6. 输入（来自 ACK，外加本地按下的键和鼠标位移给底部输入叠层）
    std::optional<wire::Ack> latestAck;
    uint16_t heldKeys = 0;
    float mouseDx = 0.0f;
    float mouseDy = 0.0f;

    // 7. 相机：玩家此刻的朝向，和上屏的这一帧生成时的朝向（来自 ACK 的回显，未知时 hasFramePose 为 false）
    bool posesEnabled = false;
    double camYawDeg = 0.0;
    double camPitchDeg = 0.0;
    bool hasFramePose = false;
    double frameYawDeg = 0.0;
    double framePitchDeg = 0.0;
    double poseDeltaDeg = 0.0;
    //    重投影（B4）：开着 --poses 就默认做；warped 是这一拍转没转，warpAppliedDeg 是转了多少度
    bool warpEnabled = false;
    bool warped = false;
    double warpAppliedDeg = 0.0;
    bool warpClamped = false;
    double warpMaxDeg = 0.0;        // 钳制的上限（--warp-max-deg，窗口里 [ ] 能调），HUD 印出来

    // 8. 飞行（C17，--fly）：机体的读数、模式，和摇杆此刻的位置（横滚、俯仰，−1 到 1）。不开 --fly 时 flight 是空，
    //    没有右上角的飞行 OSD。
    std::optional<flight::Telemetry> flight;
    bool flightManual = false;
    float stickRoll = 0.0f;
    float stickPitch = 0.0f;
};

class Hud {
public:
    struct Init {
        vk::Instance instance = nullptr;
        vk::PhysicalDevice physicalDevice = nullptr;
        vk::Device device = nullptr;
        uint32_t queueFamily = 0;
        vk::Queue queue = nullptr;
        vk::Format colorFormat = vk::Format::eUndefined;
        uint32_t minImageCount = 2;
        uint32_t imageCount = 2;
        std::string monoFontPath;      // 空：按平台找等宽的字体，都找不到时用 ImGui 的内置字体
        std::string cjkFontPath;       // 空：按平台找带中文字形的字体，都找不到时 HUD 用英文
    };

    explicit Hud(const Init& init);
    ~Hud();

    Hud(const Hud&) = delete;
    Hud& operator=(const Hud&) = delete;

    // 交换链图像数变化时通知 ImGui Vulkan 后端。
    void setMinImageCount(uint32_t count);

    // 组一帧的 ImGui 绘制数据（CPU 侧，不录命令）。
    // framebufferExtent 是像素大小，contentScale 是 Retina 缩放（例如 2.0）。
    // showPanels、showInputOverlay 管调试面板和底部的输入叠层。
    void build(vk::Extent2D framebufferExtent, float contentScale, float deltaSeconds,
               const HudData& data, bool showPanels, bool showInputOverlay);

    // 把上一回 build() 产生的绘制数据录进正在进行的 dynamic rendering。
    void record(vk::raii::CommandBuffer& command);

private:
    void drawMainPanel(const HudData& data, float maxHeight);
    void drawFlightPanel(const HudData& data, float displayWidth);
    void drawInputOverlay(const HudData& data, float displayWidth, float displayHeight);
    void linearizeColors(void);

    ImGuiContext* m_context = nullptr;
    std::array<uint8_t, 256> m_srgbToLinear{};
    bool m_hasDrawData = false;
    bool m_hasCjkFont = false;
};
