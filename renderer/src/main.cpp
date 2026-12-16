// Penelopeia 渲染器的入口：装配和主循环。
//
// 生存期顺序：
//   网络这一边：FrameBuffer -> DecodeLoop -> Bridge -> NetClient（析构时先停收发线程，再停解码线程）。
//   GPU 这一边：窗口 -> 实例 -> surface -> 设备 -> 交换链/离屏目标 -> 命令池/同步 -> 纹理环 -> 合成器 -> HUD
//     -> 重投影的中间图 -> 退出时 waitIdle。
//
// 渲染器的代码先包含 vulkan.hpp，再包含 o-5M 的头文件，vk:: 结构体一律用构造函数和 setter，
// 不用指定初始化器。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <memory>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Args.h"
#include "Clock.h"
#include "camera/Camera.h"
#include "camera/EngineTrack.h"
#include "camera/Reproject.h"
#include "Events/O5MKeyboardEvent.h"
#include "flight/FlightInput.h"
#include "flight/FlightSim.h"
#include "light/ImageLight.h"
#include "Events/O5MMouseEvent.h"
#include "Platform/O5MWindow.h"
#include "RHI/O5MInstance.h"
#include "RHI/O5MSwapchain.h"
#include "hud/Hud.h"
#include "metrics/Metrics.h"
#include "net/Bridge.h"
#include "net/NetClient.h"
#include "platform/WindowVisibility.h"
#include "render/BeatDump.h"
#include "render/Composer.h"
#include "render/Drone.h"
#include "render/GpuTimer.h"
#include "render/SceneTarget.h"
#include "render/Screenshot.h"
#include "render/WarpTarget.h"
#include "video/DecodeLoop.h"
#include "video/FrameBuffer.h"
#include "video/Pacer.h"
#include "video/TextureRing.h"

namespace {

// 同时在飞的帧数。录第 N 帧之前先等第 N−2 帧的 fence。
constexpr uint32_t kFramesInFlight = 2;
// 窗口被挡住、或者离屏模式没有垂直同步可等时，主循环按这个节拍走。
constexpr int64_t kTickNs = kNsPerSecond / 60;
// PING 间隔：每秒 5 次。
constexpr int64_t kPingIntervalNs = kNsPerSecond / 5;
// HUD 缓冲深度曲线的采样间隔（10 秒 = 100 点）。
constexpr int64_t kDepthSampleNs = 100 * kNsPerMs;

struct FrameSync {
    vk::raii::CommandBuffer command;
    vk::raii::Fence fence;
    vk::raii::Semaphore imageAvailable;
};

FrameSync makeFrameSync(const vk::raii::Device& device, const vk::raii::CommandPool& pool) {
    vk::raii::CommandBuffers commands(device, { *pool, vk::CommandBufferLevel::ePrimary, 1 });
    return FrameSync{
        .command = std::move(commands.front()),
        .fence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled)),
        .imageAvailable = vk::raii::Semaphore(device, vk::SemaphoreCreateInfo()),
    };
}

// 离开作用域时等设备空闲，放在所有 GPU 资源之后，保证先等完再析构任何 Vulkan 句柄。
struct DeviceIdleGuard {
    O5MDevice& device;
    ~DeviceIdleGuard() {
        try {
            device.getDevice().waitIdle();
        } catch (...) {
        }
    }
};

// 最近秩法的分位数，p 在 0 到 100 之间。values 要先排好序。
double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const size_t rank = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(sorted.size())));
    return sorted[std::min(rank, sorted.size()) - 1];
}

template <typename Container>
double medianOf(const Container& values) {
    if (values.empty()) {
        return 0.0;
    }
    std::vector<double> sorted(values.begin(), values.end());
    std::sort(sorted.begin(), sorted.end());
    return percentile(sorted, 50.0);
}

void pushCapped(std::deque<float>& q, float v, size_t limit) {
    if (q.size() >= limit) {
        q.pop_front();
    }
    q.push_back(v);
}

void pushCapped(std::deque<double>& q, double v, size_t limit) {
    if (q.size() >= limit) {
        q.pop_front();
    }
    q.push_back(v);
}

uint16_t readControlKeys(const O5MWindow& window) {
    using K = O5MKeyboardEvent::E_KeyboardKey;
    uint16_t bits = 0;
    if (window.isKeyDown(K::Key_W)) bits |= wire::keys::kW;
    if (window.isKeyDown(K::Key_A)) bits |= wire::keys::kA;
    if (window.isKeyDown(K::Key_S)) bits |= wire::keys::kS;
    if (window.isKeyDown(K::Key_D)) bits |= wire::keys::kD;
    if (window.isKeyDown(K::Key_Q)) bits |= wire::keys::kQ;
    if (window.isKeyDown(K::Key_E)) bits |= wire::keys::kE;
    if (window.isKeyDown(K::Key_Up)) bits |= wire::keys::kUp;
    if (window.isKeyDown(K::Key_Down)) bits |= wire::keys::kDown;
    if (window.isKeyDown(K::Key_Left)) bits |= wire::keys::kLeft;
    if (window.isKeyDown(K::Key_Right)) bits |= wire::keys::kRight;
    if (window.isKeyDown(K::Key_LeftShift) || window.isKeyDown(K::Key_RightShift)) {
        bits |= wire::keys::kShift;
    }
    return bits;
}

const char* codecName(uint8_t codec) {
    return codec == wire::kJpeg ? "JPEG" : (codec == wire::kRaw ? "RAW" : "未知");
}

float queryContentScale(O5MWindow* window, vk::Extent2D extent) {
    if (window != nullptr) {
        float sx = 1.0f, sy = 1.0f;
        glfwGetWindowContentScale(window->getNativeWindow(), &sx, &sy);
        return sx > 0.0f ? sx : 1.0f;
    }
    // 离屏模式没有系统窗口：>= 1400 宽（例如 1664x928）按 Retina 2 倍缩放，方便截图核对清晰度
    return extent.width >= 1400 ? 2.0f : 1.0f;
}

// 给 HUD 用的滚动窗口数据（最近 2 秒帧间隔、最近 10 秒缓冲深度、最近 64 帧五段延迟）。
struct LiveTelemetry {
    std::deque<float> recentFrameMs;
    std::deque<float> recentDepth;
    std::deque<int64_t> recentNeuralTimesNs;
    std::deque<double> recentGenMs;
    std::deque<double> recentEncodeMs;
    std::deque<double> recentNetMs;
    std::deque<double> recentBufferMs;
    std::deque<double> recentDisplayMs;
    std::deque<double> recentGpuFrameMs;
    std::deque<double> recentGpuUploadMs;
    std::deque<double> recentGpuWarpMs;
    std::deque<double> recentGpuSceneMs;
    std::deque<double> recentGpuBloomMs;
    std::deque<double> recentGpuMotionMs;
    std::deque<double> recentGpuCompositeMs;
    int64_t nextDepthSampleNs = 0;

    // 飞行（C17，--fly）：每拍更新。不开 --fly 时 flight 是空，HUD 没有飞行那一段。
    std::optional<flight::Telemetry> flight;
    bool flightManual = false;
    float stickRoll = 0.0f;
    float stickPitch = 0.0f;

    // 无人机的光照（C19，--drone 且没有 --no-image-light）：每拍更新。不用解算的光时是空，HUD 没有光照那一段
    std::optional<Metrics::Light> light;
    bool lightManualSun = false;
    double lightAmbientScale = 1.0;   // 现场倍率（Z/X），HUD 显示
    double lightSunScale = 1.0;       // （C/V）
    bool hasDrone = false;            // --drone：机身画着，HUD 有“材质”那一行
    float metallicBoost = 0.0f;       // 现场旋钮（B/N），HUD 显示
    float roughnessScale = 1.0f;      // （F/G）

    bool hasShownFrame = false;
    uint32_t currentChunk = 0;
    uint16_t currentIdx = 0;
    uint64_t currentProtoFrameId = 0;

    // 连续缓冲给 ImGui::PlotLines
    std::vector<float> frameMsPlot;
    std::vector<float> depthPlot;

    void recordFrameInterval(double ms) {
        pushCapped(recentFrameMs, static_cast<float>(ms), 120);
    }

    // 一拍的 GPU 时间（结果比提交晚两拍才到）。上传只在这一拍换了神经帧时有、重投影只在转了的拍上有，
    // 所以各自单独攒。
    void recordGpu(const Metrics::Gpu& gpu) {
        pushCapped(recentGpuFrameMs, gpu.frameMs, 120);
        pushCapped(recentGpuCompositeMs, gpu.compositeMs, 120);
        if (gpu.hasUpload) {
            pushCapped(recentGpuUploadMs, gpu.uploadMs, 120);
        }
        if (gpu.hasWarp) {
            pushCapped(recentGpuWarpMs, gpu.warpMs, 120);
        }
        if (gpu.hasScene) {
            pushCapped(recentGpuSceneMs, gpu.sceneMs, 120);
        }
        if (gpu.hasBloom) {
            pushCapped(recentGpuBloomMs, gpu.bloomMs, 120);
        }
        if (gpu.hasMotion) {
            pushCapped(recentGpuMotionMs, gpu.motionMs, 120);
        }
    }

    void maybeSampleDepth(int64_t now, size_t depth) {
        if (now >= nextDepthSampleNs) {
            pushCapped(recentDepth, static_cast<float>(depth), 100);
            nextDepthSampleNs = std::max(nextDepthSampleNs + kDepthSampleNs, now);
        }
    }

    void recordNeuralShown(const VideoFrame& frame, int64_t tDequeueNs, int64_t tSubmitNs,
                           bool hasOffset, int64_t offsetNs) {
        hasShownFrame = true;
        currentChunk = frame.chunk;
        currentIdx = frame.idx;
        currentProtoFrameId = static_cast<uint64_t>(frame.chunk) * frame.stride + frame.idx;

        recentNeuralTimesNs.push_back(tSubmitNs);
        while (recentNeuralTimesNs.size() > 2 &&
               tSubmitNs - recentNeuralTimesNs.front() > 2 * kNsPerSecond) {
            recentNeuralTimesNs.pop_front();
        }

        constexpr size_t kLatWindow = 64;
        pushCapped(recentGenMs, static_cast<double>(frame.tReadySrvNs - frame.tGenStartSrvNs) / kNsPerMs, kLatWindow);
        pushCapped(recentEncodeMs, static_cast<double>(frame.tSendSrvNs - frame.tReadySrvNs) / kNsPerMs, kLatWindow);
        if (hasOffset) {
            // offset = server - client，所以云端发送时刻换算到客户端时钟是 tSendSrvNs - offsetNs
            const int64_t sendClientNs = frame.tSendSrvNs - offsetNs;
            pushCapped(recentNetMs, static_cast<double>(frame.tRecvNs - sendClientNs) / kNsPerMs, kLatWindow);
        }
        pushCapped(recentBufferMs, static_cast<double>(tDequeueNs - frame.tRecvNs) / kNsPerMs, kLatWindow);
        pushCapped(recentDisplayMs, static_cast<double>(tSubmitNs - tDequeueNs) / kNsPerMs, kLatWindow);
    }

    HudData buildHudData(const Args& args, const wire::Hello& hello, const std::string& deviceName,
                         double streamFps, bool paused, const Pacer& pacer, size_t bufferDepth,
                         const Bridge::Snapshot& snap, uint16_t heldKeys, float dx, float dy,
                         const cam::PoseView& pose, const std::optional<cam::Warp>& warp,
                         bool gpuSupported, double warpMaxDeg) {
        HudData d;
        d.source = args.source;
        d.scene = hello.scene;
        d.width = hello.width;
        d.height = hello.height;
        d.codec = codecName(hello.codec);
        d.streamFps = streamFps;
        d.deviceName = deviceName;
        d.validationEnabled = args.validate;
        d.paused = paused;

        frameMsPlot.assign(recentFrameMs.begin(), recentFrameMs.end());
        if (!recentFrameMs.empty()) {
            std::vector<double> sorted(recentFrameMs.begin(), recentFrameMs.end());
            const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
            const double mean = sum / static_cast<double>(sorted.size());
            std::sort(sorted.begin(), sorted.end());
            d.renderFps = mean > 0.0 ? 1000.0 / mean : 0.0;
            d.frameMsP50 = percentile(sorted, 50.0);
            d.frameMsP95 = percentile(sorted, 95.0);
            d.frameMsP99 = percentile(sorted, 99.0);
            d.frameMsHistory = frameMsPlot.data();
            d.frameMsHistoryCount = static_cast<int>(frameMsPlot.size());
        }

        d.gpuSupported = gpuSupported;
        if (!recentGpuFrameMs.empty()) {
            d.hasGpu = true;
            std::vector<double> sorted(recentGpuFrameMs.begin(), recentGpuFrameMs.end());
            std::sort(sorted.begin(), sorted.end());
            d.gpuFrameMsP50 = percentile(sorted, 50.0);
            d.gpuFrameMsP95 = percentile(sorted, 95.0);
            d.gpuCompositeMsP50 = medianOf(recentGpuCompositeMs);
            d.gpuUploadMsP50 = recentGpuUploadMs.empty() ? 0.0 : medianOf(recentGpuUploadMs);
            d.hasGpuWarp = !recentGpuWarpMs.empty();
            d.gpuWarpMsP50 = d.hasGpuWarp ? medianOf(recentGpuWarpMs) : 0.0;
            d.hasGpuScene = !recentGpuSceneMs.empty();
            d.gpuSceneMsP50 = d.hasGpuScene ? medianOf(recentGpuSceneMs) : 0.0;
            d.hasGpuBloom = !recentGpuBloomMs.empty();
            d.gpuBloomMsP50 = d.hasGpuBloom ? medianOf(recentGpuBloomMs) : 0.0;
            d.hasGpuMotion = !recentGpuMotionMs.empty();
            d.gpuMotionMsP50 = d.hasGpuMotion ? medianOf(recentGpuMotionMs) : 0.0;
        }

        if (recentNeuralTimesNs.size() >= 2) {
            const double spanS = static_cast<double>(recentNeuralTimesNs.back() - recentNeuralTimesNs.front()) /
                                 static_cast<double>(kNsPerSecond);
            if (spanS > 0.05) {
                d.neuralFps = static_cast<double>(recentNeuralTimesNs.size() - 1) / spanS;
            }
        }
        d.hasFrame = hasShownFrame;
        d.currentChunk = currentChunk;
        d.currentIdx = currentIdx;
        d.currentFrameId = currentProtoFrameId;
        d.bufferDepth = bufferDepth;
        d.bufferTarget = pacer.config().targetFrames;
        depthPlot.assign(recentDepth.begin(), recentDepth.end());
        if (!depthPlot.empty()) {
            d.depthHistory = depthPlot.data();
            d.depthHistoryCount = static_cast<int>(depthPlot.size());
        }
        d.pacerState = pacer.state();
        d.underruns = pacer.stats().underruns;
        d.repeats = pacer.stats().repeats;
        d.clientDropped = pacer.stats().dropped;
        if (snap.latestStats.has_value()) {
            d.serverDroppedChunks = snap.latestStats->droppedChunks;
        }

        if (!recentGenMs.empty()) {
            d.hasLatency = true;
            d.genMsP50 = medianOf(recentGenMs);
            d.encodeMsP50 = medianOf(recentEncodeMs);
            d.netMsP50 = recentNetMs.empty() ? 0.0 : medianOf(recentNetMs);
            d.bufferMsP50 = medianOf(recentBufferMs);
            d.displayMsP50 = medianOf(recentDisplayMs);
        }
        if (snap.bestRttNs.has_value()) {
            d.hasOffset = true;
            d.rttMsMin = static_cast<double>(*snap.bestRttNs) / kNsPerMs;
            d.rttMsP50 = snap.recentRttMs.empty() ? d.rttMsMin : medianOf(snap.recentRttMs);
            d.clockOffsetMs = static_cast<double>(snap.offsetNs) / kNsPerMs;
        }

        d.latestStats = snap.latestStats;
        if (!snap.recentChunkSec.empty()) {
            d.chunkSecHistory = snap.recentChunkSec.data();
            d.chunkSecHistoryCount = static_cast<int>(snap.recentChunkSec.size());
        }
        d.latestAck = snap.latestAck;
        d.heldKeys = heldKeys;
        d.mouseDx = dx;
        d.mouseDy = dy;

        d.posesEnabled = args.poses;
        d.camYawDeg = pose.camera.yawDeg;
        d.camPitchDeg = pose.camera.pitchDeg;
        d.hasFramePose = pose.frame.has_value();
        if (pose.frame.has_value()) {
            d.frameYawDeg = pose.frame->yawDeg;
            d.framePitchDeg = pose.frame->pitchDeg;
            d.poseDeltaDeg = pose.deltaDeg;
        }
        d.warpEnabled = args.poses && !args.noWarp;
        d.warpMaxDeg = warpMaxDeg;
        d.warped = warp.has_value();
        if (warp.has_value()) {
            d.warpAppliedDeg = warp->appliedDeg;
            d.warpClamped = warp->clamped;
        }
        d.flight = flight;
        d.flightManual = flightManual;
        d.stickRoll = stickRoll;
        d.stickPitch = stickPitch;
        d.hasLight = light.has_value();
        if (light.has_value()) {
            d.lightManualSun = lightManualSun;
            d.lightEnvLum = light->envLum;
            d.lightEnv1Lum = light->env1Lum;
            d.lightSunLum = light->sunLum;
            d.lightConc = light->concentration;
            d.lightMs = light->ms;
        }
        d.lightAmbientScale = lightAmbientScale;
        d.lightSunScale = lightSunScale;
        d.hasDrone = hasDrone;
        d.metallicBoost = metallicBoost;
        d.roughnessScale = roughnessScale;
        return d;
    }
};

// 飞行的读数给 client_frames.csv（C17）。不在飞时是空，那几列留空。
std::optional<Metrics::Flight> metricsFlight(const std::optional<flight::Telemetry>& t) {
    if (!t.has_value()) {
        return std::nullopt;
    }
    Metrics::Flight f;
    f.t = t->timeS;
    f.droneX = t->position.x;
    f.droneY = t->position.y;
    f.droneZ = t->position.z;
    f.headingDeg = t->headingDeg;
    f.rollDeg = t->rollDeg;
    f.pitchDeg = t->pitchDeg;
    f.tiltDeg = t->tiltDeg;
    f.speedMps = t->groundSpeed;
    f.verticalSpeedMps = t->verticalSpeed;
    f.altitudeM = t->altitudeM;
    f.onGround = t->onGround;
    f.throttle = t->throttle;
    f.hoverThrottle = t->hoverThrottle;
    f.volts = t->volts;
    f.battery = t->battery;
    f.windX = t->wind.x;
    f.windY = t->wind.y;
    f.camSpeedU = t->cameraSpeedU;
    f.camLagM = t->cameraLagM;
    f.camSpeedClamps = t->cameraSpeedClamps;
    f.camTurnClamps = t->cameraTurnClamps;
    return f;
}

// 一阶的环境光有多大：沿三个轴的斜率各自取了绝对值以后的亮度的和
double slopeLum(const glm::dmat3& env1) {
    return light::luminance(glm::abs(env1[0])) + light::luminance(glm::abs(env1[1])) +
           light::luminance(glm::abs(env1[2]));
}

// 从画面解算的光照给 client_frames.csv（C19）。不用解算的光时是空，那几列留空。太阳的四列记的是解算出来的太阳；
// --sun 时着色用的是手动的太阳（会话的 CSV 里 light_source 是 image+sun）
std::optional<Metrics::Light> metricsLight(const std::optional<light::Estimate>& e) {
    if (!e.has_value()) {
        return std::nullopt;
    }
    Metrics::Light l;
    l.envLum = light::luminance(e->env0);
    l.env1Lum = slopeLum(e->env1);
    const double length = glm::length(e->sunCentroid);
    if (length > 1e-9) {
        const glm::dvec3 d = e->sunCentroid / length;
        l.sunX = d.x;
        l.sunY = d.y;
        l.sunZ = d.z;
    }
    l.sunLum = light::luminance(e->sunColour) * e->sunStrength;
    l.concentration = e->concentration;
    l.ms = static_cast<double>(e->nanoseconds) * 1e-6;
    return l;
}

Metrics::Pose metricsPose(const cam::PoseView& v, const std::optional<cam::Warp>& warp) {
    Metrics::Pose p;
    p.camYawDeg = v.camera.yawDeg;
    p.camPitchDeg = v.camera.pitchDeg;
    p.camX = v.cameraPos.x;
    p.camY = v.cameraPos.y;
    p.camZ = v.cameraPos.z;
    p.hasFrame = v.frame.has_value();
    if (v.frame.has_value()) {
        p.frameYawDeg = v.frame->yawDeg;
        p.framePitchDeg = v.frame->pitchDeg;
        p.frameX = v.framePos.x;
        p.frameY = v.framePos.y;
        p.frameZ = v.framePos.z;
        p.deltaDeg = v.deltaDeg;
        if (v.latent.has_value()) {
            p.latentYawDeg = v.latent->yawDeg;
            p.latentPitchDeg = v.latent->pitchDeg;
        }
        p.frameProgress = v.frameProgress;
    }
    p.warped = warp.has_value();
    if (warp.has_value()) {
        p.warpAppliedDeg = warp->appliedDeg;
        p.warpClamped = warp->clamped;
    }
    return p;
}

int run(const Args& args) {
    // 1. 网络这一边先连上、等 HELLO：连不上直接报错，不白开窗口。
    // 声明顺序保证析构时先停 NetClient 的线程，再撤掉 Bridge、DecodeLoop 和 FrameBuffer。
    std::unique_ptr<FrameBuffer> frameBuffer;
    std::unique_ptr<DecodeLoop> decodeLoop;
    Bridge bridge;
    std::unique_ptr<NetClient> client;
    try {
        client = std::make_unique<NetClient>(args.host, args.port);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) +
                                 "\n请先启动假桥接或云端桥接，例如：\n"
                                 "  python3 mock/mock_bridge.py --port " + std::to_string(args.port) + " -v");
    }
    client->start(bridge);

    const wire::Hello hello = bridge.waitForHello(5000);
    if (hello.width == 0 || hello.height == 0) {
        throw std::runtime_error("HELLO 里的画面尺寸是 0");
    }
    if (hello.codec != wire::kRaw && hello.codec != wire::kJpeg) {
        throw std::runtime_error("不认识的编码编号：" + std::to_string(hello.codec));
    }
    const double streamFps = hello.fps > 0.0f ? static_cast<double>(hello.fps) : 16.0;
    const uint32_t targetFrames = std::max(
        1u, static_cast<uint32_t>(std::lround(args.bufferMs * streamFps / 1000.0)));
    const size_t bufferCapacity = static_cast<size_t>(targetFrames) * 4 + 8;

    printf("已连上 %s:%u：场景「%s」，%u x %u，%s，%.1f fps（缓冲目标 %u 帧 / %.0f 毫秒）\n",
           args.host.c_str(), args.port, hello.scene.c_str(),
           hello.width, hello.height, codecName(hello.codec), streamFps, targetFrames, args.bufferMs);

    // 重投影（B4）的内参。--intrinsics 给的优先；不给就用 HELLO 带来的，那是桥接按引擎的规则
    // 从场景自己的 intrinsics.npy 换算的（引擎的六个示例场景内参不一样：湖和长城 fx 415.5，城堡、小巷、龙
    // 502.9，巨石阵 476.9）；桥接没带（老版本的桥接）才用引擎 lake 场景的（camera/Reproject.h）。都按
    // 832x464 给，帧不是这个尺寸时照引擎的规则缩放。
    cam::Intrinsics sourceIntrinsics = cam::kLakeIntrinsics;
    const char* intrinsicsFrom = "取自引擎的 lake 场景（桥接的 HELLO 没带）";
    if (hello.intrinsics.has_value()) {
        const std::array<float, 4>& k = *hello.intrinsics;
        if (k[0] > 0.0f && k[1] > 0.0f) {
            sourceIntrinsics = cam::Intrinsics{ k[0], k[1], k[2], k[3] };
            intrinsicsFrom = "来自 HELLO（场景自己的）";
        }
    }
    if (args.hasIntrinsics) {
        sourceIntrinsics = cam::Intrinsics{ args.fx, args.fy, args.cx, args.cy };
        intrinsicsFrom = "来自 --intrinsics";
    }
    const cam::Intrinsics intrinsics = cam::scaledTo(sourceIntrinsics, hello.width, hello.height);
    cam::ReprojectConfig reprojectConfig{ .maxDeg = args.warpMaxDeg };     // 有窗口时 [ 和 ] 现场调上限
    printf("重投影：%s，一拍最多转 %.1f 度；帧的位姿%s；内参（%u x %u 的像素）fx %.3f fy %.3f cx %.3f cy %.3f，%s\n",
           !args.poses ? "关（帧的位姿要开 --poses 才有）" : (args.noWarp ? "关（--no-warp）" : "开"),
           args.warpMaxDeg,
           args.noPoseLerp ? "按隐帧记（--no-pose-lerp）" : "按视频帧插值（第 j 张在 (j+1)/4 处）",
           hello.width, hello.height,
           intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy, intrinsicsFrom);

    frameBuffer = std::make_unique<FrameBuffer>(bufferCapacity);
    decodeLoop = std::make_unique<DecodeLoop>(
        hello.width, hello.height,
        hello.codec == wire::kJpeg ? FrameCodec::Jpeg : FrameCodec::Raw,
        *frameBuffer);
    bridge.attachDecodeLoop(decodeLoop.get());

    Pacer pacer;
    Pacer::Config pacerConfig;
    pacerConfig.fps = streamFps;
    pacerConfig.targetFrames = targetFrames;
    pacerConfig.startFrames = static_cast<uint32_t>(args.startFrames);     // B3b：起步深度（0 是老规则）
    pacer.configure(pacerConfig);

    // 2. GPU 这一边：有窗口就走交换链，离屏（--headless / --screenshot）就不建窗口和 surface。
    std::unique_ptr<O5MWindow> window;
    if (!args.headless) {
        window = std::make_unique<O5MWindow>("Penelopeia", args.windowWidth, args.windowHeight);
    }

    O5MInstance instance(O5MInstanceSpec{
        .applicationName = "Penelopeia",
        .extensions = window ? O5MWindow::getRequiredInstanceExtensions() : std::vector<const char*>{},
        .enableValidation = args.validate,
    });
    std::optional<vk::raii::SurfaceKHR> surface;
    if (window) {
        surface.emplace(window->createSurface(instance.getInstance()));
    }
    O5MDevice device = surface ? instance.createDevice(*surface) : instance.createDevice();
    const std::string deviceName = device.getPhysicalDevice().getProperties().deviceName.data();
    printf("设备：%s\n", deviceName.c_str());

    // GPU 时间戳（A9）。运行时不支持时没有 GpuTimer，指标里 GPU 的几列留空。
    // 它建在 idleGuard 之前，析构在 waitIdle 之后。
    const GpuTimer::Support gpuSupport = GpuTimer::probe(device.getPhysicalDevice(), device.getQueueFamilyIndex());
    std::unique_ptr<GpuTimer> gpuTimer;
    if (gpuSupport.supported) {
        gpuTimer = std::make_unique<GpuTimer>(device.getDevice(), gpuSupport, kFramesInFlight);
        printf("GPU 时间戳：支持，一个计数 %.g 纳秒，有效 %u 位\n", gpuSupport.periodNs, gpuSupport.validBits);
    } else {
        printf("GPU 时间戳：这个运行时不支持时间戳查询，GPU 的时间量不了\n");
    }

    std::unique_ptr<O5MSwapchain> swapchain;
    std::unique_ptr<OffscreenTarget> offscreen;
    vk::Format targetFormat = vk::Format::eB8G8R8A8Srgb;
    uint32_t targetImageCount = kFramesInFlight;
    if (window) {
        const auto [fbWidth, fbHeight] = window->getFramebufferSize();
        swapchain = std::make_unique<O5MSwapchain>(device, *surface, vk::Extent2D{ fbWidth, fbHeight });
        targetFormat = swapchain->getFormat();
        targetImageCount = swapchain->getImageCount();
        printf("交换链：%u x %u，%u 张图，%s\n", swapchain->getExtent().width, swapchain->getExtent().height,
               targetImageCount, vk::to_string(targetFormat).c_str());
    } else {
        offscreen = std::make_unique<OffscreenTarget>(
            device, vk::Extent2D{ args.windowWidth, args.windowHeight }, targetFormat, kFramesInFlight);
        printf("离屏：%u x %u，%s\n", offscreen->extent().width, offscreen->extent().height,
               vk::to_string(targetFormat).c_str());
    }

    vk::raii::CommandPool commandPool(device.getDevice(),
        vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                  device.getQueueFamilyIndex()));
    std::vector<FrameSync> frames;
    frames.reserve(kFramesInFlight);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        frames.push_back(makeFrameSync(device.getDevice(), commandPool));
    }
    std::vector<vk::raii::Semaphore> renderFinished;
    const auto ensureRenderFinished = [&]() {
        if (!swapchain) {
            return;
        }
        while (renderFinished.size() < swapchain->getImageCount()) {
            renderFinished.emplace_back(device.getDevice(), vk::SemaphoreCreateInfo());
        }
    };
    ensureRenderFinished();

    TextureRing ring(device, hello.width, hello.height);
    Composer composer(device, targetFormat, ring.setLayout());
    Hud hud(Hud::Init{
        .instance = *instance.getInstance(),
        .physicalDevice = *device.getPhysicalDevice(),
        .device = *device.getDevice(),
        .queueFamily = device.getQueueFamilyIndex(),
        .queue = *device.getQueue(),
        .colorFormat = targetFormat,
        .minImageCount = std::max(2u, kFramesInFlight),
        .imageCount = std::max(2u, targetImageCount),
        .monoFontPath = args.fontMonoPath,
        .cjkFontPath = args.fontCjkPath,
    });
    DeviceIdleGuard idleGuard{ device };

    // 重投影的中间图（B4）：每个帧槽一张，大小和目标图一样。有窗口时交换链重建要跟着重建。
    std::unique_ptr<WarpTarget> warpTargets = std::make_unique<WarpTarget>(
        device, swapchain ? swapchain->getExtent() : offscreen->extent(), ring.sampler(), kFramesInFlight);
    // 场景图（C18）：开着无人机（--drone）时每个帧槽一张，大小和目标图一样；下面读完模型才建。要建在 idleGuard 以后
    std::unique_ptr<SceneTarget> sceneTargets;
    std::unique_ptr<Drone> drone;         // 无人机的模型（C18），--drone 才有；声明在这里是因为交换链重建时要认它
    // 后处理（C20）：泛光的各级小图。开着无人机时默认开，--no-post 关；不画无人机时 --post 才开
    const bool usePost = args.post || (!args.dronePath.empty() && !args.noPost);
    // 动态模糊（C20 的后半）：跟着后处理（--no-post 全关）；--shutter-deg 0 和 --no-motion-blur 关
    const bool useMotion = usePost && !args.noMotionBlur && args.shutterDeg > 0.0;
    std::unique_ptr<MotionChain> motionChain;
    std::unique_ptr<PostChain> postChain;
    const post::Config postConfig{ static_cast<float>(args.bloomThreshold), static_cast<float>(args.bloomKnee),
                                   static_cast<float>(args.bloomStrength), !args.noToneMap };
    // 场景图（画无人机或者做后处理才建）和泛光的小图，按目标图的大小建；换了大小就整个重建
    const auto buildSceneTargets = [&](vk::Extent2D extent) {
        sceneTargets = (drone || usePost)
            ? std::make_unique<SceneTarget>(device, extent, ring.sampler(), kFramesInFlight) : nullptr;
        postChain.reset();
        motionChain.reset();
        if (usePost && sceneTargets) {
            // 开着动态模糊时泛光和合成通道读的是模糊图，描述符集指向它；不开时是场景图
            std::vector<vk::ImageView> views;
            if (useMotion) {
                std::vector<vk::ImageView> depthViews;
                for (size_t i = 0; i < kFramesInFlight; ++i) {
                    views.push_back(sceneTargets->slot(i).colorView);
                    depthViews.push_back(sceneTargets->slot(i).depthView);
                }
                motionChain = std::make_unique<MotionChain>(device, extent, ring.sampler(), kFramesInFlight, views, depthViews);
                views = motionChain->views();
            } else {
                for (size_t i = 0; i < kFramesInFlight; ++i) {
                    views.push_back(sceneTargets->slot(i).colorView);
                }
            }
            postChain = std::make_unique<PostChain>(device, extent, ring.sampler(), kFramesInFlight, views);
        }
    };

    // 交换链按窗口现在的尺寸重建。窗口最小化时尺寸是 0，这时不重建，返回假。
    const auto rebuildSwapchain = [&]() {
        const auto [width, height] = window->getFramebufferSize();
        if (width <= 0 || height <= 0) {
            return false;
        }
        swapchain->rebuild(vk::Extent2D{ width, height });
        ensureRenderFinished();
        hud.setMinImageCount(swapchain->getImageCount());
        // 中间图要和目标图一样大。rebuild 里面等过队列空闲，在飞的帧已经画完，旧的可以放掉
        warpTargets = std::make_unique<WarpTarget>(
            device, swapchain->getExtent(), ring.sampler(), kFramesInFlight);
        buildSceneTargets(swapchain->getExtent());
        return true;
    };

    // 3. 本地按键和鼠标位移。
    bool hudVisible = !args.noHud;      // --no-hud：什么都不画
    bool debugVisible = true;           // 调试面板和输入叠层；H 开关它
    bool paused = false;
    bool resetRequested = false;
    // B3b：发出的 RESET 还没有换来带 FIRST 的 ACK。ACK 到了就给解码线程设门槛：上一轮的剩帧丢掉、
    // 缓冲清掉、播放序号从新一轮的首帧重新数，计数进会话的 stale_frames_dropped
    bool awaitingFresh = false;
    bool quitRequested = false;
    float mouseDx = 0.0f;
    float mouseDy = 0.0f;
    float overlayMouseDx = 0.0f;
    float overlayMouseDy = 0.0f;

    // 飞行（C17）：--fly 时机体驱动、追尾相机。每拍先把飞行推到现在，再把追尾相机的位姿交给 camera.drive()，
    // 闭环窗口、重投影和 CSV 走和步行相机同一条路。不开 --fly 就是步行的相机。
    // 要建在按键的回调以前：M 键切模式。
    std::optional<flight::FlightSim> flightSim;
    flight::FlightInput flightInput;
    bool flightManual = args.manualMode;
    int64_t flightInputNs = 0;             // 上一拍输入的时刻
    bool flightScriptStarted = false;
    bool flightPendingReset = false;      // B3b：重开换来的新一轮首帧上屏的那一拍才真正重置机体
    bool flightResetNow = false;          // 带窗口按 R 的这一拍已经立即重新起飞，发 CONTROL 时不再攒 pending
    int64_t flightScriptStartNs = 0;
    int64_t flightClockNs = 0;            // --flight-fixed-step：按拍走的时钟，每拍加一拍
    int64_t flightClockStartNs = 0;       // 这一次起飞的起点（重新起飞时脚本从 0 秒重走）
    if (args.fly) {
        flight::FlightConfig config;
        config.metersPerU = args.metersPerU;
        config.mode = flightManual ? flight::Mode::Manual : flight::Mode::Angle;
        config.wind.enabled = !args.noWind;
        flightSim.emplace(config);
        flightInput.reset(flightSim->drone().hoverThrottle());
        printf("飞行：%s，尺度 %.2f 米每 u，极速 %.2f 米每秒（相机上限的九成扣掉风），风 %s；"
               "追尾相机跟在机身后 %.1f 米、上 %.1f 米；鼠标 横滚俯仰，W/S 油门，A/D 偏航，M 切换模式，R 重新起飞\n",
               flightManual ? "手动模式" : "角度模式", args.metersPerU, flightSim->config().topSpeedMps(),
               args.noWind ? "关" : (args.scriptFlight && !window ? "开（脚本迎着风飞）" : "开"),
               flightSim->camera().config().distance, flightSim->camera().config().height);
    }

    // 读无人机的模型，建场景图（C18）。模型按包围盒摆到机体上。桨：模型自己带桨、认得出枢轴时转它自己的（C18b），
    // 认不出时按飞行的参数画四个
    if (!args.dronePath.empty()) {
        if (args.droneIsDefault && !std::filesystem::exists(args.dronePath)) {
            throw std::runtime_error(
                "没有默认的无人机模型 " + args.dronePath + "。它是 CC BY-NC 4.0，不进仓库：按 assets/drone/来源说明.md 下载"
                "原文件，再运行 python3 -I assets/drone/prepare.py <下载的 glb> assets/drone/inspire2.glb；"
                "或者用 --drone 路径 指定别的模型");
        }
        const flight::Params params = flight::FlightSim::paramsFor(flightSim->config());
        drone::Propellers props{
            .enabled = !args.noProps,
            .armDistance = flight::armDistance(params),
            .radius = params.propRadius,
        };
        drone = std::make_unique<Drone>(device,
            drone::ModelOptions{ .path = args.dronePath, .sizeMeters = args.droneSize, .yawDeg = args.droneYawDeg,
                                 .upAxis = args.droneUp, .modelProps = !args.noModelProps },
            props, kFramesInFlight, drone::Dissolve{ args.dissolve, static_cast<float>(args.dissolveGrain),
                                                       static_cast<float>(args.dissolveCell) });
        const drone::ModelInfo& info = drone->info();
        const bool ownProps = !info.pivots.empty() && props.enabled;
        const char* propText = !props.enabled ? "不画也不转（--no-props）"
            : ownProps ? "用模型自己的，跟着电机的转速转，转快了盖桨盘"
            : args.noModelProps ? "按飞行的参数画四个（--no-model-props），跟着电机的转速转"
            : "按飞行的参数画四个，跟着电机的转速转（模型里没认出桨）";
        printf("无人机：%s，%zu 个部件、%u 个三角形、%zu 个材质、%zu 张贴图；摆到机体上前后 %.3f 米、左右 %.3f 米、"
               "高 %.3f 米（比例 %.3f）；桨叶%s\n",
               info.name.c_str(), info.parts, info.triangles, info.materials, info.textures,
               info.sizeMeters.x, info.sizeMeters.y, info.sizeMeters.z, info.scale, propText);
        static const char* kMotorNames[4] = { "前右，顺时针", "后右，逆时针", "后左，顺时针", "前左，逆时针" };
        for (const drone::PivotInfo& pivot : info.pivots) {
            const int motor = std::clamp(pivot.motor, 0, 3);
            printf("    桨的枢轴 %s：在机体的 (%+.3f %+.3f %+.3f) 米，对到 %d 号电机（%s），半径 %.3f 米，桨盘在枢轴上方 %.1f 毫米，"
                   "转轴离竖直 %.1f 度\n",
                   pivot.name.c_str(), pivot.position.x, pivot.position.y, pivot.position.z, motor, kMotorNames[motor],
                   pivot.radius, pivot.discOffset * 1000.0f, pivot.tiltDeg);
        }
    }

    // 从画面解算的光照（C19）：每上一张新的神经帧算一次，在一条工作线程上（light::Worker）。--no-image-light 用 C18 的
    // 占位光，是对照
    // 现场调的倍率（12 月 16 日，--ambient-scale/--sun-scale 给初值）：窗口里按 Z 减 X 加环境光、C 减 V 加方向光，
    // 一步 0.05、0 到 3。只乘在解算的输出上，平滑和 HUD 显示的亮度、CSV 都跟着；HUD 的光照那一段显示当前值
    constexpr double kLightScaleStep = 0.05;
    constexpr double kLightScaleMax = 3.0;
    double lightAmbientScale = args.lightAmbientScale;
    double lightSunScale = args.lightSunScale;
    uint64_t envGeneration = 0;          // 镜面环境光（C22）：立方图已交给 Drone 的是哪一代
    // 材质的现场旋钮（12 月 16 日，--metallic-boost/--roughness-scale 给初值）：模型的贴图几乎全非金属、
    // 粗糙度 0.76 到 0.99（对着 inspire2.glb 的贴图统计的），太哑光。窗口里按 B 减 N 加金属度的加成（−1 到 1）、
    // F 减 G 加粗糙度的缩放（0.05 到 4），一步 0.05。HUD 的“材质”那一行显示当前值
    constexpr float kMetalStep = 0.05f;
    float metallicBoost = static_cast<float>(args.metallicBoost);
    float roughnessScale = static_cast<float>(args.roughnessScale);
    std::unique_ptr<light::Worker> imageLight;
    if (drone && !args.noImageLight) {
        light::Config lightConfig;
        lightConfig.tau = args.lightTau;
        lightConfig.manualDirection = args.hasSun;
        lightConfig.manualSunDirection = glm::dvec3(args.sunX, args.sunY, args.sunZ);
        lightConfig.manualStrength = args.hasSunStrength;
        lightConfig.manualSunStrength = args.sunStrength;
        imageLight = std::make_unique<light::Worker>(lightConfig);
        printf("光照：从上屏的神经帧里解算，环境光是一阶的，平滑的时间常数 %.2f 秒；方向光的强度和颜色从画面来，方向%s\n",
               args.lightTau, args.hasSun ? "手动给（--sun）" : "是默认的（基准里固定，左、上、偏后；--sun 改）");
    } else if (drone) {
        printf("光照：固定的占位光（--no-image-light）\n");
    }
    buildSceneTargets(swapchain ? swapchain->getExtent() : offscreen->extent());
    if (usePost) {
        printf("后处理：开，泛光（软阈值 %.2f、膝 %.2f、强度 %.2f，4 级降采样、3 级升采样）%s\n", args.bloomThreshold,
               args.bloomKnee, args.bloomStrength,
               args.noToneMap ? "，不做色调映射（--no-tonemap）"
                              : "和色调映射（PBR Neutral 的高光压缩，0.76 以下原样）");
        if (drone) {
            char dissolveText[160];
            std::snprintf(dissolveText, sizeof(dissolveText), "开，强度 %.2f、颗粒 %.2f、噪声的格子 %.2g 像素",
                          args.dissolve, args.dissolveGrain, args.dissolveCell);
            printf("溶解噪声：%s\n", args.dissolve > 0.0
                ? (std::string(dissolveText) + "（轮廓和桨叶碎成颗粒，机体内部实心；图案每个神经帧换一次）").c_str()
                : "关（--dissolve 0）");
        }
        printf("动态模糊：%s\n", useMotion
            ? (std::string("开，快门 ") + std::to_string(static_cast<int>(args.shutterDeg)) + " 度、每个像素 " +
               std::to_string(args.motionSamples) + " 个采样点、位移的上限 " + std::to_string(static_cast<int>(args.motionMaxPx)) +
               " 像素（背景按相机的旋转算，无人机按深度和两拍的位姿算）").c_str()
            : (args.noMotionBlur ? "关（--no-motion-blur）" : "关（快门是 0）"));
    } else {
        printf("后处理：关\n");
    }
    if (window) {
        window->getEventBus().addEvent<O5MMouseMovedEvent>([&](const O5MEvent& base) {
            const auto& e = static_cast<const O5MMouseMovedEvent&>(base);
            mouseDx += e.getX();
            mouseDy += e.getY();
        });
        window->getEventBus().addEvent<O5MKeyboardEvent>([&](const O5MEvent& base) {
            const auto& e = static_cast<const O5MKeyboardEvent&>(base);
            if (e.getEventType() != O5MKeyboardEvent::Pressed) {
                return;
            }
            switch (e.getKey()) {
                case O5MKeyboardEvent::Key_H:
                    debugVisible = !debugVisible;
                    break;
                case O5MKeyboardEvent::Key_Space:
                    paused = !paused;
                    pacer.setPaused(paused);
                    break;
                case O5MKeyboardEvent::Key_R:
                    resetRequested = true;
                    break;
                case O5MKeyboardEvent::Key_Escape:
                    quitRequested = true;
                    break;
                case O5MKeyboardEvent::Key_M:            // 飞行：角度和手动模式切换（--fly）
                    if (flightSim) {
                        flightManual = !flightManual;
                        flightSim->setMode(flightManual ? flight::Mode::Manual : flight::Mode::Angle);
                    }
                    break;
                case O5MKeyboardEvent::Key_LeftBracket:      // 重投影的钳制：现场减、加 1 度，比较条纹和欠转
                case O5MKeyboardEvent::Key_RightBracket: {
                    const double step = e.getKey() == O5MKeyboardEvent::Key_RightBracket ? 1.0 : -1.0;
                    reprojectConfig.maxDeg = std::clamp(reprojectConfig.maxDeg + step, 1.0, 90.0);
                    break;
                }
                case O5MKeyboardEvent::Key_Z:            // 解算光照的倍率（C19）：Z 减 X 加环境光
                case O5MKeyboardEvent::Key_X: {
                    const double step = e.getKey() == O5MKeyboardEvent::Key_X ? kLightScaleStep : -kLightScaleStep;
                    lightAmbientScale = std::clamp(lightAmbientScale + step, 0.0, kLightScaleMax);
                    break;
                }
                case O5MKeyboardEvent::Key_C:            // C 减 V 加方向光的强度
                case O5MKeyboardEvent::Key_V: {
                    const double step = e.getKey() == O5MKeyboardEvent::Key_V ? kLightScaleStep : -kLightScaleStep;
                    lightSunScale = std::clamp(lightSunScale + step, 0.0, kLightScaleMax);
                    break;
                }
                case O5MKeyboardEvent::Key_B:            // 材质的旋钮：B 减 N 加金属度的加成
                case O5MKeyboardEvent::Key_N: {
                    const float step = e.getKey() == O5MKeyboardEvent::Key_N ? kMetalStep : -kMetalStep;
                    metallicBoost = std::clamp(metallicBoost + step, -1.0f, 1.0f);
                    break;
                }
                case O5MKeyboardEvent::Key_F:            // F 减 G 加粗糙度（小了更亮、更像金属）
                case O5MKeyboardEvent::Key_G: {
                    const float step = e.getKey() == O5MKeyboardEvent::Key_G ? kMetalStep : -kMetalStep;
                    roughnessScale = std::clamp(roughnessScale + step, kMetalStep, 4.0f);
                    break;
                }
                default:
                    break;
            }
        });
    }

    // 客户端相机和引擎相机的记录（B2）。--poses 时每条 CONTROL 带相机轨迹在一段窗口上的四等分。
    cam::ClientCamera camera;
    cam::EngineTrack track;
    track.setFrameLerp(!args.noPoseLerp);     // C15：按视频帧插值位姿，--no-pose-lerp 关掉
    int64_t appliedStartNs = 0;      // 0：还没有窗口被消费过，从相机历史的最开头算
    bool sendReset = args.poses;     // --poses：连上后先发一次重开，让引擎相机回到起点
    bool scriptStarted = false;
    int64_t scriptStartNs = 0;
    // --script-look：转过一次（到了给定的朝向）以后就不再动；--script-look-every 秒以后落点再挪同样多、再转一次。
    // 周期的走法按“还差多少”算（lookLeftYawDeg、lookLeftPitchDeg），偏航绕过 180 度也不会错
    bool lookStarted = false;
    int64_t lookStartNs = 0;
    bool lookDone = false;
    int64_t lookDoneNs = 0;
    double lookLeftYawDeg = 0.0;
    double lookLeftPitchDeg = 0.0;
    double prevLookYawDeg = 0.0;
    double prevLookPitchDeg = 0.0;
    int64_t firstFrameNs = 0;        // 第一个神经帧上屏以后的第一拍
    bool scriptResetDone = false;    // --script-reset 只重开一次

    // 4. 主循环。
    // --screenshot 不带 --duration-s 时默认跑 2 秒；--dump-beats 例外，留到第“止”拍就退（主循环开头查）。
    // 两个都不给就一直跑到 Esc，离屏时没有 Esc，所以要给一个
    // --screenshot 不带 --duration-s 时的默认：截一张图 2 秒够了；B3b 的起步攒 17 帧（3 到 4 秒）才有第一帧，
    // 2 秒在第一帧以前就到，一张也截不到。--until-frame 或 --duration-s 给了就用给的
    const double durationSeconds = (args.durationSeconds == 0.0 && !args.screenshotPath.empty() && !args.dumpBeats)
                                       ? 8.0
                                       : args.durationSeconds;
    const int64_t startNs = nowNs();
    pacer.reset(startNs);

    Metrics metrics(Metrics::Config{
        .outputDir = args.metricsDir,
        .session = args.sessionName,
        .source = args.source,
        .width = hello.width,
        .height = hello.height,
        .bufferDepthTarget = targetFrames,
        .warmupNs = 2 * kNsPerSecond,
        .clientBuild = PENELOPEIA_BUILD,
        .warpMaxDeg = args.warpMaxDeg,
        .intrinsicsFrom = intrinsicsFrom,
        .fx = intrinsics.fx,
        .fy = intrinsics.fy,
        .cx = intrinsics.cx,
        .cy = intrinsics.cy,
        .fly = args.fly,
        .flightManual = args.manualMode,
        .metersPerU = args.metersPerU,
        .windEnabled = args.noWind ? false : true,
        .topSpeedMps = flightSim ? flightSim->config().topSpeedMps() : 0.0,
        .droneModel = drone ? drone->info().name : std::string(),
        .lightSource = !drone ? std::string()
                              : (args.noImageLight ? "fixed" : (args.hasSun ? "image+sun" : "image")),
        .post = usePost,
        .motionBlur = useMotion,
        .dissolve = drone ? args.dissolve : 0.0,
    }, startNs);

    LiveTelemetry telemetry;
    telemetry.nextDepthSampleNs = startNs;

    // 逐拍留图（G3 的第 6 步）：--dump-beats 起:止:目录，隐含 --headless。留图的那一拍多一个读回通道，写进这一槽
    // 自己的读回缓冲，不量 GPU 的时间；像素要到帧槽数那么拍以后（这一槽的 fence 又等过了）才读得回来，读回来就
    // 交给后台线程写 PNG。beats.csv 里记的是这一拍的 submitNs，和 client_frames.csv 的 t_submit_ns 对得上。
    std::unique_ptr<BeatDump> beatDump;
    if (args.dumpBeats && offscreen) {
        beatDump = std::make_unique<BeatDump>(args.dumpBeats->dir, args.dumpBeats->first, args.dumpBeats->last,
                                              offscreen->extent().width, offscreen->extent().height);
    }
    std::array<std::optional<BeatDump::Info>, kFramesInFlight> beatPending;    // 每个帧槽上等着读回来的那一拍

    // GPU 的结果比提交晚两拍才取得到：录第 N 帧之前已经等过第 N−2 帧的 fence，这时取第 N−2 帧
    // 的时间戳，补进它那一行（recordRefresh 返回的行号，按帧槽存着）。截图那一帧不量，不碰这里。
    std::array<std::optional<size_t>, kFramesInFlight> gpuRow;
    const auto collectGpu = [&](size_t frameSlot) {
        if (!gpuTimer) {
            return;
        }
        const std::optional<GpuTimer::Times> t = gpuTimer->readBack(static_cast<uint32_t>(frameSlot));
        if (!t.has_value()) {
            return;
        }
        Metrics::Gpu gpu;
        if (const std::optional<double> up = t->uploadMs()) {
            gpu.hasUpload = true;
            gpu.uploadMs = *up;
        }
        if (const std::optional<double> w = t->warpMs()) {
            gpu.hasWarp = true;
            gpu.warpMs = *w;
        }
        if (const std::optional<double> sc = t->sceneMs()) {
            gpu.hasScene = true;
            gpu.sceneMs = *sc;
        }
        if (const std::optional<double> bl = t->bloomMs()) {
            gpu.hasBloom = true;
            gpu.bloomMs = *bl;
        }
        if (const std::optional<double> mo = t->motionMs()) {
            gpu.hasMotion = true;
            gpu.motionMs = *mo;
        }
        gpu.compositeMs = t->compositeMs().value_or(0.0);
        gpu.frameMs = t->frameMs();
        if (gpuRow[frameSlot].has_value()) {
            metrics.recordGpu(*gpuRow[frameSlot], gpu);
            gpuRow[frameSlot].reset();
        }
        telemetry.recordGpu(gpu);
    };

    std::vector<double> frameMs;
    std::vector<double> poseDeltas;      // 每个上屏的神经帧：它的位姿到玩家相机的转角
    std::vector<double> warpApplied;     // 每个重投影的拍：实际转了多少度
    uint64_t clampedTicks = 0;
    // 重投影（B4）交给合成器的样子。不起作用时返回空指针。
    Composer::Warp composerWarp;
    const auto composerWarpOf = [&](const std::optional<cam::Warp>& warp, size_t frameSlot)
        -> const Composer::Warp* {
        if (!warp.has_value()) {
            return nullptr;
        }
        const WarpTarget::Slot slot = warpTargets->slot(frameSlot);
        composerWarp.image = slot.image;
        composerWarp.view = slot.view;
        composerWarp.set = slot.set;
        composerWarp.extent = warpTargets->extent();
        composerWarp.rotation = glm::mat3(warp->rotation);
        composerWarp.fx = static_cast<float>(intrinsics.fx);
        composerWarp.fy = static_cast<float>(intrinsics.fy);
        composerWarp.cx = static_cast<float>(intrinsics.cx);
        composerWarp.cy = static_cast<float>(intrinsics.cy);
        composerWarp.edgeFadePx = args.warpEdgeFade ? 28.0f : 0.0f;
        return &composerWarp;
    };
    // 无人机（C18）交给合成器的样子。不画无人机、或者不在飞时返回空指针，合成器走原来的路。
    Composer::Scene composerScene;
    // 这一刻解算完的光照（C19）：每拍从工作线程取一次；用固定的光、或者一张都还没解算完时是空
    std::optional<light::Estimate> lightEstimate;
    // 动态模糊（C20 的后半）要这一拍的这几样（composerMotionOf 用，记到 motionState 里）：玩家此刻的相机和无人机画的时候
    // 用的相机（都在上屏那一帧所属那一轮的基准里），机体和“飞行的世界系 → 基准”的变换
    glm::dmat4 sceneCameraInBase, sceneBackgroundCamera, sceneFlightToBase, sceneBodyInFlight;
    bool sceneHasBody = false;
    // dissolve：这一遍画不画溶解噪声（留图的第二遍不画，C21）；neuralFrame 是这一拍上屏的神经帧的序号，溶解噪声的种子；
    // drawDrone 是假时只画背景（留图里当背景参照的那一遍），这一拍的位姿照常记下
    const auto composerSceneOf = [&](const cam::PoseView& pose, const std::optional<cam::Warp>& warp,
                                     size_t frameSlot, const vk::Extent2D& targetExtent, bool dissolve = true,
                                     uint32_t neuralFrame = 0, bool drawDrone = true) -> const Composer::Scene* {
        sceneHasBody = false;
        if (!sceneTargets || (drone && !flightSim)) {
            return nullptr;
        }
        // 机体按“背景此刻对应的相机”投影（cam::backgroundCamera）：这一拍重投影了，背景是玩家此刻的朝向；
        // 没重投影是上屏那一帧的朝向；上屏的那一帧还没有位姿（连上以后的第一个 chunk）就用玩家此刻的相机。
        // 位置都取玩家此刻的，在那一帧所属那一轮的基准里
        const glm::dmat4 cameraInBase = pose.cameraInBase.value_or(camera.pose());
        const glm::dvec3 cameraAt = pose.cameraInBase.has_value() ? glm::dvec3((*pose.cameraInBase)[3]) : pose.cameraPos;
        const glm::dmat4 backgroundCamera = pose.frameC2w.has_value()
            ? cam::backgroundCamera(*pose.frameC2w, warp, cameraAt)
            : cameraInBase;
        sceneCameraInBase = cameraInBase;
        sceneBackgroundCamera = backgroundCamera;
        composerScene.targets = sceneTargets.get();
        composerScene.frameSlot = frameSlot;
        // 镜面环境光（C22）：立方图脏了在场景通道里拷进 GPU（rendering 开始以前）。只画背景的路径用不上
        composerScene.envUpload = [&drone](vk::raii::CommandBuffer& cmd) { drone->recordEnvUpload(cmd); };
        // 不画无人机、只要后处理（--post）：场景通道只画背景
        if (!drone) {
            composerScene.record = nullptr;
            return &composerScene;
        }
        // 机体：飞行的世界系 → 那一轮的基准。相机在那一轮基准里的位姿 · 相机在飞行世界系里的位姿的逆 ·
        // 机体在飞行世界系里的位姿（轴换成引擎的，米换成 u）。按 R 到 FIRST 的那一秒多里，相机和机体已经在新的一次
        // 起飞里、画面还是上一轮的，这个乘法把机体放回上一轮的基准里，和画面对得上
        const flight::State& state = flightSim->drone().state();
        const glm::dmat3 toEngine(flight::toEngineDir(glm::dvec3(1.0, 0.0, 0.0)),
                                  flight::toEngineDir(glm::dvec3(0.0, 1.0, 0.0)),
                                  flight::toEngineDir(glm::dvec3(0.0, 0.0, 1.0)));
        glm::dmat4 bodyInFlight(toEngine * glm::mat3_cast(state.attitude));
        bodyInFlight[3] = glm::dvec4(flight::toEnginePos(state.position, args.metersPerU), 1.0);
        const glm::dmat4 bodyInBase = cameraInBase * glm::inverse(camera.pose()) * bodyInFlight;
        sceneFlightToBase = cameraInBase * glm::inverse(camera.pose());
        sceneBodyInFlight = bodyInFlight;
        sceneHasBody = true;
        if (!drawDrone) {
            composerScene.record = nullptr;
            return &composerScene;
        }
        // 灯光：从画面解算的（C19；--sun 换掉太阳）在基准的坐标里，是按上屏那一帧的位姿换过来的，所以画面怎么转
        // 它都不动。--no-image-light 是 C18 的占位光，在背景相机的坐标里定，跟着画面转
        drone::Light light = lightEstimate.has_value() ? drone::lightFrom(*lightEstimate)
                                                       : drone::defaultLight(backgroundCamera);
        // 内参按 832×464 给，setFrame 按绘制的区域缩放；intrinsics 已经缩到流的像素上了，不能再缩一次
        const vk::Rect2D drawRect = Composer::fitRect(ring.extent(), targetExtent);
        drone->setMetalKnobs(metallicBoost, roughnessScale);
        drone->setFrame(frameSlot, backgroundCamera, sourceIntrinsics, drawRect.extent.width, drawRect.extent.height,
                        light, neuralFrame);
        composerScene.record = [&drone, body = bodyInBase, metresPerU = args.metersPerU, motors = state.motor,
                                flightT = flightSim->timeSeconds(), frameSlot, dissolve](vk::raii::CommandBuffer& cmd) {
            drone->record(cmd, frameSlot, body, metresPerU, motors, flightT, dissolve);
        };
        return &composerScene;
    };
    // 动态模糊（C20 的后半）交给合成器的样子。不开时返回空指针。
    // 上一拍的位姿记在 motionState 里；换了基准（上屏的那一帧换了轮）、相机跳了一下（按 R、换轮）的那一拍不做。
    // 快门打开时的位姿在上一拍到这一拍之间按快门的比例插值。背景的位移按玩家相机的旋转算；无人机的按它画的时候用的
    // 相机（背景此刻对应的相机）和机体的位姿算。什么都没动的那一拍两个旗子都是 0，整拍原样拷贝，逐字节不变
    struct MotionState {
        bool has = false;
        std::optional<uint32_t> rollout;          // 上一拍上屏的那一帧属于哪一轮；空是位姿未知
        glm::dmat4 cameraInBase{ 1.0 };           // 玩家此刻的相机（上一拍的）
        glm::dmat4 backgroundCamera{ 1.0 };       // 无人机画的时候用的相机（上一拍的）
        glm::dmat4 bodyInFlight{ 1.0 };           // 机体在飞行的世界系里的位姿（上一拍的）
        bool hasBody = false;
    } motionState;
    Composer::Motion composerMotion;
    const auto composerMotionOf = [&](uint32_t chunk, size_t frameSlot, const vk::Extent2D& targetExtent,
                                      uint32_t beat) -> const Composer::Motion* {
        if (!motionChain) {
            return nullptr;
        }
        const std::optional<uint32_t> rollout = track.rolloutOf(chunk);
        const double shutter = std::clamp(args.shutterDeg, 0.0, 360.0) / 360.0;
        // 内参按绘制区域缩放，主点加上绘制矩形左上角的偏移：和 Drone::setFrame 的像素是同一套
        const vk::Rect2D drawRect = Composer::fitRect(ring.extent(), targetExtent);
        cam::Intrinsics k = cam::scaledTo(sourceIntrinsics, drawRect.extent.width, drawRect.extent.height);
        k.cx += drawRect.offset.x;
        k.cy += drawRect.offset.y;
        // 两拍之间是连续的：同一轮、相机的位置没跳（一拍最多走 0.07 u）
        const bool continuous = motionState.has && motionState.rollout == rollout
            && glm::length(glm::dvec3(sceneCameraInBase[3] - motionState.cameraInBase[3])) < 0.2;
        // 两拍之间的旋转取快门的那一段：R = 现在 · 上一拍的转置 把那时的相机坐标换到现在的；按角度的比例缩。
        // 快门那一段的拖影（画面中心）不到 kMinStreakPx 个像素的算没转
        const double minTurnDeg = glm::degrees(std::atan(static_cast<double>(motion::kMinStreakPx) / k.fx));
        const auto exposure = [shutter, minTurnDeg](const glm::dmat3& now, const glm::dmat3& before, double cutDeg, bool& turned) {
            const glm::dmat3 total = now * glm::transpose(before);
            const double deg = cam::rotationDeg(total);
            turned = false;
            if (!(deg * shutter >= minTurnDeg) || deg >= cutDeg) {
                return glm::dmat3(1.0);          // 没转（拖影不到半个像素），或者跳了一下
            }
            const glm::dquat q = glm::normalize(glm::quat_cast(total));
            turned = true;
            return glm::mat3_cast(glm::angleAxis(glm::radians(deg * shutter), glm::axis(q)));
        };
        bool rotating = false;
        const glm::dmat3 playerExposure = continuous
            ? exposure(glm::dmat3(sceneCameraInBase), glm::dmat3(motionState.cameraInBase), 5.0, rotating) : glm::dmat3(1.0);
        // 无人机：画它用的相机和机体，各取快门打开时的位姿
        glm::dmat4 cameraOpen = sceneBackgroundCamera, bodyOpen = sceneBodyInFlight;
        bool droneMoving = false;
        if (continuous) {
            bool cameraTurned = false, bodyTurned = false;
            const glm::dmat3 cameraExposure = exposure(glm::dmat3(sceneBackgroundCamera),
                                                       glm::dmat3(motionState.backgroundCamera), 5.0, cameraTurned);
            const glm::dmat3 cameraOpenRotation = glm::dmat3(sceneBackgroundCamera) * cameraExposure;
            cameraOpen = sceneBackgroundCamera;
            cameraOpen[0] = glm::dvec4(glm::dvec3(cameraOpenRotation[0]), 0.0);
            cameraOpen[1] = glm::dvec4(glm::dvec3(cameraOpenRotation[1]), 0.0);
            cameraOpen[2] = glm::dvec4(glm::dvec3(cameraOpenRotation[2]), 0.0);
            cameraOpen[3] = glm::dvec4(glm::mix(glm::dvec3(sceneBackgroundCamera[3]),
                                                glm::dvec3(motionState.backgroundCamera[3]), shutter), 1.0);
            bool moved = rotating || cameraTurned;
            if (sceneHasBody && motionState.hasBody) {
                const glm::dmat3 bodyExposure = exposure(glm::dmat3(sceneBodyInFlight), glm::dmat3(motionState.bodyInFlight),
                                                        180.0, bodyTurned);
                const glm::dmat3 bodyOpenRotation = glm::dmat3(sceneBodyInFlight) * bodyExposure;
                bodyOpen = sceneBodyInFlight;
                bodyOpen[0] = glm::dvec4(glm::dvec3(bodyOpenRotation[0]), 0.0);
                bodyOpen[1] = glm::dvec4(glm::dvec3(bodyOpenRotation[1]), 0.0);
                bodyOpen[2] = glm::dvec4(glm::dvec3(bodyOpenRotation[2]), 0.0);
                bodyOpen[3] = glm::dvec4(glm::mix(glm::dvec3(sceneBodyInFlight[3]), glm::dvec3(motionState.bodyInFlight[3]), shutter), 1.0);
                // 机体挪了多少：换到屏幕上快门那一段不到 kMinStreakPx 个像素的算没动（悬停时的微小抖动不糊）
                const double distance = std::max(glm::length(glm::dvec3(sceneBackgroundCamera[3] - sceneFlightToBase[3])), 0.1);
                moved = moved || bodyTurned
                    || glm::length(glm::dvec3(sceneBodyInFlight[3] - motionState.bodyInFlight[3])) * shutter
                        > static_cast<double>(motion::kMinStreakPx) * distance / k.fx;
            }
            droneMoving = moved;
        }
        MotionUniforms uniforms;              // 机体不动时是单位矩阵，着色器不读它（旗子是 0）
        if (droneMoving) {
            // 和 Drone::record 一样：机体的矩阵乘上 1 / 米每 u（米换成 u）
            const auto scaled = [&](glm::dmat4 m) {
                for (int column = 0; column < 3; ++column) {
                    m[column] *= 1.0 / args.metersPerU;
                }
                return m;
            };
            uniforms.camToBaseNow = glm::mat4(sceneBackgroundCamera);
            uniforms.baseToCamOpen = glm::mat4(glm::inverse(cameraOpen));
            uniforms.baseToBodyNow = glm::mat4(glm::inverse(scaled(sceneFlightToBase * sceneBodyInFlight)));
            uniforms.bodyToBaseOpen = glm::mat4(scaled(sceneFlightToBase * bodyOpen));
        }
        if (droneMoving) {
            // 机体中心的位移，给背景的拖影当第一步的猜测（MotionUniforms 的 centre）
            const glm::vec2 centre = motion::centreVelocity(uniforms, k);
            uniforms.centre = glm::vec4(centre, 0.0f, 0.0f);
        }
        composerMotion = Composer::Motion{ motionChain.get(), frameSlot, MotionPush{
            glm::vec4(k.fx, k.fy, k.cx, k.cy),
            glm::vec4(static_cast<float>(targetExtent.width), static_cast<float>(targetExtent.height),
                      static_cast<float>(beat % 16777215u), static_cast<float>(args.motionSamples)),
            glm::vec4(static_cast<float>(args.motionMaxPx), static_cast<float>(drone::kNearPlane), rotating ? 1.0f : 0.0f,
                      droneMoving ? 1.0f : 0.0f),
            glm::vec4(glm::vec3(playerExposure[0]), 0.0f), glm::vec4(glm::vec3(playerExposure[1]), 0.0f),
            glm::vec4(glm::vec3(playerExposure[2]), 0.0f) } };
        motionChain->setUp(frameSlot, uniforms);
        motionState = MotionState{ true, rollout, sceneCameraInBase, sceneBackgroundCamera, sceneBodyInFlight, sceneHasBody };
        return &composerMotion;
    };
    // 后处理（C20）交给合成器的样子。不开时返回空指针。
    Composer::Post composerPost;
    const auto composerPostOf = [&](size_t frameSlot) -> const Composer::Post* {
        if (!postChain) {
            return nullptr;
        }
        composerPost.chain = postChain.get();
        composerPost.frameSlot = frameSlot;
        composerPost.config = postConfig;
        return &composerPost;
    };
    // 新的一张神经帧要上屏了：把它的像素交给工作线程去解算光照（C19；像素传给纹理环以后就没有别人用了，所有权
    // 一起交过去，解算完丢掉）。方向按这一帧自己的位姿（ACK 回显的）换到那一帧所属那一轮的基准里，无人机也在这个
    // 坐标里画；位姿未知的帧（连上以后的第一个 chunk）按玩家此刻的相机
    const auto pushLight = [&](VideoFrame& frame, int64_t atNs) {
        if (!imageLight) {
            return;
        }
        const cam::PoseView framePose = cam::poseView(camera, track, frame.chunk, frame.idx);
        const glm::dmat3 frameToBase = framePose.frameC2w.has_value()
            ? glm::dmat3(*framePose.frameC2w) : glm::dmat3(camera.pose());
        const std::optional<uint32_t> rollout = track.rolloutOf(frame.chunk);
        imageLight->submit(std::move(frame.rgba), hello.width, hello.height, intrinsics, frameToBase, atNs,
                           rollout.value_or(0));
    };
    uint64_t presented = 0;
    uint64_t hiddenTicks = 0;
    uint64_t neuralShown = 0;
    int64_t firstFrameTick = -1;      // 上屏第一个神经帧的那一拍的序号（presented 当时的值）
    uint64_t seenRestarts = decodeLoop->restarts();
    uint32_t controlSeq = 0;
    uint32_t pingId = 0;
    int64_t nextPingNs = startNs;
    int64_t nextPacedTickNs = startNs;
    int64_t previousPresentNs = 0;
    bool previousPresented = false;
    bool rebuildRequested = false;
    uint16_t lastHeldKeys = 0;

    std::optional<VideoFrame> pendingFrame;
    int64_t pendingDequeueNs = 0;
    size_t pendingDepthDequeue = 0;
    std::optional<VideoFrame> activeFrameMeta;
    int64_t activeDequeueNs = 0;
    size_t activeDepthDequeue = 0;
    std::optional<size_t> activeSlot;

    while (!quitRequested && (!window || !window->shouldClose())) {
        if (window) {
            window->pollEvents();
        }
        const int64_t now = nowNs();
        if (neuralShown > 0 && firstFrameNs == 0) {
            firstFrameNs = now;
        }
        // --script-pause：没有窗口时按不了空格，到点替玩家按。和真按空格走同一条路（下面发 CONTROL 带上暂停的旗子，
        // 节拍器停表），解除以后引擎接着出帧，画面从停下的那一帧接着放（B1）
        if (!args.scriptPause.empty() && !window && firstFrameNs != 0) {
            const double since = static_cast<double>(now - firstFrameNs) / static_cast<double>(kNsPerSecond);
            bool wantPause = false;
            for (const auto& w : args.scriptPause) {
                wantPause = wantPause || (w.first <= since && since < w.second);
            }
            if (wantPause != paused) {
                paused = wantPause;
                pacer.setPaused(paused);
                printf("脚本：%s（第一个神经帧上屏以后 %.3f 秒）\n", paused ? "暂停" : "解除暂停", since);
                fflush(stdout);
            }
        }
        if (durationSeconds > 0.0 &&
            now - startNs >= static_cast<int64_t>(durationSeconds * static_cast<double>(kNsPerSecond))) {
            break;
        }
        if (args.untilFrame > 0 && pacer.shown() != Pacer::kNoFrame && pacer.shown() >= args.untilFrame) {
            break;      // --until-frame：这一帧已经上屏了（上一拍），截图取的就是它
        }
        if (args.dumpBeats && args.durationSeconds == 0.0 && firstFrameTick >= 0 &&
            static_cast<int64_t>(presented) - 1 - firstFrameTick >= args.dumpBeats->last) {
            break;      // --dump-beats 不带 --duration-s：第“止”拍上屏了（上一拍）就退，最后两拍的读回收尾时读
        }
        if (bridge.disconnected()) {
            break;
        }

        // 解码线程看到帧号倒退（云端重开）：把节拍器也回到起步
        const uint64_t restarts = decodeLoop->restarts();
        if (restarts != seenRestarts) {
            seenRestarts = restarts;
            pacer.reset(now);
            pendingFrame.reset();
        }
        if (resetRequested) {
            frameBuffer->clear();
            pacer.reset(now);
            pendingFrame.reset();
            // 玩家按了 R：相机现在就归零，进到下一轮的基准里。它的 ACK 过一会儿才到，到了不再归一次
            camera.reset(now, track.rollouts());
            appliedStartNs = 0;
            if (flightSim) {
                if (window) {
                    // 带窗口按 R：机体现在就重新起飞。屏幕冻在上一轮的最后一帧上（activeFrameMeta 和环槽还在），
                    // 机体直接归位悬停、杆马上能用；新一轮首帧到了不再重一次（flightResetNow 按住下面发
                    // CONTROL 时的 pending）。“挪到首帧那一拍”是给没人看的连上和 --script-reset 的：玩家
                    // 看着呢，按了没反馈、三四秒后突然跳回去，就是“基本无用”（12 月 16 日本人试过）
                    flightSim->reset();
                    flightInput.reset(flightSim->drone().hoverThrottle());
                    flightScriptStarted = false;
                    flightResetNow = true;
                } else {
                    // 离屏的 --script-reset 和连上的重开：机体重置挪到新一轮首帧上屏的那一拍（B3b 的
                    // 测量语义，端到端和 C17 以后的数据按它钉着）
                    flightPendingReset = true;
                }
            }
        }

        // 节拍器决策：这一拍要不要换神经帧；顺带记下这一拍是不是欠载后的重复
        const uint64_t repeatsBefore = pacer.stats().repeats;
        const auto dueId = pacer.tick(now, [&](uint64_t due) { return frameBuffer->look(due); });
        const bool isUnderrunRepeat = pacer.stats().repeats > repeatsBefore;
        if (dueId.has_value()) {
            if (auto frame = frameBuffer->take(*dueId)) {
                pendingFrame = std::move(*frame);
                pendingDequeueNs = nowNs();
                pendingDepthDequeue = frameBuffer->look(FrameBuffer::kNoFrame).count;
                if (flightSim && flightPendingReset) {
                    // B3b：新的一次起飞在它第一帧上屏的那一拍才开始：可见的背景从新一轮的首帧开始，机体跟着
                    // 一起开始，不然机体在没人看的时候就飞出去一截（第一遍端到端里第一帧上机体在 3.04 米，不是
                    // 2.2 米）。脚本的时钟跟着 flightScriptStarted 的重置从头走
                    flightSim->reset();
                    flightInput.reset(flightSim->drone().hoverThrottle());
                    flightScriptStarted = false;
                    flightPendingReset = false;
                }
            }
        }

        for (const wire::Stats& s : bridge.takePendingStats()) {
            metrics.recordStats(s);
        }
        for (int64_t rtt : bridge.takePendingRttNs()) {
            metrics.recordRttNs(rtt);
        }

        // 每拍发一条 CONTROL，每秒 5 次 PING
        const FrameBuffer::View view = frameBuffer->look(FrameBuffer::kNoFrame);
        telemetry.maybeSampleDepth(now, view.count);
        // ACK：引擎每个 chunk 实际用的位姿，和它消费的是哪一条 CONTROL
        for (const wire::Ack& ack : bridge.takePendingAcks()) {
            track.applyAck(ack);
            metrics.recordAck(ack, static_cast<uint32_t>(track.rollouts() - 1), now);     // B5：按序号回推用
            if (ack.appliedTClient.has_value()) {
                appliedStartNs = *ack.appliedTClient;
            }
            const bool first = (ack.flags & wire::ack::kFirst) != 0;
            if (first && awaitingFresh) {
                // B3b：这是重开换来的新一轮首块。上一轮的剩帧（连上时在途的那一块、按 R 以后还在途的）不看
                awaitingFresh = false;
                decodeLoop->holdFrames(false);
                decodeLoop->dropFramesBefore(ack.chunk);
            }
            // 按拍走的测量模式（--flight-fixed-step）里，起飞以后 2 秒内来的 FIRST 不拿来重新起飞：连上以后的那一次重开
            // 换来的 FIRST 到的那一拍随下一块什么时候开始变（量到 13 到 57 拍），拿了它重新起飞，同一拍上两次运行的物理
            // 状态就不一样了。相机的基准照常归零（重开以后的帧才带回显的位姿）
            const bool startupFirst = args.flightFixedStep && flightClockNs - flightClockStartNs < 2 * kNsPerSecond;
            if (first && track.rollouts() - 1 != camera.rollout()) {
                // 引擎自己重开了一轮（一轮 361 帧到头），相机还在上一轮的基准里：跟着归零。画面要一秒多
                // 以后才回到首帧，这期间上屏的帧属于上一轮，poseView 比的时候会把相机换回那一轮的基准。
                camera.reset(now, track.rollouts() - 1);
                if (flightSim && !startupFirst) {
                    // 引擎重开一轮，也就是新的一次起飞。不在这里重置：B3b 以后 FIRST 和它那一帧上屏之间隔着
                    // 一秒多（剩帧不看、攒起步深度），提前重置的话机体在没人看的时候就走了一截
                    flightPendingReset = true;
                }
            }
        }

        uint16_t heldKeys = window ? readControlKeys(*window) : 0;
        if (args.scriptKeys && !window && !flightSim) {
            // 照 lingbot play 的脚本（lingbot/play/window.py 的 ScriptedKeys）：从第一个神经帧起的
            // 0.1 秒后开始，每 2.5 秒按 0.4 秒 W
            if (neuralShown > 0 && !scriptStarted) {
                scriptStarted = true;
                scriptStartNs = now;
            }
            const double t = static_cast<double>(now - scriptStartNs) / static_cast<double>(kNsPerSecond);
            const double phase = std::fmod(t - 0.1, 2.5);
            if (scriptStarted && t >= 0.1 && phase < 0.4) {
                heldKeys |= wire::keys::kW;
            }
        }
        if (args.scriptLook && !window && !flightSim && !(lookDone && args.scriptLookEverySeconds <= 0.0)) {
            // --script-look：第一个神经帧上屏 args.scriptLookDelaySeconds 秒以后（默认 0.1），把相机转到给定的
            // 朝向，到了就不再动。每拍最多转
            // 0.75 度，就是方向键（每秒 45 度）在 60 Hz 下一拍的量，所以看起来和按住方向键一样。给法用鼠标
            // 位移，不用方向键：位移不随这一拍的长短变，落点正好是要的朝向，按住方向键则一拍被拖长就过头。
            // 符号照引擎的映射：向右的鼠标让偏航增加（向右），向下的鼠标让俯仰减小（抬头）。
            if (neuralShown > 0 && !lookStarted) {
                lookStarted = true;
                lookStartNs = now;
                lookLeftYawDeg = args.scriptYawDeg;                             // 周期的走法：一开始还差整个落点
                lookLeftPitchDeg = args.scriptPitchDeg;
                prevLookYawDeg = camera.look().yawDeg;
                prevLookPitchDeg = camera.look().pitchDeg;
            }
            // --script-look-every：到了以后隔这么久，落点再挪同样多，再转一次
            if (lookDone && args.scriptLookEverySeconds > 0.0 &&
                now - lookDoneNs >= static_cast<int64_t>(args.scriptLookEverySeconds * static_cast<double>(kNsPerSecond))) {
                lookLeftYawDeg += args.scriptYawDeg;
                lookLeftPitchDeg += args.scriptPitchDeg;
                lookDone = false;
            }
            if (lookStarted &&
                now - lookStartNs >= static_cast<int64_t>(args.scriptLookDelaySeconds * static_cast<double>(kNsPerSecond))) {
                const cam::Look look = camera.look();
                // 周期的走法先扣掉上一拍实际转过去的（偏航会绕回 ±180 度，差值也绕一次）。一拍最多转 1.5 度（45 度每秒乘
                // 一个拖长的拍），差得更多是相机被重置了（引擎重开一轮、按 R 时 camera.reset 把朝向归零），不算转过的。
                // 12 月 16 日在真模型上踩到：每 22 秒重开一轮，朝向从 80 度回到 0，差值当成倒退 80 度，接着多转了 80 度
                constexpr double kMaxTurnedDeg = 1.5;
                if (args.scriptLookEverySeconds > 0.0) {
                    const double turnedYaw = std::remainder(look.yawDeg - prevLookYawDeg, 360.0);
                    const double turnedPitch = look.pitchDeg - prevLookPitchDeg;
                    if (std::fabs(turnedYaw) < kMaxTurnedDeg) {
                        lookLeftYawDeg -= turnedYaw;
                    }
                    if (std::fabs(turnedPitch) < kMaxTurnedDeg) {
                        lookLeftPitchDeg -= turnedPitch;
                    }
                }
                prevLookYawDeg = look.yawDeg;
                prevLookPitchDeg = look.pitchDeg;
                const double yawLeft = args.scriptLookEverySeconds > 0.0 ? lookLeftYawDeg : args.scriptYawDeg - look.yawDeg;
                const double pitchLeft = args.scriptLookEverySeconds > 0.0
                    ? lookLeftPitchDeg : args.scriptPitchDeg - look.pitchDeg;    // 还差多少度
                const bool wasDone = lookDone;
                lookDone = std::fabs(yawLeft) < 1e-6 && std::fabs(pitchLeft) < 1e-6;
                if (lookDone && !wasDone) {
                    lookDoneNs = now;
                }
                // 差多少就给多少，最多一拍的量。相机有转速上限（45 度/秒乘这一拍的长短），很短的一拍转不满
                // 一拍的量：那就下一拍接着补，补到不差为止，所以不看“这一拍转了多少”，只看还差多少。
                constexpr double kStepDeg = cam::kDegPerSecond * static_cast<double>(kTickNs) / kNsPerSecond;   // 0.75
                const double perPixel = 1.0 / camera.config().mouseDegPerPixel;
                if (!lookDone) {
                    mouseDx += static_cast<float>(std::clamp(yawLeft, -kStepDeg, kStepDeg) * perPixel);
                    mouseDy -= static_cast<float>(std::clamp(pitchLeft, -kStepDeg, kStepDeg) * perPixel);
                }
            }
        }
        lastHeldKeys = heldKeys;

        // 客户端相机走一拍。--fly（C17）：先把飞行推到现在，追尾相机的位姿交给 camera.drive()，键鼠是飞机的摇杆，
        // 不发给云端。不开 --fly：按键和这一拍攒下的鼠标位移。--poses 时都把窗口里的 4 个相对位姿发出去
        telemetry.flight.reset();
        flight::Sticks sticks;      // 飞行时这一拍的杆量，记进 CONTROL 那一行（B）；不飞时是 0
        if (flightSim) {
            const double dt = std::min(static_cast<double>(now - flightInputNs) / static_cast<double>(kNsPerSecond), 0.1);
            flightInputNs = now;
            if (args.scriptFlight && !window) {
                // --script-flight：和 --script-look 一样从第一个神经帧上屏起算
                if (neuralShown > 0 && !flightScriptStarted) {
                    flightScriptStarted = true;
                    flightScriptStartNs = now;
                    flightClockStartNs = flightClockNs;
                }
                // --flight-fixed-step：时钟按拍走，每拍正好 1/60 秒。按墙上的钟走时两次运行差几十毫秒，同一帧上机体的位置和
                // 相机的朝向就不一样，带不带一个效果的两张没法逐像素比
                if (args.flightFixedStep && flightScriptStarted) {
                    flightClockNs += kTickNs;
                }
                const double t = static_cast<double>(args.flightFixedStep ? flightClockNs - flightClockStartNs : now - flightScriptStartNs)
                    / static_cast<double>(kNsPerSecond);
                const flight::Telemetry tel = flightSim->telemetry();
                // 风从哪来：定常风的方向反过来
                const glm::dvec3 from = -flightSim->wind().steadyDirection();
                sticks = flight::FlightScript().at(flightScriptStarted ? t : 0.0, tel.headingDeg,
                                                   glm::degrees(std::atan2(from.y, from.x)),
                                                   flightSim->drone().hoverThrottle());
            } else {
                sticks = flightInput.update(dt, heldKeys, mouseDx, mouseDy);
            }
            flightSim->advance(args.flightFixedStep ? flightClockNs : now, sticks);     // drive 还是按真的钟：位姿窗口的时间戳要和别处一致
            camera.drive(now, flightSim->camera().poseEngine());
            telemetry.flight = flightSim->telemetry();
            telemetry.flightManual = flightManual;
            telemetry.stickRoll = static_cast<float>(sticks.roll);
            telemetry.stickPitch = static_cast<float>(sticks.pitch);
        } else {
            camera.update(now, heldKeys, mouseDx, mouseDy);
        }
        wire::Control control;
        control.seq = ++controlSeq;
        control.tClient = now;
        control.keys = flightSim ? uint16_t{0} : heldKeys;     // 飞行时键鼠是摇杆，不发给云端
        control.bufferDepth = static_cast<uint16_t>(std::min<size_t>(view.count, 65535));
        control.bufferTarget = static_cast<uint16_t>(targetFrames);     // B1：桥接按“目标加余量”挡下一个 chunk
        control.dx = flightSim ? 0.0f : mouseDx;
        control.dy = flightSim ? 0.0f : mouseDy;
        control.flags = (paused ? wire::ctrl::kPause : 0) |
                        ((resetRequested || sendReset) ? wire::ctrl::kReset : 0) |
                        (quitRequested ? wire::ctrl::kQuit : 0);
        if (args.poses) {
            const bool anchor = (control.flags & wire::ctrl::kReset) != 0;   // 重开的那一条带单位矩阵
            const std::optional<glm::dmat4> engineBase = anchor
                ? std::nullopt
                : track.latestPose(camera.rollout());
            const std::array<glm::dmat4, cam::kSlots> poses = camera.windowPoses(appliedStartNs, now, engineBase);
            for (const glm::dmat4& p : poses) {
                float flat[16];
                cam::toRowMajor(anchor ? glm::dmat4(1.0) : p, flat);
                control.poses.insert(control.poses.end(), flat, flat + 16);
            }
            control.flags |= wire::ctrl::kPoses;
        }
        // B5：发出去的每一条 CONTROL 记一行（线上的是什么、窗口动了多少、玩家这一拍的原始输入）。要在下面把
        // 鼠标的位移清掉以前记：飞行时 CONTROL 里的 dx、dy 是 0，原始的位移只在这里留得下
        metrics.recordControl(control, appliedStartNs, heldKeys, mouseDx, mouseDy, flightSim.has_value(),
                              sticks.roll, sticks.pitch, sticks.yaw, sticks.throttle);
        // 输入叠层的鼠标小点带一点阻尼，不然单帧瞬移看不清
        overlayMouseDx = overlayMouseDx * 0.7f + mouseDx;
        overlayMouseDy = overlayMouseDy * 0.7f + mouseDy;
        mouseDx = 0.0f;
        mouseDy = 0.0f;
        resetRequested = false;
        sendReset = false;
        client->sendControl(control);
        if ((control.flags & wire::ctrl::kReset) != 0 && !args.noStaleDrop) {
            awaitingFresh = true;      // B3b：等重开换来的带 FIRST 的 ACK
            decodeLoop->holdFrames(true);   // 中间的帧（剩块和重开之间的老块）不接进缓冲
            if (flightSim && !flightResetNow) {
                flightPendingReset = true;   // 机体在它第一帧上屏的那一拍才重置（连上的这一次也走这里）
            }
        }
        flightResetNow = false;
        // --script-reset：没有窗口时按不了 R，到点替玩家按。下一拍的开头处理，和真按 R 是同一条路（resetRequested）；
        // 机体的重置时机不同：带窗口的 R 立即重新起飞，这里保持 B3b 的测量语义、挪到新一轮首帧上屏的那一拍
        if (args.scriptResetSeconds > 0.0 && !window && !scriptResetDone && firstFrameNs != 0 &&
            now - firstFrameNs >= static_cast<int64_t>(args.scriptResetSeconds * static_cast<double>(kNsPerSecond))) {
            resetRequested = true;
            scriptResetDone = true;
        }

        if (now >= nextPingNs) {
            const wire::Ping ping{ .tSend = now, .id = ++pingId };
            bridge.recordPing(ping);
            client->sendPing(ping);
            nextPingNs = std::max(nextPingNs + kPingIntervalNs, now);
        }

        if (quitRequested) {
            break;
        }

        if (window) {
            if (window->takeResizeFlag()) {
                rebuildRequested = true;
            }
            if (rebuildRequested) {
                rebuildRequested = !rebuildSwapchain();
            }
            if (!windowHasVisiblePart(window->getNativeWindow()) ||
                swapchain->getExtent().width == 0 || swapchain->getExtent().height == 0) {
                ++hiddenTicks;
                previousPresented = false;
                nextPacedTickNs = std::max(nextPacedTickNs + kTickNs, now);
                std::this_thread::sleep_until(std::chrono::steady_clock::time_point(
                    std::chrono::nanoseconds(nextPacedTickNs)));
                continue;
            }
        }

        const size_t frameSlot = presented % kFramesInFlight;
        FrameSync& frame = frames[frameSlot];
        if (device.getDevice().waitForFences(*frame.fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("等 fence 失败");
        }
        collectGpu(frameSlot);
        // 逐拍留图：这一槽上一回留的图（帧槽数那么拍以前）GPU 写完了，读回来交给后台线程
        if (beatDump && beatPending[frameSlot].has_value()) {
            beatDump->push(*beatPending[frameSlot], offscreen->readBeatPixels(frameSlot));
            beatPending[frameSlot].reset();
        }

        Composer::Target target;
        uint32_t imageIndex = 0;
        vk::raii::Semaphore* waitSem = nullptr;
        vk::raii::Semaphore* signalSem = nullptr;
        if (swapchain) {
            const O5MSwapchain::AcquireResult acquired = swapchain->acquire(frame.imageAvailable);
            if (acquired.needsRebuild) {
                rebuildRequested = !rebuildSwapchain();
                frame.imageAvailable = vk::raii::Semaphore(device.getDevice(), vk::SemaphoreCreateInfo());
                previousPresented = false;
                continue;
            }
            imageIndex = acquired.imageIndex;
            target = Composer::Target{
                .image = swapchain->getImages()[imageIndex],
                .view = *swapchain->getViews()[imageIndex],
                .extent = swapchain->getExtent(),
                .format = swapchain->getFormat(),
                .usage = vk::ImageUsageFlagBits::eColorAttachment,
                .present = true,
            };
            waitSem = &frame.imageAvailable;
            signalSem = &renderFinished[imageIndex];
        } else {
            target = offscreen->target(frameSlot);
        }

        const Bridge::Snapshot snap = bridge.snapshot();
        const int64_t submitNs = nowNs();
        float deltaSeconds = 1.0f / 60.0f;
        if (previousPresented) {
            const double dtMs = static_cast<double>(submitNs - previousPresentNs) / kNsPerMs;
            frameMs.push_back(dtMs);
            telemetry.recordFrameInterval(dtMs);
            deltaSeconds = static_cast<float>(dtMs / 1000.0);
        }
        previousPresentNs = submitNs;
        previousPresented = true;

        bool upload = false;
        if (pendingFrame.has_value()) {
            activeSlot = ring.stage(*pendingFrame);
            upload = true;
            telemetry.recordNeuralShown(*pendingFrame, pendingDequeueNs, submitNs,
                                        snap.bestRttNs.has_value(), snap.offsetNs);
            pushLight(*pendingFrame, submitNs);      // 像素已经传上去了，rgba 从这里起归工作线程
            activeFrameMeta = std::move(*pendingFrame);
            activeFrameMeta->rgba.clear();
            activeFrameMeta->rgba.shrink_to_fit();
            activeDequeueNs = pendingDequeueNs;
            activeDepthDequeue = pendingDepthDequeue;
            pendingFrame.reset();
            ++neuralShown;
        }
        // 拍号（逐拍留图用）：从上屏第一个神经帧的那一拍数起，那一拍是 0；之前没有拍号（-1）。
        // 只在这一拍换了神经帧时认：第一个神经帧在画面上的那几拍 neuralShown 也等于 1
        if (upload && neuralShown == 1) {
            firstFrameTick = static_cast<int64_t>(presented);
        }
        const int64_t beat = firstFrameTick < 0 ? -1 : static_cast<int64_t>(presented) - firstFrameTick;

        const std::optional<uint32_t> serverDropped = snap.latestStats.has_value()
            ? std::optional<uint32_t>(snap.latestStats->droppedChunks)
            : std::nullopt;
        // 玩家此刻的相机，和上屏的这一帧生成时的相机。只在上屏新的神经帧时量一次，重复的帧不算
        const cam::PoseView pose = cam::poseView(
            camera, track, activeFrameMeta ? activeFrameMeta->chunk : 0, activeFrameMeta ? activeFrameMeta->idx : 0);
        if (upload && pose.frame.has_value()) {
            poseDeltas.push_back(pose.deltaDeg);
        }
        // 重投影（B4）：把画面从帧的相机转到玩家此刻的相机。帧的位姿未知、--no-warp、差角不到 0.01 度时
        // 都是空，这一拍走原来的路，不重采样。
        const std::optional<cam::Warp> warp = (pose.frameC2w.has_value() && !args.noWarp)
            ? cam::reproject(*pose.frameC2w, *pose.cameraInBase, reprojectConfig)
            : std::nullopt;
        if (warp.has_value()) {
            warpApplied.push_back(warp->appliedDeg);
            if (warp->clamped) {
                ++clampedTicks;
            }
        }
        // 光照（C19）：取这一刻解算完的估计，给这一拍的着色、CSV 和 HUD。用固定的光时是空，那几列留空、HUD 没有那一段。
        // 现场的倍率乘在输出上（不进平滑的状态），着色、CSV 和 HUD 看到的都是倍率以后的
        lightEstimate = imageLight ? imageLight->current() : std::nullopt;
        if (lightEstimate && (lightAmbientScale != 1.0 || lightSunScale != 1.0)) {
            lightEstimate = light::scaled(*lightEstimate, lightAmbientScale, lightSunScale);
        }
        // 镜面环境光（C22）：立方图换了一代才拷一份给 Drone（CPU 侧标脏，上传在场景通道里）。
        // --no-specular-env 时连生成号都不看
        if (imageLight && !args.noSpecularEnv && imageLight->cubeGeneration() != envGeneration) {
            envGeneration = imageLight->cubeGeneration();
            drone->setSpecularEnv(imageLight->cube());
        }
        telemetry.light = metricsLight(lightEstimate);
        telemetry.lightManualSun = args.hasSun;
        telemetry.lightAmbientScale = lightAmbientScale;
        telemetry.lightSunScale = lightSunScale;
        telemetry.hasDrone = drone != nullptr;
        telemetry.metallicBoost = metallicBoost;
        telemetry.roughnessScale = roughnessScale;
        gpuRow[frameSlot] = metrics.recordRefresh(
            submitNs, activeFrameMeta ? &*activeFrameMeta : nullptr,
            activeDequeueNs, activeDepthDequeue, view.count,
            upload, isUnderrunRepeat, pacer.stats(), frameBuffer->overflowed(),
            snap.bestRttNs.has_value(), snap.offsetNs, serverDropped, metricsPose(pose, warp),
            metricsFlight(telemetry.flight), telemetry.light);

        Composer::Overlay overlay;
        if (hudVisible) {
            HudData hudData = telemetry.buildHudData(
                args, hello, deviceName, streamFps, paused, pacer, view.count, snap,
                heldKeys, overlayMouseDx, overlayMouseDy, pose, warp, gpuSupport.supported, reprojectConfig.maxDeg);
            hud.build(target.extent, queryContentScale(window.get(), target.extent),
                      deltaSeconds, hudData, debugVisible, debugVisible);
            overlay = [&hud](vk::raii::CommandBuffer& cmd) { hud.record(cmd); };
        }

        device.getDevice().resetFences(*frame.fence);
        frame.command.reset();
        const Composer::Timing timing{ gpuTimer.get(), static_cast<uint32_t>(frameSlot) };
        // 留图的拍带着读回通道，不量 GPU 的时间（带读回通道的那一帧不代表常规帧，render/Composer.h）
        const bool dumpBeat = beatDump && beatDump->wants(beat);
        const Composer::Readback beatBuffer = dumpBeat ? offscreen->beatReadback(frameSlot) : Composer::Readback{};
        // 先问场景（它记下这一拍的位姿），再问动态模糊（要用上一拍和这一拍的），所以不写在参数里
        const Composer::Scene* sceneSpec = composerSceneOf(pose, warp, frameSlot, target.extent, true,
                                                          static_cast<uint32_t>(neuralShown));
        const Composer::Motion* motionSpec = composerMotionOf(activeFrameMeta ? activeFrameMeta->chunk : 0, frameSlot, target.extent,
                                                              static_cast<uint32_t>(presented));
        composer.draw(ring, activeSlot, upload, target, overlay,
                      frame.command, &frame.fence, waitSem, signalSem, dumpBeat ? &beatBuffer : nullptr,
                      gpuTimer && !dumpBeat ? &timing : nullptr, composerWarpOf(warp, frameSlot),
                      sceneSpec, composerPostOf(frameSlot), motionSpec);
        if (dumpBeat) {
            BeatDump::Info info;
            info.beat = beat;
            info.submitNs = submitNs;
            info.chunk = activeFrameMeta ? activeFrameMeta->chunk : 0;
            info.idx = activeFrameMeta ? activeFrameMeta->idx : 0;
            info.upload = upload;
            // 位姿未知（连上以后的第一个 chunk、上一轮的帧）时记 NaN，beats.csv 里那一格留空，和 client_frames.csv 一样
            info.poseDeltaDeg = pose.frame.has_value() ? pose.deltaDeg : std::numeric_limits<double>::quiet_NaN();
            info.warpAppliedDeg = warp.has_value() ? warp->appliedDeg : 0.0;
            // 同一拍再画一遍不做动态模糊的：同一张神经帧、同一个物理状态，只差这一个开关。先等这一拍画完、把它的像素
            // 读走（两次提交之间 GPU 一侧没有依赖，这样第二遍开始以前第一遍一定结束了），再用同一个命令缓冲、同一个
            // 读回缓冲画第二遍，等这一槽下一回用时读。不走上传，不量时间，没有叠层（留图本来就要 --no-hud）
            // 溶解噪声（C21）的第二遍（--dump-ab-no-dissolve）同理，只差这一个开关；两个都给时第二遍两样都不做。
            // 动态模糊的参数不重算（composerMotionOf 记着上一拍的位姿，调两次就乱了），溶解的场景再问一次（没有这种状态）
            const bool dissolveOn = args.dumpAbNoDissolve && args.dissolve > 0.0 && drone && flightSim && sceneTargets;
            const bool offMotion = args.dumpAbNoMotionBlur && motionSpec != nullptr;
            // 不画无人机的那一遍（--dump-ab-no-drone）：同一拍的背景，量无人机占了多少像素、溶解噪声丢掉多少用
            const bool bgWanted = args.dumpAbNoDrone && drone && flightSim && sceneTargets;
            // 每一遍画完先等上一遍的 fence、把它的像素连着它的说明交出去，再画下一遍；最后这一遍的像素等这一槽下一回用时读
            const auto pushPrevious = [&](uint8_t variant) {
                if (device.getDevice().waitForFences(*frame.fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
                    throw std::runtime_error("留图的第二遍等 fence 失败");
                }
                BeatDump::Info previous = info;
                previous.variant = variant;
                beatDump->push(previous, offscreen->readBeatPixels(frameSlot));
                device.getDevice().resetFences(*frame.fence);
                frame.command.reset();
            };
            if (offMotion || dissolveOn) {
                pushPrevious(0);
                const Composer::Scene* offScene = dissolveOn
                    ? composerSceneOf(pose, warp, frameSlot, target.extent, false, static_cast<uint32_t>(neuralShown)) : sceneSpec;
                composer.draw(ring, activeSlot, false, target, Composer::Overlay{}, frame.command, &frame.fence, nullptr, nullptr,
                              &beatBuffer, nullptr, composerWarpOf(warp, frameSlot), offScene, composerPostOf(frameSlot),
                              offMotion ? nullptr : motionSpec);
                info.variant = 1;
            }
            if (bgWanted) {
                pushPrevious(info.variant);
                const Composer::Scene* bgScene = composerSceneOf(pose, warp, frameSlot, target.extent, true,
                                                                static_cast<uint32_t>(neuralShown), false);
                composer.draw(ring, activeSlot, false, target, Composer::Overlay{}, frame.command, &frame.fence, nullptr, nullptr,
                              &beatBuffer, nullptr, composerWarpOf(warp, frameSlot), bgScene, composerPostOf(frameSlot), motionSpec);
                info.variant = 2;
            }
            beatPending[frameSlot] = info;      // 等这一槽下一回用时读：有第二遍时是它的像素
        }

        if (swapchain) {
            if (!swapchain->present(*device.getQueue(), imageIndex, renderFinished[imageIndex])) {
                rebuildRequested = true;
            }
        } else {
            nextPacedTickNs = std::max(nextPacedTickNs + kTickNs, nowNs());
            std::this_thread::sleep_until(std::chrono::steady_clock::time_point(
                std::chrono::nanoseconds(nextPacedTickNs)));
        }
        ++presented;
    }

    // 节拍和会话的时长算到主循环结束：离屏截图那一帧多一个读回通道，不计进来
    const int64_t loopEndNs = nowNs();

    // 4b. 逐拍留图收尾：最后几拍里留的图还没读回来（它们的 fence 还没等过）。等了、读走，再等后台线程把
    // PNG 和 beats.csv 写完。这几下在节拍的统计以后，不计进 client_session.csv 的时长
    if (beatDump) {
        for (size_t slot = 0; slot < kFramesInFlight; ++slot) {
            if (beatPending[slot].has_value()) {
                if (device.getDevice().waitForFences(*frames[slot].fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
                    throw std::runtime_error("留图收尾等 fence 失败");
                }
                beatDump->push(*beatPending[slot], offscreen->readBeatPixels(slot));
                beatPending[slot].reset();
            }
        }
        beatDump->finish();
    }

    // 5. 离屏截图：带读回通道再画一帧当前画面（含 HUD），等它完成再存 PNG。
    if (!args.screenshotPath.empty() && offscreen) {
        const size_t frameSlot = presented % kFramesInFlight;
        FrameSync& frame = frames[frameSlot];
        if (device.getDevice().waitForFences(*frame.fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("截图前等 fence 失败");
        }
        bool upload = false;
        if (pendingFrame.has_value()) {
            activeSlot = ring.stage(*pendingFrame);
            upload = true;
            pushLight(*pendingFrame, nowNs());
            // 画面换成了这一帧，它的位姿也要跟着换：重投影按“上屏的是哪一帧”来算
            activeFrameMeta = std::move(*pendingFrame);
            activeFrameMeta->rgba.clear();
            activeFrameMeta->rgba.shrink_to_fit();
            pendingFrame.reset();
        }
        // 和主循环里一样：上屏的这一帧的相机到玩家此刻的相机，差多少度就转多少度
        const cam::PoseView pose = cam::poseView(
            camera, track, activeFrameMeta ? activeFrameMeta->chunk : 0, activeFrameMeta ? activeFrameMeta->idx : 0);
        const std::optional<cam::Warp> warp = (pose.frameC2w.has_value() && !args.noWarp)
            ? cam::reproject(*pose.frameC2w, *pose.cameraInBase, reprojectConfig)
            : std::nullopt;
        Composer::Overlay overlay;
        if (hudVisible) {
            const Bridge::Snapshot snap = bridge.snapshot();
            const size_t depth = frameBuffer->look(FrameBuffer::kNoFrame).count;
            HudData hudData = telemetry.buildHudData(
                args, hello, deviceName, streamFps, paused, pacer, depth, snap,
                lastHeldKeys, overlayMouseDx, overlayMouseDy, pose, warp, gpuSupport.supported,
                reprojectConfig.maxDeg);
            hud.build(offscreen->extent(), queryContentScale(nullptr, offscreen->extent()),
                      1.0f / 60.0f, hudData, debugVisible, debugVisible);
            overlay = [&hud](vk::raii::CommandBuffer& cmd) { hud.record(cmd); };
        }
        device.getDevice().resetFences(*frame.fence);
        frame.command.reset();
        const Composer::Readback readback = offscreen->readback();
        const Composer::Scene* shotScene = composerSceneOf(pose, warp, frameSlot, offscreen->extent());
        const Composer::Motion* shotMotion = composerMotionOf(activeFrameMeta ? activeFrameMeta->chunk : 0, frameSlot, offscreen->extent(),
                                                             static_cast<uint32_t>(presented));
        composer.draw(ring, activeSlot, upload, offscreen->target(frameSlot), overlay,
                      frame.command, &frame.fence, nullptr, nullptr, &readback, nullptr,
                      composerWarpOf(warp, frameSlot), shotScene, composerPostOf(frameSlot), shotMotion);
        if (device.getDevice().waitForFences(*frame.fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("等截图读回 fence 失败");
        }
        offscreen->savePng(args.screenshotPath);
        // 画面上是哪一帧：拿截图和录制的原始帧比时要用
        const uint32_t shotChunk = activeFrameMeta ? activeFrameMeta->chunk : 0;
        const uint16_t shotIdx = activeFrameMeta ? activeFrameMeta->idx : 0;
        printf("截图已保存：%s（%u x %u，神经帧 %s，c%u f%u，重投影 %s）\n",
               args.screenshotPath.c_str(), offscreen->extent().width, offscreen->extent().height,
               pacer.shown() == Pacer::kNoFrame ? "无" : std::to_string(pacer.shown()).c_str(),
               activeFrameMeta ? shotChunk : 0, activeFrameMeta ? shotIdx : 0,
               warp.has_value() ? (std::to_string(warp->appliedDeg) + " 度").c_str() : "没有");
    }

    // 6. 礼貌地告诉桥接要退出了，停网络线程。
    const int64_t endNs = nowNs();
    if (client->connected()) {
        wire::Control bye;
        bye.seq = ++controlSeq;
        bye.tClient = endNs;
        bye.flags = wire::ctrl::kQuit;
        client->sendControl(bye);
    }
    client->stop();
    device.getDevice().waitIdle();
    // 最后两拍的 GPU 结果还没取
    for (size_t slot = 0; slot < kFramesInFlight; ++slot) {
        collectGpu(slot);
    }

    for (const wire::Stats& s : bridge.takePendingStats()) {
        metrics.recordStats(s);
    }
    for (int64_t rtt : bridge.takePendingRttNs()) {
        metrics.recordRttNs(rtt);
    }
    const Bridge::Snapshot snap = bridge.snapshot();
    const std::optional<uint32_t> finalServerDropped = snap.latestStats.has_value()
        ? std::optional<uint32_t>(snap.latestStats->droppedChunks)
        : std::nullopt;
    const std::string writtenDir = metrics.finish(
        loopEndNs, pacer.stats(), frameBuffer->overflowed(),
        snap.bestRttNs.has_value(), snap.offsetNs, finalServerDropped,
        decodeLoop->staleDropped(),
        drone != nullptr && imageLight != nullptr && !args.noSpecularEnv);
    if (!writtenDir.empty()) {
        printf("指标已写入：%s\n", writtenDir.c_str());
    }

    std::sort(frameMs.begin(), frameMs.end());
    const double seconds = static_cast<double>(loopEndNs - startNs) / kNsPerSecond;
    const Pacer::Stats& ps = pacer.stats();
    printf("渲染：%llu 拍，%.1f 秒，平均 %.1f 帧/秒；间隔 p50 %.2f 毫秒，p95 %.2f，p99 %.2f；挡住 %llu 拍\n",
           static_cast<unsigned long long>(presented), seconds,
           seconds > 0 ? static_cast<double>(presented) / seconds : 0.0,
           percentile(frameMs, 50), percentile(frameMs, 95), percentile(frameMs, 99),
           static_cast<unsigned long long>(hiddenTicks));
    printf("播放：上屏 %llu 神经帧（%.1f fps），收到 %llu，解出 %llu，失败 %llu；"
           "欠载 %llu，欠载重复 %llu，跳过 %llu，缓冲溢出 %zu，重开 %llu，剩帧 %llu\n",
           static_cast<unsigned long long>(neuralShown),
           seconds > 0 ? static_cast<double>(neuralShown) / seconds : 0.0,
           static_cast<unsigned long long>(snap.framesReceived),
           static_cast<unsigned long long>(decodeLoop->decoded()),
           static_cast<unsigned long long>(decodeLoop->failed()),
           static_cast<unsigned long long>(ps.underruns),
           static_cast<unsigned long long>(ps.repeats),
           static_cast<unsigned long long>(ps.dropped),
           frameBuffer->overflowed(),
           static_cast<unsigned long long>(decodeLoop->restarts()),
           static_cast<unsigned long long>(decodeLoop->staleDropped()));
    std::sort(poseDeltas.begin(), poseDeltas.end());
    if (poseDeltas.empty()) {
        printf("相机：上屏的帧没有位姿（云端没有回显，渲染器要开 --poses）\n");
    } else {
        printf("相机：上屏的帧到玩家相机的转角 p50 %.2f 度，p95 %.2f，最大 %.2f（%zu 个神经帧）\n",
               percentile(poseDeltas, 50), percentile(poseDeltas, 95), poseDeltas.back(), poseDeltas.size());
    }
    if (args.fly) {
        const Metrics::FlightSummary fs = metrics.flightSummary();
        if (!fs.has) {
            printf("飞行：没有上屏过画面，没有读数\n");
        } else {
            printf("飞行：%s，尺度 %.2f 米每 u，极速 %.2f 米每秒；机体最快 %.2f 米每秒，走了 %.1f 米，离地 %.2f 到 %.2f 米，"
                   "电量最低 %.1f%%\n",
                   args.manualMode ? "手动模式" : "角度模式", args.metersPerU,
                   flightSim ? flightSim->config().topSpeedMps() : 0.0, fs.maxSpeedMps, fs.pathM,
                   fs.altitudeMinM, fs.altitudeMaxM, 100.0 * fs.minBattery);
            printf("追尾相机：最快 %.3f u/s，落后目标点最多 %.2f 米，钳住 速度 %llu 步、转向 %llu 步（最后一次起飞以来）\n",
                   fs.maxCamSpeedU, fs.maxCamLagM, static_cast<unsigned long long>(fs.camSpeedClamps),
                   static_cast<unsigned long long>(fs.camTurnClamps));
        }
    }
    if (imageLight) {
        imageLight->drain();
        printf("光照：从画面解算，工作线程解算 %llu 张，排队里顶掉 %llu 张\n",
               static_cast<unsigned long long>(imageLight->solved()), static_cast<unsigned long long>(imageLight->dropped()));
    }
    const Metrics::GpuSummary gs = metrics.gpuSummary();
    if (!gpuSupport.supported) {
        printf("GPU：这个运行时不支持时间戳查询，没有量\n");
    } else if (gs.frames == 0) {
        printf("GPU：没有取到时间戳\n");
    } else {
        printf("GPU：每拍 p50 %.3f 毫秒，p95 %.3f，p99 %.3f，最大 %.3f；上传 p50 %.3f（换了神经帧的拍），"
               "合成 p50 %.3f（预热之后 %zu 拍）\n",
               gs.frameMsP50, gs.frameMsP95, gs.frameMsP99, gs.frameMsMax, gs.uploadMsP50, gs.compositeMsP50,
               gs.frames);
    }
    if (!args.poses) {
        printf("重投影：没开 --poses，帧的位姿未知，没有做\n");
    } else if (args.noWarp) {
        printf("重投影：--no-warp，没有做\n");
    } else if (warpApplied.empty()) {
        printf("重投影：0 拍（上屏的帧和玩家相机没有差角，或者帧的位姿未知）\n");
    } else {
        std::sort(warpApplied.begin(), warpApplied.end());
        printf("钳制：一拍最多转 %.1f 度%s\n", reprojectConfig.maxDeg,
               reprojectConfig.maxDeg == args.warpMaxDeg ? "" : "（起步 %.1f 度，中途按 [ ] 调过）");
        printf("重投影：%zu 拍，钳到上限 %llu 拍；转过的角度 p50 %.2f 度，最大 %.2f 度",
               warpApplied.size(), static_cast<unsigned long long>(clampedTicks),
               percentile(warpApplied, 50), warpApplied.back());
        if (!gpuSupport.supported) {
            printf("；GPU 重投影的时间这个运行时量不了\n");
        } else if (gs.warpMsP50 > 0.0) {
            printf("；GPU 重投影 p50 %.3f 毫秒\n", gs.warpMsP50);
        } else {
            printf("；GPU 重投影没有取到时间戳\n");
        }
    }
    {
        // B5：按键到神经帧上屏、按键到重投影帧上屏（client_session.csv 的四列，按序号从两份 CSV 回推）
        const Metrics::KeyLatency keys = metrics.keyLatency();
        std::vector<double> neural = keys.neuralMs, warp = keys.warpMs;
        std::sort(neural.begin(), neural.end());
        std::sort(warp.begin(), warp.end());
        printf("按键到像素：%zu 个事件（输入从无到有的那一拍，预热以后）", keys.events);
        if (neural.empty() && warp.empty()) {
            printf("，没有量到延迟\n");
        } else {
            if (!neural.empty()) {
                printf("；到神经帧上屏 p50 %.1f 毫秒、p95 %.1f 毫秒、最大 %.1f 毫秒（%zu 个）",
                       percentile(neural, 50), percentile(neural, 95), neural.back(), neural.size());
            }
            if (!warp.empty()) {
                printf("；到重投影的拍 p50 %.2f 毫秒、p95 %.2f 毫秒、最大 %.2f 毫秒（%zu 个转向的事件）",
                       percentile(warp, 50), percentile(warp, 95), warp.back(), warp.size());
            }
            printf("\n");
        }
    }
    if (snap.bestRttNs.has_value()) {
        printf("时钟：RTT 最小 %.2f 毫秒（%u 次），偏移 %.2f 毫秒\n",
               static_cast<double>(*snap.bestRttNs) / kNsPerMs, snap.offsetSamples,
               static_cast<double>(snap.offsetNs) / kNsPerMs);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parseArgs(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    try {
        return run(args);
    } catch (const std::exception& e) {
        fprintf(stderr, "penelopeia_renderer：%s\n", e.what());
        return 1;
    }
}
