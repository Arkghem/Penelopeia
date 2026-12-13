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
#include <fstream>
#include <memory>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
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
#include "Events/O5MMouseEvent.h"
#include "Platform/O5MWindow.h"
#include "game/Game.h"
#include "RHI/O5MInstance.h"
#include "RHI/O5MSwapchain.h"
#include "hud/Hud.h"
#include "metrics/Metrics.h"
#include "net/Bridge.h"
#include "net/NetClient.h"
#include "platform/WindowVisibility.h"
#include "render/BeatDump.h"
#include "render/Composer.h"
#include "render/DepthTarget.h"
#include "render/Foreground.h"
#include "render/GpuTimer.h"
#include "render/PostProcess.h"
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
// 游戏（--game）的记录隔多久记一行（换局、定位、结束的那一拍另有）。
constexpr int64_t kGameRowNs = 100 * kNsPerMs;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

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

// 折到 [−180, 180)：两个朝向差多少度，正号是要向右转
double bearing180(double deg) {
    double d = std::fmod(deg + 180.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

uint64_t randomSeed() {
    return std::mt19937_64{ std::random_device{}() }();
}

// 游戏（--game）的逐拍记录，退出时写 game_session.csv（data/metrics/SCHEMA.md）。和 Metrics 一样只在
// 内存里攒，退出时一次写出，不让写盘进 60 Hz 的循环。没开 --game 时是空的，不写文件。
struct GameLog {
    struct Row {
        int64_t tNs = 0;
        uint32_t rollout = 0;
        uint64_t seed = 0;
        game::Phase phase = game::Phase::Armed;
        game::Observation observation;
        bool fixHeld = false;
        double x = 0.0;         // 这一轮的基准里相机的位置和视线的水平方向，就是交给游戏状态的那一份
        double z = 0.0;
        double forwardX = 0.0;
        double forwardZ = 0.0;
    };
    std::vector<Row> rows;
    size_t beaconCount = 0;     // 每个信标四列；各局的信标数相同
    int64_t rowNs = 0;          // 上一行的时刻
    int rowFixed = 0;           // 上一行时定位了几个
    game::Phase rowPhase = game::Phase::Armed;
};

void writeGameLog(const GameLog& log, const std::string& outputDir) {
    if (log.rows.empty() || outputDir.empty()) {
        return;
    }
    const std::filesystem::path dir(outputDir);
    std::filesystem::create_directories(dir);
    const std::filesystem::path path = dir / "game_session.csv";
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("写不出 " + path.string());
    }
    char line[512];
    out << "t_client_ns,rollout,seed,phase,elapsed_s,remaining_s,x,z,heading_deg,map_x,map_z,signal,signal_bars,"
           "fixed,fix_prompt,fix_held,distance_walked,home_distance";
    for (size_t i = 0; i < log.beaconCount; ++i) {
        std::snprintf(line, sizeof(line), ",b%zu_distance,b%zu_bearing_deg,b%zu_alpha,b%zu_fixed", i, i, i, i);
        out << line;
    }
    out << "\n";
    for (const GameLog::Row& r : log.rows) {
        const game::Observation& o = r.observation;
        int fixed = 0;
        for (const game::BeaconView& b : o.beacons) {
            fixed += b.fixed ? 1 : 0;
        }
        std::snprintf(line, sizeof(line),
                      "%lld,%u,%llu,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d,%d,%.2f,%.3f",
                      static_cast<long long>(r.tNs), r.rollout, static_cast<unsigned long long>(r.seed),
                      static_cast<int>(r.phase), o.elapsed, o.remaining, r.x, r.z, o.headingDeg, o.mapX, o.mapZ,
                      o.signal, o.signalBars, fixed, o.fixPrompt ? 1 : 0, r.fixHeld ? 1 : 0, o.distanceWalked,
                      o.homeDistance);
        out << line;
        for (size_t i = 0; i < log.beaconCount && i < o.beacons.size(); ++i) {
            const game::BeaconView& b = o.beacons[i];
            std::snprintf(line, sizeof(line), ",%.3f,%.2f,%.3f,%d", b.distance, b.bearingDeg, b.alpha,
                          b.fixed ? 1 : 0);
            out << line;
        }
        out << "\n";
    }
    if (!out) {
        throw std::runtime_error("写 " + path.string() + " 没写完");
    }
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
    std::deque<double> recentGpuCompositeMs;
    int64_t nextDepthSampleNs = 0;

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
        return d;
    }
};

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

    // 重投影（B4）和前景（C1）的内参。--intrinsics 给的优先；不给就用 HELLO 带来的，那是桥接按引擎的规则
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
    // 前景的信标（C1，render/Foreground.h）：--beacon 给了才有，开着 --game 时不理。给了，合成通道就带一张
    // 深度附件，信标对着它画在背景上面；没给，合成和加前景以前是同一条路（不多深度附件，也不多清一次深度）
    std::vector<fg::Beacon> beacons;
    if (!args.game) {
        for (const std::array<double, 3>& xyz : args.beacons) {
            beacons.push_back(fg::Beacon{ .position = glm::dvec3(xyz[0], xyz[1], xyz[2]) });
        }
    }
    // 游戏状态（C3，game/Game.h）：梦里的测绘，一局盖在一轮生成里。信标的位置由种子定，是客户端的几何，
    // 画成前景的柱子；位置、朝向和时间每拍由主循环交给它，它给回仪器要的读数和信标的显形。
    game::Rules gameRules;
    gameRules.groundHeight = args.groundHeight;
    if (args.timeLimitSeconds > 0.0) {
        gameRules.timeLimit = args.timeLimitSeconds;
    }
    // 种子：--seed 给了每一局都用它（按 R 是同一个布局），不给每一局随机
    const auto nextSeed = [&]() { return args.seed.value_or(randomSeed()); };
    std::optional<game::Game> gameState;
    if (args.game) {
        gameState.emplace(nextSeed(), gameRules);
        printf("游戏：%zu 个信标，离落点 %.0f 到 %.0f u、彼此至少 %.0f u，信号半径 %.0f u，%.0f u 以内显形，"
               "%.0f u 以内、在视野里时按 F 定位，全部定位以后回到落点 %.0f u 以内提交；限时 %.0f 秒；"
               "信标的底面在相机下方 %.1f u\n",
               gameRules.beaconCount, gameRules.beaconMinDistance, gameRules.beaconMaxDistance,
               gameRules.beaconMinSeparation, gameRules.signalRadius, gameRules.revealDistance,
               gameRules.fixDistance, gameRules.homeRadius, gameRules.timeLimit, gameRules.groundHeight);
    }
    uint32_t gameRounds = 0;         // 开了几局（真正开始过的）
    GameLog gameLog;
    // 新的一局：按了 R，或者引擎自己重开了一轮（世界重新梦了一遍，回不去了）。换布局，回到没开始
    const auto newGame = [&]() {
        if (gameState) {
            gameState->restart(nextSeed());
        }
    };
    // 游戏的信标跟着状态走：位置（这一轮的基准里）、显形的不透明度、颜色、亮带。没显形的 alpha 是 0，前景不画。
    // 全部信标定位完后，额外在落点竖起一根高挑的青白色归航光柱，给回落点交图一个明确的 3D 空间锚点。
    const auto syncBeacons = [&]() {
        if (!gameState) {
            return;
        }
        const game::Observation& o = gameState->observation();
        const bool showHomeSpire = o.allFixed && (o.phase == game::Phase::Playing || o.phase == game::Phase::Won);
        beacons.resize(o.beacons.size() + (showHomeSpire ? 1 : 0));
        for (size_t i = 0; i < o.beacons.size(); ++i) {
            const game::BeaconView& v = o.beacons[i];
            fg::Beacon& b = beacons[i];
            b = fg::Beacon{};
            b.position = gameState->beaconWorld(i);
            b.alpha = static_cast<float>(v.alpha);
            b.color = v.color;
            b.glow = v.glow;
        }
        if (showHomeSpire) {
            fg::Beacon& home = beacons.back();
            home = fg::Beacon{};
            home.position = gameState->homeWorld() + glm::dvec3(0.0, gameRules.groundHeight, 0.0);
            home.height = 11.0;
            home.halfWidth = 0.28;
            home.color = game::kHomeColor;
            home.alpha = o.phase == game::Phase::Won ? 0.95f : 0.85f;
            home.glow = static_cast<float>(0.6 + 0.4 * std::sin(o.elapsed * 3.5));
        }
    };
    syncBeacons();
    const auto attachGame = [&](HudData& d, double zoom) {
        d.telescopeZoom = zoom;
        d.groundWalk = args.groundWalk;
        if (gameState) {
            d.game = &gameState->observation();
            d.gameTrail = &gameState->trail();
            d.gameSeed = gameState->seed();
        }
    };
    const bool withForeground = !beacons.empty();
    Composer composer(device, targetFormat, ring.setLayout(), withForeground);
    Foreground foreground(device, targetFormat);
    PostProcess postProcess(device, targetFormat, withForeground);
    Hud hud(Hud::Init{
        .instance = *instance.getInstance(),
        .physicalDevice = *device.getPhysicalDevice(),
        .device = *device.getDevice(),
        .queueFamily = device.getQueueFamilyIndex(),
        .queue = *device.getQueue(),
        .colorFormat = targetFormat,
        .depthFormat = withForeground ? fg::kDepthFormat : vk::Format::eUndefined,
        .minImageCount = std::max(2u, kFramesInFlight),
        .imageCount = std::max(2u, targetImageCount),
        .monoFontPath = args.fontMonoPath,
        .cjkFontPath = args.fontCjkPath,
    });
    DeviceIdleGuard idleGuard{ device };

    // 重投影的中间图（B4）：每个帧槽一张，大小和目标图一样。有窗口时交换链重建要跟着重建。
    std::unique_ptr<WarpTarget> warpTargets = std::make_unique<WarpTarget>(
        device, swapchain ? swapchain->getExtent() : offscreen->extent(), ring.sampler(), kFramesInFlight);
    // 前景的深度图（C1）：也是每个帧槽一张，大小和目标图一样，跟着中间图一起重建。没有信标时不建。
    const auto makeDepthTargets = [&]() -> std::unique_ptr<DepthTarget> {
        if (!withForeground) {
            return nullptr;
        }
        return std::make_unique<DepthTarget>(
            device, swapchain ? swapchain->getExtent() : offscreen->extent(), kFramesInFlight);
    };
    std::unique_ptr<DepthTarget> depthTargets = makeDepthTargets();
    // 交换链按窗口现在的尺寸重建。窗口最小化时尺寸是 0，这时不重建，返回假。
    const auto rebuildSwapchain = [&]() {
        const auto [width, height] = window->getFramebufferSize();
        if (width <= 0 || height <= 0) {
            return false;
        }
        swapchain->rebuild(vk::Extent2D{ width, height });
        ensureRenderFinished();
        hud.setMinImageCount(swapchain->getImageCount());
        // 中间图和深度图要和目标图一样大。rebuild 里面等过队列空闲，在飞的帧已经画完，旧的可以放掉
        warpTargets = std::make_unique<WarpTarget>(
            device, swapchain->getExtent(), ring.sampler(), kFramesInFlight);
        depthTargets = makeDepthTargets();
        return true;
    };

    // 3. 本地按键和鼠标位移。
    bool hudVisible = !args.noHud;      // --no-hud：什么都不画
    bool debugVisible = !args.instrumentsOnly;   // 调试面板和输入叠层；H 开关它。仪器面板（--game）不受影响
    bool paused = false;
    bool resetRequested = false;
    bool quitRequested = false;
    bool rightMouseHeld = false;
    float mouseDx = 0.0f;
    float mouseDy = 0.0f;
    float overlayMouseDx = 0.0f;
    float overlayMouseDy = 0.0f;
    if (window) {
        window->getEventBus().addEvent<O5MMouseMovedEvent>([&](const O5MEvent& base) {
            const auto& e = static_cast<const O5MMouseMovedEvent&>(base);
            mouseDx += e.getX();
            mouseDy += e.getY();
        });
        window->getEventBus().addEvent<O5MMouseButtonEvent>([&](const O5MEvent& base) {
            const auto& e = static_cast<const O5MMouseButtonEvent&>(base);
            if (e.getButton() == O5MMouseButtonEvent::Button_Right) {
                rightMouseHeld = (e.getAction() == O5MMouseButtonEvent::Pressed);
            }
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
                case O5MKeyboardEvent::Key_LeftBracket:      // 重投影的钳制：现场减、加 1 度，比较条纹和欠转
                case O5MKeyboardEvent::Key_RightBracket: {
                    const double step = e.getKey() == O5MKeyboardEvent::Key_RightBracket ? 1.0 : -1.0;
                    reprojectConfig.maxDeg = std::clamp(reprojectConfig.maxDeg + step, 1.0, 90.0);
                    break;
                }
                default:
                    break;
            }
        });
    }

    // 客户端相机和引擎相机的记录（B2）。--poses 时每条 CONTROL 带相机轨迹在一段窗口上的四等分；
    // --game 下默认启用 C13 贴地走（groundLock），禁止飞天钻地。
    cam::Config camConfig;
    camConfig.groundLock = args.groundWalk;
    cam::ClientCamera camera(camConfig);
    cam::EngineTrack track;
    track.setFrameLerp(!args.noPoseLerp);     // C15：按视频帧插值位姿，--no-pose-lerp 关掉
    int64_t appliedStartNs = 0;      // 0：还没有窗口被消费过，从相机历史的最开头算
    bool sendReset = args.poses;     // --poses：连上后先发一次重开，让引擎相机回到起点
    bool scriptStarted = false;
    int64_t scriptStartNs = 0;
    // --script-look：转过一次（到了给定的朝向）以后就不再动。
    bool lookStarted = false;
    int64_t lookStartNs = 0;
    bool lookDone = false;
    // --autoplay：F 一拍按一拍松（游戏状态按上升沿算，按住不放只定位一个）；输赢定了 2 秒以后退出
    bool autoplayFix = false;
    int64_t gameEndNs = 0;
    int64_t previousTickNs = 0;
    int64_t firstFrameNs = 0;        // 第一个神经帧上屏以后的第一拍
    bool scriptResetDone = false;    // --script-reset 只重开一次

    // 4. 主循环。
    // --screenshot 不带 --duration-s 时默认跑 2 秒；--autoplay 例外，等输赢定了它自己退；--dump-beats 例外，
    // 留到第“止”拍就退（主循环开头查）。两个都不给就一直跑到 Esc，离屏时没有 Esc，所以要给一个
    const double durationSeconds = (args.durationSeconds == 0.0 && !args.screenshotPath.empty() && !args.autoplay &&
                                    !args.dumpBeats)
                                       ? 2.0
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
    // 望远镜（C14）当前缩放倍率：有窗口时按住右键平滑升到 2×；离屏由 --script-zoom 给
    double currentZoom = (!window && !args.noTelescope) ? args.scriptZoom : 1.0;
    // 重投影（B4）与望远镜（C14）交给合成器的样子。两者都不起作用时返回空指针。
    Composer::Warp composerWarp;
    const auto composerWarpOf = [&](const std::optional<cam::Warp>& warp, size_t frameSlot)
        -> const Composer::Warp* {
        const bool zooming = !args.noWarp && currentZoom > 1.001;
        if (!warp.has_value() && !zooming) {
            return nullptr;
        }
        const WarpTarget::Slot slot = warpTargets->slot(frameSlot);
        composerWarp.image = slot.image;
        composerWarp.view = slot.view;
        composerWarp.set = slot.set;
        composerWarp.extent = warpTargets->extent();
        composerWarp.rotation = warp.has_value() ? glm::mat3(warp->rotation) : glm::mat3(1.0f);
        composerWarp.fx = static_cast<float>(intrinsics.fx);
        composerWarp.fy = static_cast<float>(intrinsics.fy);
        composerWarp.cx = static_cast<float>(intrinsics.cx);
        composerWarp.cy = static_cast<float>(intrinsics.cy);
        composerWarp.zoom = static_cast<float>(currentZoom);
        composerWarp.edgeFadePx = args.warpEdgeFade ? 28.0f : 0.0f;
        return &composerWarp;
    };
    // 前景的深度附件：这一拍的帧槽那一张。没有信标时合成通道不带深度附件，给空
    Composer::Depth composerDepth;
    const auto composerDepthOf = [&](size_t frameSlot) -> const Composer::Depth* {
        if (!withForeground) {
            return nullptr;
        }
        const DepthTarget::Slot slot = depthTargets->slot(frameSlot);
        composerDepth.image = slot.image;
        composerDepth.view = slot.view;
        composerDepth.extent = slot.extent;
        return &composerDepth;
    };
    // 前景按“背景此刻对应的相机”投影（render/Foreground.h）。望远镜开镜时焦距同倍放大，
    // 保证信标与缩放后的背景严丝合缝对齐。
    const auto composerForegroundOf = [&](const cam::PoseView& pose, const std::optional<cam::Warp>& warp,
                                          const std::optional<uint32_t>& frameRollout,
                                          const vk::Extent2D& targetExtent) -> Composer::ForegroundLayer {
        if (beacons.empty() || !pose.frameC2w.has_value() || !pose.cameraInBase.has_value() ||
            !frameRollout.has_value() || *frameRollout != camera.rollout()) {
            return Composer::ForegroundLayer{};
        }
        const cam::Intrinsics zoomedIntrinsics{
            intrinsics.fx * currentZoom,
            intrinsics.fy * currentZoom,
            intrinsics.cx,
            intrinsics.cy,
        };
        const fg::Camera fgCamera{
            cam::foregroundCamera(*pose.frameC2w, warp, glm::dvec3((*pose.cameraInBase)[3])),
            zoomedIntrinsics,
        };
        const vk::Rect2D rect = Composer::fitRect(ring.extent(), targetExtent);
        return [&foreground, fgCamera, rect, &beacons](vk::raii::CommandBuffer& cmd) {
            foreground.record(cmd, fgCamera, rect, beacons);
        };
    };
    // C2 自定义 GLSL 后处理：定位扫描波、交图辉光、低时间呼吸暗角、望远镜目镜与入梦过渡。--no-post 关掉。
    const auto composerPostOf = [&](int64_t atNs, const vk::Extent2D& targetExtent) -> Composer::PostLayer {
        if (args.noPost) {
            return Composer::PostLayer{};
        }
        const vk::Rect2D rect = Composer::fitRect(ring.extent(), targetExtent);
        post::Params p;
        p.aspect = rect.extent.height > 0
            ? static_cast<float>(rect.extent.width) / static_cast<float>(rect.extent.height)
            : 16.0f / 9.0f;
        p.clockSeconds = static_cast<float>(static_cast<double>(atNs - startNs) / static_cast<double>(kNsPerSecond));
        p.telescopeBlend = std::clamp(static_cast<float>(currentZoom - 1.0), 0.0f, 1.0f);
        if (gameState) {
            const game::Observation& o = gameState->observation();
            p.fixPulseAge = static_cast<float>(o.fixPulseAge);
            p.winPulseAge = static_cast<float>(o.winPulseAge);
            if (o.phase == game::Phase::Playing && o.remaining < 25.0) {
                p.lowTimeUrgency = std::clamp(static_cast<float>((25.0 - o.remaining) / 25.0), 0.0f, 1.0f);
            }
            if (o.phase == game::Phase::Armed) {
                p.dreamDim = 0.62f;
            } else if (o.phase == game::Phase::Playing && o.elapsed < 0.6) {
                p.dreamDim = 0.62f * static_cast<float>(1.0 - o.elapsed / 0.6);
            }
        }
        if (!p.active()) {
            return Composer::PostLayer{};
        }
        return [&postProcess, p](vk::raii::CommandBuffer& cmd) {
            postProcess.record(cmd, p);
        };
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
        // 上一拍有多长（封顶 0.25 秒）：--autoplay 的转向按它给，机器被拖慢时转速不变
        const double tickSeconds = previousTickNs > 0
            ? std::clamp(static_cast<double>(now - previousTickNs) / static_cast<double>(kNsPerSecond), 0.0, 0.25)
            : 1.0 / 60.0;
        previousTickNs = now;
        if (neuralShown > 0 && firstFrameNs == 0) {
            firstFrameNs = now;
        }
        if (durationSeconds > 0.0 &&
            now - startNs >= static_cast<int64_t>(durationSeconds * static_cast<double>(kNsPerSecond))) {
            break;
        }
        if (args.untilFrame > 0 && pacer.shown() != Pacer::kNoFrame && pacer.shown() >= args.untilFrame) {
            break;      // --until-frame：这一帧已经上屏了（上一拍），截图取的就是它
        }
        if (args.dumpBeats && args.durationSeconds == 0.0 && !args.autoplay && firstFrameTick >= 0 &&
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
            newGame();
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
            if (ack.appliedTClient.has_value()) {
                appliedStartNs = *ack.appliedTClient;
            }
            const bool first = (ack.flags & wire::ack::kFirst) != 0;
            if (first && track.rollouts() - 1 != camera.rollout()) {
                // 引擎自己重开了一轮（一轮 361 帧到头），相机还在上一轮的基准里：跟着归零。画面要一秒多
                // 以后才回到首帧，这期间上屏的帧属于上一轮，poseView 比的时候会把相机换回那一轮的基准。
                camera.reset(now, track.rollouts() - 1);
                newGame();
            }
        }

        uint16_t heldKeys = window ? readControlKeys(*window) : 0;
        if (args.scriptKeys && !window) {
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
        if (args.scriptLook && !window && !lookDone) {
            // --script-look：第一个神经帧上屏 args.scriptLookDelaySeconds 秒以后（默认 0.1），把相机转到给定的
            // 朝向，到了就不再动。每拍最多转
            // 0.75 度，就是方向键（每秒 45 度）在 60 Hz 下一拍的量，所以看起来和按住方向键一样。给法用鼠标
            // 位移，不用方向键：位移不随这一拍的长短变，落点正好是要的朝向，按住方向键则一拍被拖长就过头。
            // 符号照引擎的映射：向右的鼠标让偏航增加（向右），向下的鼠标让俯仰减小（抬头）。
            if (neuralShown > 0 && !lookStarted) {
                lookStarted = true;
                lookStartNs = now;
            }
            if (lookStarted &&
                now - lookStartNs >= static_cast<int64_t>(args.scriptLookDelaySeconds * static_cast<double>(kNsPerSecond))) {
                const cam::Look look = camera.look();
                const double yawLeft = args.scriptYawDeg - look.yawDeg;           // 还差多少度
                const double pitchLeft = args.scriptPitchDeg - look.pitchDeg;
                lookDone = std::fabs(yawLeft) < 1e-6 && std::fabs(pitchLeft) < 1e-6;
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
        // F 只在客户端用（定位信标），不发给引擎：有窗口时读键盘，--autoplay 由脚本给
        bool fixHeld = autoplayFix;
        if (window) {
            fixHeld = fixHeld || window->isKeyDown(O5MKeyboardEvent::Key_F);
        }
        if (args.autoplay && gameState && gameState->observation().phase == game::Phase::Playing) {
            // --autoplay：脚本的玩家，只为把整局跑一遍（通关和超时两条路径），照着信标的真值走，不靠信号计。
            // 目标是第一个没定位的信标，都定位了就回落点。转向照 --script-look 的做法用鼠标位移给，差多少给
            // 多少、最多一拍能转的量（每秒 45 度乘这一拍的长短），所以落点准、机器被拖慢时转速也不变。
            // 离目标 2.5 u 以外、差角不到 25 度时按住 W 和 Shift；能定位的时候 F 一拍按一拍松
            const game::Observation& o = gameState->observation();
            size_t target = o.beacons.size();
            for (size_t i = 0; i < o.beacons.size(); ++i) {
                if (!o.beacons[i].fixed) {
                    target = i;
                    break;
                }
            }
            const glm::dvec3 to = target < o.beacons.size() ? gameState->beaconWorld(target) : gameState->homeWorld();
            const glm::dvec3 from = camera.position();
            const glm::dvec3 forward = glm::dvec3(camera.pose()[2]);
            const double dx = to.x - from.x;
            const double dz = to.z - from.z;
            const double err = bearing180((std::atan2(dx, dz) - std::atan2(forward.x, forward.z)) * kRadToDeg);
            const double stepDeg = std::clamp(cam::kDegPerSecond * tickSeconds, 0.0, cam::kSlotMaxDeg);
            mouseDx += static_cast<float>(std::clamp(err, -stepDeg, stepDeg) / camera.config().mouseDegPerPixel);
            if (std::sqrt(dx * dx + dz * dz) > 2.5 && std::fabs(err) < 25.0) {
                heldKeys |= wire::keys::kW | wire::keys::kShift;
            }
            if (o.fixPrompt) {
                autoplayFix = !autoplayFix;
            }
        }
        lastHeldKeys = heldKeys;

        // 望远镜（C14）：按住右键平滑切到 2×，同时按倍率压低鼠标灵敏度便于瞄准
        const double targetZoom = args.noTelescope
            ? 1.0
            : (window ? (rightMouseHeld ? 2.0 : 1.0) : args.scriptZoom);
        currentZoom += (targetZoom - currentZoom) * std::min(1.0, tickSeconds / 0.06);
        if (std::abs(currentZoom - targetZoom) < 1e-3) {
            currentZoom = targetZoom;
        }
        if (window && currentZoom > 1.001) {
            const float invZoom = 1.0f / static_cast<float>(currentZoom);
            mouseDx *= invZoom;
            mouseDy *= invZoom;
        }

        // 客户端相机走一拍：按键和这一拍攒下的鼠标位移。--poses 时把窗口里的 4 个相对位姿发出去
        camera.update(now, heldKeys, mouseDx, mouseDy);
        wire::Control control;
        control.seq = ++controlSeq;
        control.tClient = now;
        control.keys = heldKeys;
        control.bufferDepth = static_cast<uint16_t>(std::min<size_t>(view.count, 65535));
        control.dx = mouseDx;
        control.dy = mouseDy;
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
        // 输入叠层的鼠标小点带一点阻尼，不然单帧瞬移看不清
        overlayMouseDx = overlayMouseDx * 0.7f + mouseDx;
        overlayMouseDy = overlayMouseDy * 0.7f + mouseDy;
        mouseDx = 0.0f;
        mouseDy = 0.0f;
        resetRequested = false;
        sendReset = false;
        client->sendControl(control);
        // --script-reset：没有窗口时按不了 R，到点替玩家按。下一拍的开头处理，和真按 R 是同一条路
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
        // 游戏：这一轮生成的第一个神经帧上屏了（它的位姿已知）才开局，之前不计时。之后每拍把位置、视线、F
        // 和时刻交给游戏状态，仪器的读数和信标的显形从它回来。上屏的还是上一轮的帧时什么都不做
        if (gameState) {
            const std::optional<uint32_t> frameRollout =
                activeFrameMeta ? track.rolloutOf(activeFrameMeta->chunk) : std::nullopt;
            const glm::dvec3 forward = glm::dvec3(camera.pose()[2]);
            const glm::dvec3 position = camera.position();
            game::View gameView{ position.x, position.z, forward.x, forward.z };
            const bool inRollout = frameRollout.has_value() && *frameRollout == camera.rollout() &&
                                   pose.frameC2w.has_value();
            if (inRollout) {
                // 画面此刻的朝向（前景按它投影）：信标在不在画面里按它判。画面比视线慢，刚转过头时不算
                const glm::dvec3 shown = glm::dvec3(cam::foregroundCamera(*pose.frameC2w, warp, position)[2]);
                gameView.hasViewForward = true;
                gameView.viewForwardX = shown.x;
                gameView.viewForwardZ = shown.z;
            }
            const double nowSeconds = static_cast<double>(now) / static_cast<double>(kNsPerSecond);
            if (inRollout && gameState->observation().phase == game::Phase::Armed) {
                gameState->start(gameView, nowSeconds);
                ++gameRounds;
                gameLog.beaconCount = gameState->observation().beacons.size();
                printf("游戏：第 %u 局开始，种子 %llu，信标在地图上（东，北）", gameRounds,
                       static_cast<unsigned long long>(gameState->seed()));
                for (const glm::dvec3& p : gameState->layout().positions) {
                    printf(" (%.1f, %.1f)", p.x, p.z);
                }
                printf("%s\n", gameState->layout().fallback ? "；这是兜底的布局" : "");
            }
            const game::Observation& o = gameState->update(
                gameView, game::Input{ .fixHeld = fixHeld, .telescope = currentZoom > 1.5 }, nowSeconds);
            int fixed = 0;
            for (const game::BeaconView& b : o.beacons) {
                fixed += b.fixed ? 1 : 0;
            }
            // 开局、换局、定位、结束的那一拍一定有一行
            if (o.phase != game::Phase::Armed &&
                (o.elapsed == 0.0 || now - gameLog.rowNs >= kGameRowNs || fixed != gameLog.rowFixed ||
                 o.phase != gameLog.rowPhase)) {
                GameLog::Row& row = gameLog.rows.emplace_back();
                row.tNs = now;
                row.rollout = camera.rollout();
                row.seed = gameState->seed();
                row.phase = o.phase;
                row.observation = o;
                row.fixHeld = fixHeld;
                row.x = gameView.x;
                row.z = gameView.z;
                row.forwardX = gameView.forwardX;
                row.forwardZ = gameView.forwardZ;
                gameLog.rowNs = now;
                gameLog.rowFixed = fixed;
                gameLog.rowPhase = o.phase;
            }
            syncBeacons();
            // --autoplay：输赢定了以后让结局在画面上停 2 秒（截图取的是它），然后退出
            if (args.autoplay && (o.phase == game::Phase::Won || o.phase == game::Phase::Lost)) {
                if (gameEndNs == 0) {
                    gameEndNs = now;
                } else if (now - gameEndNs >= 2 * kNsPerSecond) {
                    quitRequested = true;
                }
            }
        }
        gpuRow[frameSlot] = metrics.recordRefresh(
            submitNs, activeFrameMeta ? &*activeFrameMeta : nullptr,
            activeDequeueNs, activeDepthDequeue, view.count,
            upload, isUnderrunRepeat, pacer.stats(), frameBuffer->overflowed(),
            snap.bestRttNs.has_value(), snap.offsetNs, serverDropped, metricsPose(pose, warp));

        Composer::Overlay overlay;
        if (hudVisible) {
            HudData hudData = telemetry.buildHudData(
                args, hello, deviceName, streamFps, paused, pacer, view.count, snap,
                heldKeys, overlayMouseDx, overlayMouseDy, pose, warp, gpuSupport.supported, reprojectConfig.maxDeg);
            attachGame(hudData, currentZoom);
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
        composer.draw(ring, activeSlot, upload, target, overlay,
                      frame.command, &frame.fence, waitSem, signalSem, dumpBeat ? &beatBuffer : nullptr,
                      gpuTimer && !dumpBeat ? &timing : nullptr, composerWarpOf(warp, frameSlot),
                      composerDepthOf(frameSlot),
                      composerForegroundOf(pose, warp,
                          activeFrameMeta ? track.rolloutOf(activeFrameMeta->chunk) : std::nullopt, target.extent),
                      composerPostOf(now, target.extent));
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
            beatPending[frameSlot] = info;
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
            attachGame(hudData, currentZoom);
            hud.build(offscreen->extent(), queryContentScale(nullptr, offscreen->extent()),
                      1.0f / 60.0f, hudData, debugVisible, debugVisible);
            overlay = [&hud](vk::raii::CommandBuffer& cmd) { hud.record(cmd); };
        }
        device.getDevice().resetFences(*frame.fence);
        frame.command.reset();
        const Composer::Readback readback = offscreen->readback();
        composer.draw(ring, activeSlot, upload, offscreen->target(frameSlot), overlay,
                      frame.command, &frame.fence, nullptr, nullptr, &readback, nullptr,
                      composerWarpOf(warp, frameSlot), composerDepthOf(frameSlot),
                      composerForegroundOf(pose, warp,
                          activeFrameMeta ? track.rolloutOf(activeFrameMeta->chunk) : std::nullopt, offscreen->extent()),
                      composerPostOf(nowNs(), offscreen->extent()));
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
        snap.bestRttNs.has_value(), snap.offsetNs, finalServerDropped);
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
           "欠载 %llu，欠载重复 %llu，跳过 %llu，缓冲溢出 %zu，重开 %llu\n",
           static_cast<unsigned long long>(neuralShown),
           seconds > 0 ? static_cast<double>(neuralShown) / seconds : 0.0,
           static_cast<unsigned long long>(snap.framesReceived),
           static_cast<unsigned long long>(decodeLoop->decoded()),
           static_cast<unsigned long long>(decodeLoop->failed()),
           static_cast<unsigned long long>(ps.underruns),
           static_cast<unsigned long long>(ps.repeats),
           static_cast<unsigned long long>(ps.dropped),
           frameBuffer->overflowed(),
           static_cast<unsigned long long>(decodeLoop->restarts()));
    std::sort(poseDeltas.begin(), poseDeltas.end());
    if (poseDeltas.empty()) {
        printf("相机：上屏的帧没有位姿（云端没有回显，渲染器要开 --poses）\n");
    } else {
        printf("相机：上屏的帧到玩家相机的转角 p50 %.2f 度，p95 %.2f，最大 %.2f（%zu 个神经帧）\n",
               percentile(poseDeltas, 50), percentile(poseDeltas, 95), poseDeltas.back(), poseDeltas.size());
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
    if (snap.bestRttNs.has_value()) {
        printf("时钟：RTT 最小 %.2f 毫秒（%u 次），偏移 %.2f 毫秒\n",
               static_cast<double>(*snap.bestRttNs) / kNsPerMs, snap.offsetSamples,
               static_cast<double>(snap.offsetNs) / kNsPerMs);
    }
    if (gameState) {
        // 游戏的汇总说的是最后的一局。开局的那一拍算起，到输赢定了的那一拍
        const game::Observation& o = gameState->observation();
        int fixed = 0;
        for (const game::BeaconView& b : o.beacons) {
            fixed += b.fixed ? 1 : 0;
        }
        const char* outcome = o.phase == game::Phase::Won ? "赢，提交成功"
            : o.phase == game::Phase::Lost ? "输，时间到了"
            : o.phase == game::Phase::Playing ? "没打完就退出了" : "没开始";
        printf("游戏：最后的一局%s（种子 %llu，%zu 个信标里定位了 %d 个），计时 %.1f 秒，走了 %.1f u，"
               "轨迹 %zu 个点；这次运行一共开了 %u 局\n",
               outcome, static_cast<unsigned long long>(gameState->seed()), o.beacons.size(), fixed, o.elapsed,
               o.distanceWalked, gameState->trail().size(), gameRounds);
        writeGameLog(gameLog, args.metricsDir);
        if (!gameLog.rows.empty() && !args.metricsDir.empty()) {
            printf("游戏的记录已写入：%s\n", (std::filesystem::path(args.metricsDir) / "game_session.csv").string().c_str());
        }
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
