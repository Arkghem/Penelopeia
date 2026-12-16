#pragma once

// 按 data/metrics/SCHEMA.md 采集并写出五份 CSV：
//   client_frames.csv    每个有画面的显示刷新一行
//   client_session.csv   预热 2 秒之后的会话总结，一行
//   engine_chunks.csv    每条 STATS 一行
//   client_controls.csv  发出去的每一条 CONTROL 一行（B5）
//   client_acks.csv      收到的每一条 ACK 一行（B5）
//
// 播放期间只在内存里攒结构化记录，退出时一次性落盘，不让磁盘 I/O 干扰 60 Hz 渲染循环。

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "Clock.h"
#include "net/Wire.h"
#include "video/FrameBuffer.h"
#include "video/Pacer.h"

class Metrics {
public:
    struct Config {
        std::string outputDir;             // 空：不写文件
        std::string session = "A4";
        std::string source = "mock";       // mock 或 engine
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t bufferDepthTarget = 8;
        int64_t warmupNs = 2 * kNsPerSecond;
        std::string clientBuild = "unknown";
        double warpMaxDeg = 0.0;         // 重投影一拍最多转的度数，起步时的值（窗口里按 [ ] 调的不记）
        std::string intrinsicsFrom;      // 内参从哪来：HELLO 带的、--intrinsics 给的、引擎 lake 场景的
        double fx = 0.0;                 // 内参，按流的像素（缩放以后的）
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        // 飞行（C17）：会话是不是在飞、模式、尺度和风，写进 client_session.csv
        bool fly = false;
        bool flightManual = false;
        double metersPerU = 0.0;
        bool windEnabled = false;
        bool post = false;              // 后处理（C20）开着：场景图上做泛光和色调映射
        bool motionBlur = false;        // 动态模糊（C20 的后半）开着
        double dissolve = 0.0;          // 溶解噪声（C21）的强度；0 是关
        double topSpeedMps = 0.0;         // 按包线定的极速（空速）
        std::string droneModel;           // 无人机的模型（C18），文件名；空：不画无人机
        std::string lightSource;          // 无人机的光照（C19）：image（从画面解算）、image+sun（解算加手动的太阳）、fixed（占位的固定光）；空：不画无人机
    };

    // 飞行的读数（--fly），每个有画面的拍记一份，见 SCHEMA.md 的 client_frames.csv。不开 --fly 时是空，那几列留空。
    // 机体的位置在飞行的世界系里（x 前、y 左、z 上，米，以起飞时的相机为原点）。
    struct Flight {
        double t = 0.0;                   // 从上一次起飞起的物理时间，秒；重新起飞时归零
        double droneX = 0.0;
        double droneY = 0.0;
        double droneZ = 0.0;
        double headingDeg = 0.0;
        double rollDeg = 0.0;
        double pitchDeg = 0.0;
        double tiltDeg = 0.0;
        double speedMps = 0.0;            // 水平的地速
        double verticalSpeedMps = 0.0;    // 向上为正
        double altitudeM = 0.0;           // 离地
        bool onGround = false;
        double throttle = 0.0;
        double hoverThrottle = 0.0;
        double volts = 0.0;
        double battery = 0.0;             // 剩下的电量，0 到 1
        double windX = 0.0;               // 世界系的风，米每秒
        double windY = 0.0;
        double camSpeedU = 0.0;           // 追尾相机的速度，u 每秒
        double camLagM = 0.0;             // 相机离它的目标点多远
        uint64_t camSpeedClamps = 0;      // 上一次起飞以来被钳住的物理步数（重新起飞时归零）
        uint64_t camTurnClamps = 0;
    };

    // 玩家此刻的相机，和记在上屏的这一帧上的相机（见 SCHEMA.md 的 client_frames.csv）。帧的那一组是按视频帧
    // 插值以后的（camera/EngineTrack.h 的 poseOfFrame），latent 是它所属隐帧自己的位姿，frameProgress 是
    // 这一组里的第几张（kFrameProgress 的一格；关着插值时是 1）。
    // 帧的位姿来自 ACK 的回显：渲染器不开 --poses 时 hasFrame 为 false，那几列留空。
    struct Pose {
        double camYawDeg = 0.0;
        double camPitchDeg = 0.0;
        double camX = 0.0;
        double camY = 0.0;
        double camZ = 0.0;
        bool hasFrame = false;
        double frameYawDeg = 0.0;
        double framePitchDeg = 0.0;
        double frameX = 0.0;
        double frameY = 0.0;
        double frameZ = 0.0;
        double deltaDeg = 0.0;
        double latentYawDeg = 0.0;
        double latentPitchDeg = 0.0;
        double frameProgress = 1.0;
        // 重投影（B4）：这一拍有没有按玩家相机把画面转过去。没转的拍上后两项是 0（没转、没钳）。
        bool warped = false;
        double warpAppliedDeg = 0.0;    // 实际转了多少度
        bool warpClamped = false;       // 要转的比上限多，只转了上限
    };

    // 这一拍 GPU 的时间，来自命令缓冲里的时间戳（render/GpuTimer.h），单位毫秒。
    // 上传只在这一拍了换神经帧时有；重投影只在转了的拍上有；合成是重投影之后（没有就是上传之后）
    // 到这一拍结束，包括叠层。
    struct Gpu {
        bool hasUpload = false;
        double uploadMs = 0.0;
        bool hasWarp = false;
        double warpMs = 0.0;
        double compositeMs = 0.0;
        double frameMs = 0.0;
        bool hasScene = false;            // 有场景通道（开着无人机，或者 --post）：背景和无人机画进场景图的时间，只在有场景通道的拍上有
        double sceneMs = 0.0;
        bool hasMotion = false;           // 开着动态模糊（C20 的后半）：模糊通道的时间，只在有的拍上有
        double motionMs = 0.0;
        bool hasBloom = false;            // 开着后处理：泛光的 7 个通道的时间，只在有的拍上有
        double bloomMs = 0.0;
    };

    Metrics(const Config& config, int64_t startNs);

    // 每次显示刷新提交时调用。返回这一行在 client_frames.csv 里的序号（从 0 数），
    // 之后用 recordGpu 把 GPU 的时间补进这一行；还没画面、没记行时返回空。
    // repeated 仅在欠载后重复上一帧时为 true；16->60 Hz 速率换算不算欠载。
    // 从画面解算的光照（C19，light/ImageLight），SCHEMA.md 的 client_frames.csv 末尾八列。开着无人机、用解算的光时每拍都有
    struct Light {
        double envLum = 0.0;            // 各向同性的环境光的亮度
        double env1Lum = 0.0;           // 一阶项的大小：沿三个轴的斜率各自取分量绝对值以后的亮度的和
        double sunX = 0.0;              // 太阳在基准里的方向（已归一）；没有太阳时三个都是 0
        double sunY = 0.0;
        double sunZ = 0.0;
        double sunLum = 0.0;            // 太阳的辐亮度的亮度
        double concentration = 0.0;     // 最新一张神经帧里亮斑的集中度
        double ms = 0.0;                // 最新一次解算用了多少毫秒
    };

    std::optional<size_t> recordRefresh(int64_t tSubmitNs, const VideoFrame* frame, int64_t tDequeueNs,
                                        size_t depthAtDequeue, size_t currentDepth,
                                        bool isNewNeuralFrame, bool repeated,
                                        const Pacer::Stats& pacerStats, size_t bufferOverflowed,
                                        bool hasOffset, int64_t offsetNs,
                                        std::optional<uint32_t> serverDroppedChunks, const Pose& pose,
                                        const std::optional<Flight>& flight = std::nullopt,
                                        const std::optional<Light>& light = std::nullopt);

    // 把一拍的 GPU 时间补进 recordRefresh 返回的那一行。GPU 的结果比提交晚两拍才取得到。
    // 行号超出范围时什么都不做。
    void recordGpu(size_t row, const Gpu& gpu);

    void recordStats(const wire::Stats& stats);
    void recordRttNs(int64_t rttNs);

    // B5（按键到像素）：记下发出去的 CONTROL 和收到的 ACK，退出时写 client_controls.csv、client_acks.csv，并按序号
    // 回推“按键到神经帧上屏”“按键到重投影帧上屏”（client_session.csv 的四列，定义见 SCHEMA.md）。
    // appliedStartNs 是这条 CONTROL 的窗口从哪儿起（0：还没有窗口被消费过）；heldKeys、mouseDx、mouseDy 是玩家
    // 这一拍的原始输入（飞行时 CONTROL 里的 keys、dx、dy 是 0）；四根杆只在飞行时有（hasSticks）。
    void recordControl(const wire::Control& control, int64_t appliedStartNs, uint16_t heldKeys, float mouseDx, float mouseDy,
                       bool hasSticks, double stickRoll, double stickPitch, double stickYaw, double stickThrottle);
    // rollout 是这个 chunk 属于第几轮（从 0 数）；tRecvNs 是渲染器处理这条 ACK 的那一拍的钟
    void recordAck(const wire::Ack& ack, uint32_t rollout, int64_t tRecvNs);

    // B5 的回推：预热以后的事件（输入从无到有的那条 CONTROL，见 SCHEMA.md）和每个事件量到的两个延迟，毫秒。
    // neural 里是量到了“第一个反映它的 chunk 的那一帧”上屏的事件；warp 里是窗口里有转动、又量到了重投影的拍的事件。
    struct KeyLatency {
        size_t events = 0;
        std::vector<double> neuralMs;
        std::vector<double> warpMs;
    };
    KeyLatency keyLatency(void) const;

    // 结束会话并写出三份 CSV（如果 outputDir 非空）。返回目录路径；没写返回空。
    // staleFramesDropped 是 B3b 重开以后丢掉的上一轮的剩帧（解码线程里丢的加缓冲里清的）。
    // specularEnv 是镜面环境光（C22）开着没有（--drone 且解算开着且没有 --no-specular-env）。
    std::string finish(int64_t endNs, const Pacer::Stats& finalPacerStats,
                       size_t finalBufferOverflowed,
                       bool hasOffset, int64_t finalOffsetNs,
                       std::optional<uint32_t> finalServerDroppedChunks,
                       uint64_t staleFramesDropped = 0, bool specularEnv = false);

    // 飞行的会话汇总（有画面的拍上算），写进 client_session.csv，退出时的汇总也用。不在飞时 has 是假。
    struct FlightSummary {
        bool has = false;
        double maxSpeedMps = 0.0;
        double pathM = 0.0;               // 机体走过的路；重新起飞的那一跳不算
        double altitudeMinM = 0.0;
        double altitudeMaxM = 0.0;
        double minBattery = 1.0;
        double maxCamSpeedU = 0.0;
        double maxCamLagM = 0.0;
        uint64_t camSpeedClamps = 0;      // 各次起飞里的最大值，也就是最后一次起飞以来（重新起飞时计数归零）
        uint64_t camTurnClamps = 0;
    };
    FlightSummary flightSummary(void) const { return m_flight; }

    // 预热之后取到了 GPU 时间的那些拍，退出时的汇总和 HUD 用。
    struct GpuSummary {
        size_t frames = 0;
        double uploadMsP50 = 0.0;
        double compositeMsP50 = 0.0;
        double frameMsP50 = 0.0;
        double frameMsP95 = 0.0;
        double frameMsP99 = 0.0;
        double frameMsMax = 0.0;
        size_t warpedFrames = 0;        // 预热之后重投影的拍数，不管 GPU 的时间量没量到
        double warpMsP50 = 0.0;         // 只在重投影的拍上算；一拍都没有量到时是 0
        double sceneMsP50 = 0.0;        // 只在有场景通道的拍上算；一拍都没有量到时是 0
        double bloomMsP50 = 0.0;        // 只在开着后处理的拍上算；一拍都没有量到时留空
        double motionMsP50 = 0.0;       // 只在开着动态模糊的拍上算；一拍都没有量到时留空
    };
    GpuSummary gpuSummary(void) const;

    static std::string detectClientMachine(void);

private:
    struct FrameRow {
        uint64_t frameId = 0;        // chunk * stride + idx，见 SCHEMA.md
        uint32_t chunk = 0;
        uint16_t idx = 0;
        int64_t tRecvNs = 0;
        int64_t tDecodedNs = 0;
        int64_t tEnqueueNs = 0;
        int64_t tDequeueNs = 0;
        int64_t tSubmitNs = 0;
        size_t depthEnqueue = 0;
        size_t depthDequeue = 0;
        bool repeated = false;
        int64_t tGenStartSrvNs = 0;
        int64_t tReadySrvNs = 0;
        int64_t tSendSrvNs = 0;
        bool hasOffset = false;
        int64_t clockOffsetNs = 0;
        Pose pose;
        bool hasGpu = false;
        Gpu gpu;
        std::optional<Flight> flight;
        std::optional<Light> light;
    };

    // B5：一条发出去的 CONTROL
    struct ControlRow {
        uint32_t seq = 0;
        int64_t tClientNs = 0;
        uint16_t keys = 0;
        uint16_t bufferDepth = 0;
        uint16_t bufferTarget = 0;
        float dx = 0.0f;
        float dy = 0.0f;
        uint8_t flags = 0;
        uint8_t nPoses = 0;
        bool hasAppliedStart = false;
        int64_t appliedStartNs = 0;
        double windowTurnDeg = 0.0;    // 窗口的 4 个相对位姿各自的角度的和，度
        double windowMoveU = 0.0;      // 各自的平移的长度的和，u
        uint16_t heldKeys = 0;
        float mouseDx = 0.0f;
        float mouseDy = 0.0f;
        bool hasInput = false;         // 玩家这一拍有输入：按着键，或者鼠标动了
        bool hasSticks = false;
        double stickRoll = 0.0;
        double stickPitch = 0.0;
        double stickYaw = 0.0;
        double stickThrottle = 0.0;
    };

    // B5：一条收到的 ACK
    struct AckRow {
        uint32_t chunk = 0;
        uint32_t rollout = 0;
        bool hasOnset = false;
        uint32_t onsetSeq = 0;
        int onsetSlot = -1;      // 引擎没给时是 -1
        int onsetIdx = -1;
        uint8_t flags = 0;
        int64_t tSampleSrvNs = 0;     // 云端的钟
        double slotMs = 0.0;
        std::array<float, 6> axes{};
        float timeScale = 1.0f;
        bool hasApplied = false;
        int64_t appliedTClientNs = 0;
        int64_t tRecvNs = 0;
    };


    Config m_config;
    int64_t m_warmupEndNs = 0;

    bool m_warmedUp = false;
    int64_t m_measuredStartNs = 0;
    int64_t m_prevMeasuredSubmitNs = 0;
    uint64_t m_measuredFrames = 0;
    uint64_t m_measuredNeuralFrames = 0;
    uint64_t m_measuredWarpedFrames = 0;
    double m_depthSum = 0.0;

    // 预热结束时刻的基线计数，用来算预热之后增量
    uint64_t m_baseUnderruns = 0;
    uint64_t m_baseRepeats = 0;
    uint64_t m_baseClientDropped = 0;
    std::optional<uint32_t> m_baseServerDropped;

    // 按每秒分桶计神经层上屏帧率，避免 16->60 Hz 单帧量化（3/4/4/4 拍）把中位数压成 15 fps
    int64_t m_bucketStartNs = 0;
    uint64_t m_bucketNeuralFrames = 0;
    std::vector<double> m_playbackFpsBuckets;

    std::vector<double> m_frameMs;
    std::vector<double> m_genMs;
    std::vector<double> m_encodeMs;
    std::vector<double> m_netMs;
    std::vector<double> m_bufferMs;
    std::vector<double> m_displayMs;
    std::vector<double> m_allRttMs;
    std::vector<double> m_measuredRttMs;
    std::vector<double> m_gpuUploadMs;
    std::vector<double> m_gpuWarpMs;
    std::vector<double> m_gpuSceneMs;
    std::vector<double> m_gpuBloomMs;
    std::vector<double> m_gpuMotionMs;
    std::vector<double> m_lightMs;          // 预热以后每拍记下的解算时间（最新一次的）
    std::vector<double> m_gpuCompositeMs;
    std::vector<double> m_gpuFrameMs;

    std::vector<FrameRow> m_frameRows;
    std::vector<wire::Stats> m_statsRows;
    std::vector<ControlRow> m_controlRows;
    std::vector<AckRow> m_ackRows;
    FlightSummary m_flight;
    bool m_flightHasPrev = false;
    Flight m_flightPrev;
};
