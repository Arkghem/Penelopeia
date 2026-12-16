#include "metrics/Metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace {

// 最近秩法的分位数，p 在 0 到 100 之间。
double percentileCopy(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t rank = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(values.size())));
    return values[std::min(rank, values.size()) - 1];
}

std::string csvEscape(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) {
        return text;
    }
    std::string out = "\"";
    for (char c : text) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out += c;
        }
    }
    out += '"';
    return out;
}

std::string formatFixed(double value, int precision) {
    if (!std::isfinite(value)) {
        return "";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

// B5：事件是“输入从无到有”的那条 CONTROL（按着键，或者鼠标动了），前面的 kQuietNs 里没有输入。
// 只对鼠标动了的事件量按键到重投影帧（重投影只做旋转）。起先按“相机从静止开始动”找事件，
// 可闭环的窗口从上一个被采用的 CONTROL 起算，引擎确认以前每一条 CONTROL 都把同一段运动再发一遍，
// 相邻两次输入不到一秒时就并成了一个事件，12 月 16 日改成按输入找。回推时帧的 t_gen_start 要晚于采样前
// 0.25 秒：引擎先记生成的起点再采样（隔几毫秒），上一个 chunk 的起点至少早半个 chunk。
constexpr int64_t kQuietNs = kNsPerSecond / 4;
constexpr int64_t kLatencyLimitNs = 10 * kNsPerSecond;   // 一个事件等它的帧最多等这么久，再久就不算了

// 一条 CONTROL 的窗口里转了多少度、挪了多少 u：每个相对位姿（先行后列的 4x4）的角度和平移的长度的和
void windowMotion(const std::vector<float>& poses, double& turnDeg, double& moveU) {
    turnDeg = 0.0;
    moveU = 0.0;
    constexpr double kRadToDeg = 180.0 / std::numbers::pi;
    for (size_t off = 0; off + 16 <= poses.size(); off += 16) {
        const float* m = poses.data() + off;
        const double trace = static_cast<double>(m[0]) + m[5] + m[10];
        turnDeg += std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * kRadToDeg;
        moveU += std::sqrt(static_cast<double>(m[3]) * m[3] + static_cast<double>(m[7]) * m[7] +
                           static_cast<double>(m[11]) * m[11]);
    }
}

std::string localDateIso(void) {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    return buf;
}

#ifdef __APPLE__
std::string sysctlString(const char* name) {
    size_t len = 0;
    if (::sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) {
        return {};
    }
    std::string out(len, '\0');
    if (::sysctlbyname(name, out.data(), &len, nullptr, 0) != 0) {
        return {};
    }
    while (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}
#elif defined(__linux__)
// Linux 上没有 sysctl。发行版的名字在 /etc/os-release 里，是 PRETTY_NAME="..." 这样的一行。
std::string osReleaseName(const char* path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        constexpr std::string_view kKey = "PRETTY_NAME=";
        if (line.rfind(kKey, 0) != 0) {
            continue;
        }
        std::string value = line.substr(kKey.size());
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
            value = value.substr(1, value.size() - 2);
        }
        return value;
    }
    return {};
}

// CPU 的型号在 /proc/cpuinfo 里，是第一行 "model name\t: ..."。不是每种 CPU 都有这一行，Arm 上就没有。
std::string cpuInfoModelName(const char* path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        constexpr std::string_view kKey = "model name";
        if (line.rfind(kKey, 0) != 0) {
            continue;
        }
        const size_t colon = line.find(':');
        const size_t begin = colon == std::string::npos ? std::string::npos : line.find_first_not_of(" \t", colon + 1);
        if (begin == std::string::npos) {
            continue;
        }
        return line.substr(begin);
    }
    return {};
}
#endif

} // namespace

std::string Metrics::detectClientMachine(void) {
#ifdef __APPLE__
    const std::string model = sysctlString("hw.model");
    const std::string cpu = sysctlString("machdep.cpu.brand_string");
    if (!model.empty() && !cpu.empty()) {
        return model + " (" + cpu + ")";
    }
    if (!cpu.empty()) {
        return cpu;
    }
    if (!model.empty()) {
        return model;
    }
#elif defined(__linux__)
    // 和 macOS 上同一种写法：系统加 CPU 的型号，比如 "Ubuntu 22.04.5 LTS (AMD Ryzen 9 7950X)"。
    const std::string osName = osReleaseName("/etc/os-release");
    const std::string cpu = cpuInfoModelName("/proc/cpuinfo");
    if (!osName.empty() && !cpu.empty()) {
        return osName + " (" + cpu + ")";
    }
    if (!cpu.empty()) {
        return cpu;
    }
    if (!osName.empty()) {
        return osName;
    }
#endif
    return "unknown";
}

Metrics::Metrics(const Config& config, int64_t startNs)
    : m_config(config), m_warmupEndNs(startNs + config.warmupNs) {
    m_frameRows.reserve(4096);
    m_frameMs.reserve(4096);
}

std::optional<size_t> Metrics::recordRefresh(int64_t tSubmitNs, const VideoFrame* frame, int64_t tDequeueNs,
                                            size_t depthAtDequeue, size_t currentDepth,
                                            bool isNewNeuralFrame, bool repeated,
                                            const Pacer::Stats& pacerStats, size_t bufferOverflowed,
                                            bool hasOffset, int64_t offsetNs,
                                            std::optional<uint32_t> serverDroppedChunks, const Pose& pose,
                                            const std::optional<Flight>& flight, const std::optional<Light>& light) {
    std::optional<size_t> rowIndex;
    if (frame != nullptr) {
        FrameRow row;
        row.pose = pose;
        row.flight = flight;
        row.light = light;
        row.frameId = static_cast<uint64_t>(frame->chunk) * frame->stride + frame->idx;
        row.chunk = frame->chunk;
        row.idx = frame->idx;
        row.tRecvNs = frame->tRecvNs;
        row.tDecodedNs = frame->tDecodedNs;
        row.tEnqueueNs = frame->tEnqueueNs;
        row.tDequeueNs = tDequeueNs;
        row.tSubmitNs = tSubmitNs;
        row.depthEnqueue = frame->depthAtEnqueue;
        row.depthDequeue = depthAtDequeue;
        row.repeated = repeated;
        row.tGenStartSrvNs = frame->tGenStartSrvNs;
        row.tReadySrvNs = frame->tReadySrvNs;
        row.tSendSrvNs = frame->tSendSrvNs;
        row.hasOffset = hasOffset;
        row.clockOffsetNs = offsetNs;
        m_frameRows.push_back(row);
        rowIndex = m_frameRows.size() - 1;

        if (flight.has_value()) {
            FlightSummary& f = m_flight;
            Flight& prev = m_flightPrev;
            f.has = true;
            if (!m_flightHasPrev) {
                f.altitudeMinM = f.altitudeMaxM = flight->altitudeM;
                f.minBattery = flight->battery;
                m_flightHasPrev = true;
            } else {
                const double jump = std::sqrt((flight->droneX - prev.droneX) * (flight->droneX - prev.droneX) +
                                              (flight->droneY - prev.droneY) * (flight->droneY - prev.droneY) +
                                              (flight->droneZ - prev.droneZ) * (flight->droneZ - prev.droneZ));
                // 一拍最多飞零点几米；比 1 米还多的是重新起飞，不算走过的路
                if (jump < 1.0) {
                    f.pathM += jump;
                }
            }
            prev = *flight;
            f.maxSpeedMps = std::max(f.maxSpeedMps, flight->speedMps);
            f.altitudeMinM = std::min(f.altitudeMinM, flight->altitudeM);
            f.altitudeMaxM = std::max(f.altitudeMaxM, flight->altitudeM);
            f.minBattery = std::min(f.minBattery, flight->battery);
            f.maxCamSpeedU = std::max(f.maxCamSpeedU, flight->camSpeedU);
            f.maxCamLagM = std::max(f.maxCamLagM, flight->camLagM);
            f.camSpeedClamps = std::max(f.camSpeedClamps, flight->camSpeedClamps);
            f.camTurnClamps = std::max(f.camTurnClamps, flight->camTurnClamps);
        }
    }

    if (!m_warmedUp) {
        if (tSubmitNs < m_warmupEndNs) {
            m_baseUnderruns = pacerStats.underruns;
            m_baseRepeats = pacerStats.repeats;
            m_baseClientDropped = pacerStats.dropped + bufferOverflowed;
            m_baseServerDropped = serverDroppedChunks;
            return rowIndex;
        }
        m_warmedUp = true;
        m_measuredStartNs = tSubmitNs;
        m_bucketStartNs = tSubmitNs;
    }

    if (m_measuredFrames > 0) {
        m_frameMs.push_back(static_cast<double>(tSubmitNs - m_prevMeasuredSubmitNs) / kNsPerMs);
    }
    m_prevMeasuredSubmitNs = tSubmitNs;
    ++m_measuredFrames;
    if (pose.warped) {
        ++m_measuredWarpedFrames;
    }
    m_depthSum += static_cast<double>(currentDepth);

    if (isNewNeuralFrame && frame != nullptr) {
        ++m_measuredNeuralFrames;
        ++m_bucketNeuralFrames;

        m_genMs.push_back(static_cast<double>(frame->tReadySrvNs - frame->tGenStartSrvNs) / kNsPerMs);
        m_encodeMs.push_back(static_cast<double>(frame->tSendSrvNs - frame->tReadySrvNs) / kNsPerMs);
        if (hasOffset) {
            const int64_t sendClientNs = frame->tSendSrvNs - offsetNs;
            m_netMs.push_back(static_cast<double>(frame->tRecvNs - sendClientNs) / kNsPerMs);
        }
        m_bufferMs.push_back(static_cast<double>(tDequeueNs - frame->tRecvNs) / kNsPerMs);
        m_displayMs.push_back(static_cast<double>(tSubmitNs - tDequeueNs) / kNsPerMs);
    }

    const int64_t bucketSpan = tSubmitNs - m_bucketStartNs;
    if (bucketSpan >= kNsPerSecond) {
        m_playbackFpsBuckets.push_back(
            static_cast<double>(m_bucketNeuralFrames) * static_cast<double>(kNsPerSecond) /
            static_cast<double>(bucketSpan));
        m_bucketStartNs = tSubmitNs;
        m_bucketNeuralFrames = 0;
    }
    return rowIndex;
}

void Metrics::recordGpu(size_t rowIndex, const Gpu& gpu) {
    if (rowIndex >= m_frameRows.size()) {
        return;
    }
    FrameRow& row = m_frameRows[rowIndex];
    row.hasGpu = true;
    row.gpu = gpu;
    // 分位数只统计预热之后提交的那几行，看的是这一行自己的提交时刻：GPU 的结果晚两拍才到
    if (row.tSubmitNs >= m_warmupEndNs) {
        if (gpu.hasUpload) {
            m_gpuUploadMs.push_back(gpu.uploadMs);
        }
        if (gpu.hasWarp) {
            m_gpuWarpMs.push_back(gpu.warpMs);
        }
        if (gpu.hasScene) {
            m_gpuSceneMs.push_back(gpu.sceneMs);
        }
        if (gpu.hasBloom) {
            m_gpuBloomMs.push_back(gpu.bloomMs);
        }
        if (gpu.hasMotion) {
            m_gpuMotionMs.push_back(gpu.motionMs);
        }
        if (row.light.has_value()) {
            m_lightMs.push_back(row.light->ms);
        }
        m_gpuCompositeMs.push_back(gpu.compositeMs);
        m_gpuFrameMs.push_back(gpu.frameMs);
    }
}

Metrics::GpuSummary Metrics::gpuSummary(void) const {
    GpuSummary g;
    g.frames = m_gpuFrameMs.size();
    g.warpedFrames = m_measuredWarpedFrames;
    if (!m_gpuWarpMs.empty()) {
        g.warpMsP50 = percentileCopy(m_gpuWarpMs, 50.0);
    }
    if (!m_gpuSceneMs.empty()) {
        g.sceneMsP50 = percentileCopy(m_gpuSceneMs, 50.0);
    }
    if (!m_gpuBloomMs.empty()) {
        g.bloomMsP50 = percentileCopy(m_gpuBloomMs, 50.0);
    }
    if (!m_gpuMotionMs.empty()) {
        g.motionMsP50 = percentileCopy(m_gpuMotionMs, 50.0);
    }
    if (m_gpuFrameMs.empty()) {
        return g;
    }
    g.frameMsP50 = percentileCopy(m_gpuFrameMs, 50.0);
    g.frameMsP95 = percentileCopy(m_gpuFrameMs, 95.0);
    g.frameMsP99 = percentileCopy(m_gpuFrameMs, 99.0);
    g.frameMsMax = *std::max_element(m_gpuFrameMs.begin(), m_gpuFrameMs.end());
    g.compositeMsP50 = percentileCopy(m_gpuCompositeMs, 50.0);
    if (!m_gpuUploadMs.empty()) {
        g.uploadMsP50 = percentileCopy(m_gpuUploadMs, 50.0);
    }
    return g;
}

void Metrics::recordStats(const wire::Stats& stats) {
    m_statsRows.push_back(stats);
}

void Metrics::recordRttNs(int64_t rttNs) {
    const double ms = static_cast<double>(rttNs) / kNsPerMs;
    m_allRttMs.push_back(ms);
    if (m_warmedUp) {
        m_measuredRttMs.push_back(ms);
    }
}

void Metrics::recordControl(const wire::Control& control, int64_t appliedStartNs, uint16_t heldKeys, float mouseDx,
                            float mouseDy, bool hasSticks, double stickRoll, double stickPitch, double stickYaw,
                            double stickThrottle) {
    ControlRow r;
    r.seq = control.seq;
    r.tClientNs = control.tClient;
    r.keys = control.keys;
    r.bufferDepth = control.bufferDepth;
    r.bufferTarget = control.bufferTarget;
    r.dx = control.dx;
    r.dy = control.dy;
    r.flags = control.flags;
    r.nPoses = static_cast<uint8_t>(control.poses.size() / 16);
    r.hasAppliedStart = appliedStartNs != 0;
    r.appliedStartNs = appliedStartNs;
    windowMotion(control.poses, r.windowTurnDeg, r.windowMoveU);
    r.heldKeys = heldKeys;
    r.mouseDx = mouseDx;
    r.mouseDy = mouseDy;
    r.hasInput = heldKeys != 0 || mouseDx != 0.0f || mouseDy != 0.0f;
    r.hasSticks = hasSticks;
    r.stickRoll = stickRoll;
    r.stickPitch = stickPitch;
    r.stickYaw = stickYaw;
    r.stickThrottle = stickThrottle;
    m_controlRows.push_back(r);
}

void Metrics::recordAck(const wire::Ack& ack, uint32_t rollout, int64_t tRecvNs) {
    AckRow r;
    r.chunk = ack.chunk;
    r.rollout = rollout;
    r.hasOnset = ack.onsetSeq != wire::kNoneU32;
    r.onsetSeq = ack.onsetSeq;
    r.onsetSlot = ack.onsetSlot.has_value() ? static_cast<int>(*ack.onsetSlot) : -1;
    r.onsetIdx = ack.onsetIdx.has_value() ? static_cast<int>(*ack.onsetIdx) : -1;
    r.flags = ack.flags;
    r.tSampleSrvNs = ack.tSample;
    r.slotMs = ack.slotMs;
    r.axes = ack.axes;
    r.timeScale = ack.timeScale;
    r.hasApplied = ack.appliedTClient.has_value();
    r.appliedTClientNs = ack.appliedTClient.value_or(0);
    r.tRecvNs = tRecvNs;
    m_ackRows.push_back(r);
}

Metrics::KeyLatency Metrics::keyLatency(void) const {
    KeyLatency k;
    if (!m_warmedUp) {
        return k;
    }
    std::optional<int64_t> lastInputNs;
    for (const ControlRow& c : m_controlRows) {
        if (!c.hasInput) {
            continue;
        }
        const bool quiet = !lastInputNs.has_value() || c.tClientNs - *lastInputNs >= kQuietNs;
        lastInputNs = c.tClientNs;
        if (!quiet || c.tClientNs < m_measuredStartNs) {
            continue;
        }
        ++k.events;
        // 第一个采到这条 CONTROL（或者它以后的一条）的 chunk：带回显的 ACK 看回显的 t_client，只发按键的老路看
        // onset_seq。按时间顺序找，第一条满足的就是
        const AckRow* ack = nullptr;
        for (const AckRow& a : m_ackRows) {
            if (a.hasApplied ? a.appliedTClientNs >= c.tClientNs : (a.hasOnset && a.onsetSeq >= c.seq)) {
                ack = &a;
                break;
            }
        }
        if (ack != nullptr) {
            const int onsetIdx = ack->onsetIdx < 0 ? 0 : ack->onsetIdx;
            const int64_t genAfterNs = ack->tSampleSrvNs - kQuietNs;
            for (const FrameRow& f : m_frameRows) {
                if (f.tSubmitNs < c.tClientNs || f.tGenStartSrvNs <= genAfterNs) {
                    continue;      // 按键以前的拍，和采样以前生成的帧（上一轮剩下的、上一个 chunk 的）
                }
                if (f.tSubmitNs - c.tClientNs > kLatencyLimitNs) {
                    break;
                }
                if (f.chunk < ack->chunk) {
                    break;          // 中间重开了一轮：这个 chunk 的帧没有上屏过
                }
                if (f.chunk == ack->chunk && f.idx < onsetIdx) {
                    continue;      // 同一个 chunk 里比 onset 更早的帧
                }
                k.neuralMs.push_back(static_cast<double>(f.tSubmitNs - c.tClientNs) / kNsPerMs);
                break;
            }
        }
        // 按键到重投影帧：只对鼠标动了的事件（转向），它以后第一个重投影的拍（步行时就是这一拍，最多晚一两拍）
        if (c.mouseDx != 0.0f || c.mouseDy != 0.0f) {
            for (const FrameRow& f : m_frameRows) {
                if (f.tSubmitNs < c.tClientNs) {
                    continue;
                }
                if (f.tSubmitNs - c.tClientNs > kQuietNs) {
                    break;
                }
                if (f.pose.warped) {
                    k.warpMs.push_back(static_cast<double>(f.tSubmitNs - c.tClientNs) / kNsPerMs);
                    break;
                }
            }
        }
    }
    return k;
}

std::string Metrics::finish(int64_t endNs, const Pacer::Stats& finalPacerStats,
                            size_t finalBufferOverflowed,
                            bool hasOffset, int64_t finalOffsetNs,
                            std::optional<uint32_t> finalServerDroppedChunks,
                            uint64_t staleFramesDropped, bool specularEnv) {
    if (m_config.outputDir.empty()) {
        return {};
    }

    const std::filesystem::path dir(m_config.outputDir);
    std::filesystem::create_directories(dir);

    // 1. client_frames.csv
    {
        std::ofstream out(dir / "client_frames.csv", std::ios::binary);
        if (!out) {
            throw std::runtime_error("写不出 " + (dir / "client_frames.csv").string());
        }
        out << "frame_id,chunk,idx,t_recv_ns,t_decoded_ns,t_enqueue_ns,t_dequeue_ns,t_submit_ns,"
               "buffer_depth_enqueue,buffer_depth_dequeue,repeated,warped,interpolated,"
               "t_gen_start_srv_ns,t_ready_srv_ns,t_send_srv_ns,clock_offset_ns,"
               "cam_yaw_deg,cam_pitch_deg,cam_x,cam_y,cam_z,"
               "frame_yaw_deg,frame_pitch_deg,frame_x,frame_y,frame_z,pose_delta_deg,"
               "gpu_upload_ms,gpu_composite_ms,gpu_frame_ms,"
               "warp_applied_deg,warp_clamped,gpu_warp_ms,"
               "latent_yaw_deg,latent_pitch_deg,frame_t,"
               // 飞行（C17，--fly）。不开 --fly 时这 22 列留空
               "flight_t,drone_x_m,drone_y_m,drone_z_m,drone_heading_deg,drone_roll_deg,drone_pitch_deg,drone_tilt_deg,"
               "drone_speed_mps,drone_vspeed_mps,drone_alt_m,drone_on_ground,"
               "drone_throttle,drone_hover_throttle,drone_volts,drone_battery,"
               "wind_x_mps,wind_y_mps,cam_speed_u,cam_lag_m,cam_speed_clamps,cam_turn_clamps,"
               // 末尾再加 1 列 gpu_scene_ms（C18，开着无人机时场景通道在 GPU 上的时间，只在量到的拍上上），
               // 和从画面解算的光照的 8 列（C19，开着无人机、用解算的光时每拍都有）
               "gpu_scene_ms,light_env_lum,light_env1_lum,light_sun_x,light_sun_y,light_sun_z,light_sun_lum,light_conc,light_ms,"
               // 末尾再加 1 列 gpu_bloom_ms（C20，开着后处理时泛光的 7 个通道在 GPU 上的时间，只在量到的拍上有）
               "gpu_bloom_ms,"
               // 末尾再加 1 列 gpu_motion_ms（C20 的后半，开着动态模糊时模糊通道在 GPU 上的时间，只在量到的拍上有）
               "gpu_motion_ms\n";
        for (const FrameRow& r : m_frameRows) {
            out << r.frameId << ','
                << r.chunk << ','
                << r.idx << ','
                << r.tRecvNs << ','
                << r.tDecodedNs << ','
                << r.tEnqueueNs << ','
                << r.tDequeueNs << ','
                << r.tSubmitNs << ','
                << r.depthEnqueue << ','
                << r.depthDequeue << ','
                << (r.repeated ? 1 : 0) << ','
                << (r.pose.warped ? 1 : 0) << ','
                << 0 << ','
                << r.tGenStartSrvNs << ','
                << r.tReadySrvNs << ','
                << r.tSendSrvNs << ',';
            if (r.hasOffset) {
                out << r.clockOffsetNs;
            }
            out << ',';
            out << r.pose.camYawDeg << ',' << r.pose.camPitchDeg << ','
                << r.pose.camX << ',' << r.pose.camY << ',' << r.pose.camZ;
            // 帧的位姿未知时这 6 列留空。后面还有 GPU 的列，不能像以前那样把它们省掉
            if (r.pose.hasFrame) {
                out << ',' << r.pose.frameYawDeg << ',' << r.pose.framePitchDeg << ','
                    << r.pose.frameX << ',' << r.pose.frameY << ',' << r.pose.frameZ << ','
                    << r.pose.deltaDeg;
            } else {
                out << ",,,,,,";      // 六个逗号隔出六个空字段
            }
            // GPU 的时间：运行时不支持时间戳、或者结果还没取到时这三列留空
            if (r.hasGpu) {
                out << ',';
                if (r.gpu.hasUpload) {
                    out << r.gpu.uploadMs;
                }
                out << ',' << r.gpu.compositeMs << ',' << r.gpu.frameMs;
            } else {
                out << ",,,";
            }
            // 重投影：转了的拍上写实际转的角度和有没有钳住；GPU 的时间只在转了、又量到了的拍上有
            out << ',' << r.pose.warpAppliedDeg << ',' << (r.pose.warpClamped ? 1 : 0) << ',';
            if (r.hasGpu && r.gpu.hasWarp) {
                out << r.gpu.warpMs;
            }
            // 隐帧自己的位姿和这一帧在隐帧里的位置（按视频帧插值，C15）。帧的位姿未知时这三列留空；
            // 以前是整个不写、行短三个字段，12 月 14 日加飞行的列时错位了，现在每行的列数和表头一样
            if (r.pose.hasFrame) {
                out << ',' << r.pose.latentYawDeg << ',' << r.pose.latentPitchDeg << ',' << r.pose.frameProgress;
            } else {
                out << ",,,";
            }
            // 飞行的读数。不开 --fly 时补上 22 个空字段
            if (r.flight.has_value()) {
                const Flight& f = *r.flight;
                out << ',' << f.t << ',' << f.droneX << ',' << f.droneY << ',' << f.droneZ
                    << ',' << f.headingDeg << ',' << f.rollDeg << ',' << f.pitchDeg << ',' << f.tiltDeg
                    << ',' << f.speedMps << ',' << f.verticalSpeedMps << ',' << f.altitudeM
                    << ',' << (f.onGround ? 1 : 0)
                    << ',' << f.throttle << ',' << f.hoverThrottle << ',' << f.volts << ',' << f.battery
                    << ',' << f.windX << ',' << f.windY
                    << ',' << f.camSpeedU << ',' << f.camLagM
                    << ',' << f.camSpeedClamps << ',' << f.camTurnClamps;
            } else {
                out << std::string(22, ',');
            }
            // 场景通道在 GPU 上的时间（C18）：不开无人机、运行时不支持时间戳、或者结果还没取到时留空
            out << ',';
            if (r.hasGpu && r.gpu.hasScene) {
                out << r.gpu.sceneMs;
            }
            // 从画面解算的光照（C19）：不开无人机、或者用固定的光时补上 8 个空字段
            if (r.light.has_value()) {
                const Light& l = *r.light;
                out << ',' << l.envLum << ',' << l.env1Lum << ',' << l.sunX << ',' << l.sunY << ',' << l.sunZ
                    << ',' << l.sunLum << ',' << l.concentration << ',' << l.ms;
            } else {
                out << ",,,,,,,,";
            }
            // 泛光（C20）：不开后处理、运行时不支持时间戳、或者结果还没取到时留空
            out << ',';
            if (r.hasGpu && r.gpu.hasBloom) {
                out << r.gpu.bloomMs;
            }
            // 动态模糊（C20 的后半）：不开、运行时不支持时间戳、或者结果还没取到时留空
            out << ',';
            if (r.hasGpu && r.gpu.hasMotion) {
                out << r.gpu.motionMs;
            }
            out << '\n';
        }
    }

    // 2. client_session.csv（预热 2 秒之后的汇总）
    {
        std::ofstream out(dir / "client_session.csv", std::ios::binary);
        if (!out) {
            throw std::runtime_error("写不出 " + (dir / "client_session.csv").string());
        }
        out << "session,date,source,duration_s,presented_frames,fps_mean,"
               "frame_ms_p50,frame_ms_p95,frame_ms_p99,playback_fps_p50,"
               "underruns,repeats,dropped_chunks_srv,dropped_frames_client,"
               "buffer_depth_target,buffer_depth_mean,"
               "key_to_neural_ms_p50,key_to_neural_ms_p95,key_to_warp_ms_p50,key_to_warp_ms_p95,"
               "rtt_ms_p50,rtt_ms_min,clock_offset_ns,"
               "gen_ms_p50,encode_ms_p50,net_ms_p50,buffer_ms_p50,display_ms_p50,"
               "gpu_upload_ms_p50,gpu_composite_ms_p50,gpu_frame_ms_p50,gpu_frame_ms_p95,gpu_frame_ms_p99,"
               "warped_frames,gpu_warp_ms_p50,"
               "client_machine,client_build,warp_max_deg,intrinsics_from,fx,fy,cx,cy,"
               // 飞行（C17）：fly 是 0 时后面 13 列留空
               "fly,flight_mode,meters_per_u,wind,flight_top_speed_mps,flight_max_speed_mps,flight_path_m,"
               "flight_alt_min_m,flight_alt_max_m,flight_min_battery,flight_max_cam_speed_u,flight_max_cam_lag_m,"
               "flight_speed_clamps,flight_turn_clamps,"
               // 无人机的模型（C18，文件名，不画时留空）、场景通道在 GPU 上的时间的中位数（只在开着无人机的拍上算），
               // 光照的来源（C19）和解算时间的中位数（用解算的光时才有）
               "drone_model,gpu_scene_ms_p50,light_source,light_ms_p50,post,gpu_bloom_ms_p50,motion_blur,gpu_motion_ms_p50,dissolve,"
               // B3b：重开以后丢掉的上一轮的剩帧；C22：镜面环境光开着没有
               "stale_frames_dropped,specular_env\n";

        const double durationS = m_warmedUp && endNs > m_measuredStartNs
            ? static_cast<double>(endNs - m_measuredStartNs) / static_cast<double>(kNsPerSecond)
            : 0.0;
        const double fpsMean = durationS > 0.0 ? static_cast<double>(m_measuredFrames) / durationS : 0.0;
        const std::optional<double> playbackFpsP50 = !m_playbackFpsBuckets.empty()
            ? std::optional<double>(percentileCopy(m_playbackFpsBuckets, 50.0))
            : (durationS > 0.0 ? std::optional<double>(static_cast<double>(m_measuredNeuralFrames) / durationS)
                               : std::nullopt);

        const uint64_t underruns = m_warmedUp && finalPacerStats.underruns >= m_baseUnderruns
            ? finalPacerStats.underruns - m_baseUnderruns : 0;
        const uint64_t repeats = m_warmedUp && finalPacerStats.repeats >= m_baseRepeats
            ? finalPacerStats.repeats - m_baseRepeats : 0;
        const uint64_t totalClientDropped = finalPacerStats.dropped + finalBufferOverflowed;
        const uint64_t clientDropped = m_warmedUp && totalClientDropped >= m_baseClientDropped
            ? totalClientDropped - m_baseClientDropped : 0;
        std::optional<uint32_t> serverDropped;
        if (m_warmedUp && finalServerDroppedChunks.has_value()) {
            const uint32_t base = m_baseServerDropped.value_or(0);
            serverDropped = *finalServerDroppedChunks >= base ? (*finalServerDroppedChunks - base) : *finalServerDroppedChunks;
        }
        const std::vector<double>& rttSource = !m_measuredRttMs.empty() ? m_measuredRttMs : m_allRttMs;
        // B5：按键到神经帧、按键到重投影帧（预热以后的事件），没有事件时四列留空
        const KeyLatency keys = keyLatency();

        out << csvEscape(m_config.session) << ','
            << localDateIso() << ','
            << csvEscape(m_config.source) << ','
            << formatFixed(durationS, 3) << ','
            << m_measuredFrames << ','
            << formatFixed(fpsMean, 2) << ','
            << (m_frameMs.empty() ? "" : formatFixed(percentileCopy(m_frameMs, 50.0), 3)) << ','
            << (m_frameMs.empty() ? "" : formatFixed(percentileCopy(m_frameMs, 95.0), 3)) << ','
            << (m_frameMs.empty() ? "" : formatFixed(percentileCopy(m_frameMs, 99.0), 3)) << ','
            << (playbackFpsP50.has_value() ? formatFixed(*playbackFpsP50, 2) : "") << ','
            << underruns << ','
            << repeats << ','
            << (serverDropped.has_value() ? std::to_string(*serverDropped) : "") << ','
            << clientDropped << ','
            << m_config.bufferDepthTarget << ','
            << (m_measuredFrames > 0 ? formatFixed(m_depthSum / static_cast<double>(m_measuredFrames), 2) : "") << ','
            << (keys.neuralMs.empty() ? "" : formatFixed(percentileCopy(keys.neuralMs, 50.0), 3)) << ','
            << (keys.neuralMs.empty() ? "" : formatFixed(percentileCopy(keys.neuralMs, 95.0), 3)) << ','
            << (keys.warpMs.empty() ? "" : formatFixed(percentileCopy(keys.warpMs, 50.0), 3)) << ','
            << (keys.warpMs.empty() ? "" : formatFixed(percentileCopy(keys.warpMs, 95.0), 3)) << ','
            << (rttSource.empty() ? "" : formatFixed(percentileCopy(rttSource, 50.0), 3)) << ','
            << (rttSource.empty() ? "" : formatFixed(*std::min_element(rttSource.begin(), rttSource.end()), 3)) << ',';
        if (hasOffset) {
            out << finalOffsetNs;
        }
        out << ','
            << (m_genMs.empty() ? "" : formatFixed(percentileCopy(m_genMs, 50.0), 3)) << ','
            << (m_encodeMs.empty() ? "" : formatFixed(percentileCopy(m_encodeMs, 50.0), 3)) << ','
            << (m_netMs.empty() ? "" : formatFixed(percentileCopy(m_netMs, 50.0), 3)) << ','
            << (m_bufferMs.empty() ? "" : formatFixed(percentileCopy(m_bufferMs, 50.0), 3)) << ','
            << (m_displayMs.empty() ? "" : formatFixed(percentileCopy(m_displayMs, 50.0), 3)) << ','
            << (m_gpuUploadMs.empty() ? "" : formatFixed(percentileCopy(m_gpuUploadMs, 50.0), 4)) << ','
            << (m_gpuCompositeMs.empty() ? "" : formatFixed(percentileCopy(m_gpuCompositeMs, 50.0), 4)) << ','
            << (m_gpuFrameMs.empty() ? "" : formatFixed(percentileCopy(m_gpuFrameMs, 50.0), 4)) << ','
            << (m_gpuFrameMs.empty() ? "" : formatFixed(percentileCopy(m_gpuFrameMs, 95.0), 4)) << ','
            << (m_gpuFrameMs.empty() ? "" : formatFixed(percentileCopy(m_gpuFrameMs, 99.0), 4)) << ','
            << m_measuredWarpedFrames << ','
            << (m_gpuWarpMs.empty() ? "" : formatFixed(percentileCopy(m_gpuWarpMs, 50.0), 4)) << ','
            << csvEscape(detectClientMachine()) << ','
            << csvEscape(m_config.clientBuild) << ','
            << formatFixed(m_config.warpMaxDeg, 1) << ','
            << csvEscape(m_config.intrinsicsFrom) << ','
            << formatFixed(m_config.fx, 3) << ',' << formatFixed(m_config.fy, 3) << ','
            << formatFixed(m_config.cx, 3) << ',' << formatFixed(m_config.cy, 3);
        out << ',' << (m_flight.has ? 1 : 0);
        if (m_flight.has) {
            const FlightSummary& f = m_flight;
            out << ',' << (m_config.flightManual ? "manual" : "angle")
                << ',' << formatFixed(m_config.metersPerU, 3)
                << ',' << (m_config.windEnabled ? 1 : 0)
                << ',' << formatFixed(m_config.topSpeedMps, 3)
                << ',' << formatFixed(f.maxSpeedMps, 3)
                << ',' << formatFixed(f.pathM, 3)
                << ',' << formatFixed(f.altitudeMinM, 3)
                << ',' << formatFixed(f.altitudeMaxM, 3)
                << ',' << formatFixed(f.minBattery, 4)
                << ',' << formatFixed(f.maxCamSpeedU, 3)
                << ',' << formatFixed(f.maxCamLagM, 3)
                << ',' << f.camSpeedClamps
                << ',' << f.camTurnClamps;
        } else {
            out << std::string(13, ',');
        }
        out << ',' << csvEscape(m_config.droneModel)
            << ',' << (m_gpuSceneMs.empty() ? "" : formatFixed(percentileCopy(m_gpuSceneMs, 50.0), 4))
            << ',' << csvEscape(m_config.lightSource)
            << ',' << (m_lightMs.empty() ? "" : formatFixed(percentileCopy(m_lightMs, 50.0), 4))
            << ',' << (m_config.post ? 1 : 0)
            << ',' << (m_gpuBloomMs.empty() ? "" : formatFixed(percentileCopy(m_gpuBloomMs, 50.0), 4))
            // 动态模糊（C20 的后半）：开没开，模糊通道在 GPU 上的时间的中位数（只在开着又量到的拍上算）
            << ',' << (m_config.motionBlur ? 1 : 0)
            << ',' << (m_gpuMotionMs.empty() ? "" : formatFixed(percentileCopy(m_gpuMotionMs, 50.0), 4))
            // 溶解噪声（C21）的强度；不画无人机时是 0
            << ',' << formatFixed(m_config.dissolve, 2)
            // B3b：重开以后丢掉的上一轮的剩帧
            << ',' << staleFramesDropped
            << ',' << (specularEnv ? 1 : 0);
        out << '\n';
    }

    // 3. engine_chunks.csv
    {
        std::ofstream out(dir / "engine_chunks.csv", std::ios::binary);
        if (!out) {
            throw std::runtime_error("写不出 " + (dir / "engine_chunks.csv").string());
        }
        out << "session,chunk,frames,t_gen_start_ns,t_dit_end_ns,t_decode_end_ns,"
               "s_per_chunk,dit_s,decode_s,dropped_chunks,queue_chunks,"
               "vram_used_mb,vram_total_mb,preset,sink_size,local_attn_size,resolution\n";
        const std::string resolution = std::to_string(m_config.width) + "x" + std::to_string(m_config.height);
        for (const wire::Stats& s : m_statsRows) {
            const double ditS = static_cast<double>(s.tDitEnd - s.tGenStart) / static_cast<double>(kNsPerSecond);
            const double decodeS = static_cast<double>(s.tDecodeEnd - s.tDitEnd) / static_cast<double>(kNsPerSecond);
            out << csvEscape(m_config.session) << ','
                << s.chunk << ','
                << s.frames << ','
                << s.tGenStart << ','
                << s.tDitEnd << ','
                << s.tDecodeEnd << ','
                << (std::isfinite(s.sPerChunk) ? formatFixed(s.sPerChunk, 6) : "") << ','
                << formatFixed(ditS, 6) << ','
                << formatFixed(decodeS, 6) << ','
                << s.droppedChunks << ','
                << s.queueChunks << ',';
            if (s.vramTotalMb > 0) {
                out << s.vramUsedMb << ',' << s.vramTotalMb;
            } else {
                out << ',';
            }
            out << ",,,," << resolution << '\n';
        }
    }

    // 4. client_controls.csv（B5）：发出去的每一条 CONTROL
    {
        std::ofstream out(dir / "client_controls.csv", std::ios::binary);
        if (!out) {
            throw std::runtime_error("写不出 " + (dir / "client_controls.csv").string());
        }
        out << "seq,t_client_ns,keys,dx,dy,buffer_depth,buffer_target,flags,n_poses,applied_start_ns,"
               "window_turn_deg,window_move_u,held_keys,mouse_dx,mouse_dy,"
               "stick_roll,stick_pitch,stick_yaw,stick_throttle\n";
        for (const ControlRow& r : m_controlRows) {
            out << r.seq << ',' << r.tClientNs << ',' << r.keys << ',' << r.dx << ',' << r.dy << ','
                << r.bufferDepth << ',' << r.bufferTarget << ',' << static_cast<int>(r.flags) << ','
                << static_cast<int>(r.nPoses) << ',';
            if (r.hasAppliedStart) {
                out << r.appliedStartNs;
            }
            out << ',' << formatFixed(r.windowTurnDeg, 9) << ',' << formatFixed(r.windowMoveU, 9)
                << ',' << r.heldKeys << ',' << r.mouseDx << ',' << r.mouseDy;
            // 飞行时的四根杆：步行时留空
            if (r.hasSticks) {
                out << ',' << r.stickRoll << ',' << r.stickPitch << ',' << r.stickYaw << ',' << r.stickThrottle;
            } else {
                out << ",,,,";
            }
            out << '\n';
        }
    }

    // 5. client_acks.csv（B5）：收到的每一条 ACK
    {
        std::ofstream out(dir / "client_acks.csv", std::ios::binary);
        if (!out) {
            throw std::runtime_error("写不出 " + (dir / "client_acks.csv").string());
        }
        out << "chunk,rollout,onset_seq,onset_slot,onset_idx,flags,t_sample_srv_ns,slot_ms,"
               "forward,strafe,vertical,pitch,yaw,roll,time_scale,applied_t_client_ns,t_recv_ns\n";
        for (const AckRow& r : m_ackRows) {
            out << r.chunk << ',' << r.rollout << ',';
            if (r.hasOnset) {
                out << r.onsetSeq;
            }
            out << ',' << (r.onsetSlot < 0 ? "" : std::to_string(r.onsetSlot))
                << ',' << (r.onsetIdx < 0 ? "" : std::to_string(r.onsetIdx))
                << ',' << static_cast<int>(r.flags) << ',' << r.tSampleSrvNs << ',' << r.slotMs;
            for (float a : r.axes) {
                out << ',' << a;
            }
            out << ',' << r.timeScale << ',';
            if (r.hasApplied) {
                out << r.appliedTClientNs;
            }
            out << ',' << r.tRecvNs << '\n';
        }
    }

    return dir.string();
}
