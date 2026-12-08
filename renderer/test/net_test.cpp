// net_test：NetClient 对着假桥接跑一遍，由 mock/test_net_cpp.py 驱动，不开窗口。
//
//   net_test <地址> <端口> [发 CONTROL 的秒数]
//
// 连上、等 HELLO、按 60 Hz 发 CONTROL、每秒 5 次 PING 并用 PONG 估时钟偏移、收几帧，
// 最后发 CTRL_QUIT，等对端关连接。把看到的东西印成一行 JSON。
// 退出码 0 表示流程都走通了。
//
// 时钟偏移在同一个 Mac 上也不是 0：Python 的 time.monotonic_ns() 是 CLOCK_UPTIME_RAW（不含睡眠），
// C++ 的 steady_clock 是 CLOCK_MONOTONIC_RAW（含睡眠），两者差的是开机以来睡眠的时间。
// 所以这里不检查偏移的数值，检查的是多次测量是否一致。

#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "Clock.h"
#include "net/NetClient.h"

namespace {

struct State : NetEvents {
    std::mutex mutex;
    std::condition_variable wake;

    std::optional<wire::Hello> hello;
    uint64_t frames = 0;
    uint64_t stats = 0;
    uint64_t acks = 0;
    uint64_t pongs = 0;
    uint32_t lastChunk = 0;
    uint16_t lastIdx = 0;
    bool disconnected = false;

    std::map<uint32_t, wire::Ping> pending;     // 发出去还没回来的 PING
    wire::OffsetEstimator offset;               // 只在收线程上用
    int64_t offsetMinNs = INT64_MAX;
    int64_t offsetMaxNs = INT64_MIN;
    int64_t rttMinNs = INT64_MAX;
    uint32_t offsetSamples = 0;

    void onHello(const wire::Hello& h) override {
        const std::lock_guard lock(mutex);
        hello = h;
        wake.notify_all();
    }
    void onFrame(wire::Frame&& f) override {
        const std::lock_guard lock(mutex);
        ++frames;
        lastChunk = f.chunk;
        lastIdx = f.idx;
        wake.notify_all();
    }
    void onStats(const wire::Stats&) override {
        const std::lock_guard lock(mutex);
        ++stats;
    }
    void onAck(const wire::Ack&) override {
        const std::lock_guard lock(mutex);
        ++acks;
    }
    void onPong(const wire::Pong& pong, int64_t tNowNs) override {
        const std::lock_guard lock(mutex);
        ++pongs;
        const auto it = pending.find(pong.id);
        if (it == pending.end()) {
            return;
        }
        const auto [rtt, offsetNs] = offset.add(it->second, pong, tNowNs);
        pending.erase(it);
        offsetMinNs = std::min(offsetMinNs, offsetNs);
        offsetMaxNs = std::max(offsetMaxNs, offsetNs);
        rttMinNs = std::min(rttMinNs, rtt);
        ++offsetSamples;
        wake.notify_all();
    }
    void onDisconnected() override {
        const std::lock_guard lock(mutex);
        disconnected = true;
        wake.notify_all();
    }

    void ping(NetClient& net, uint32_t id) {
        const wire::Ping ping{ .tSend = nowNs(), .id = id };
        {
            const std::lock_guard lock(mutex);
            pending.emplace(id, ping);
        }
        net.sendPing(ping);
    }

    template <typename Pred>
    bool waitFor(Pred ready, int timeoutMs) {
        std::unique_lock lock(mutex);
        return wake.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return ready(); });
    }
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "用法：net_test <地址> <端口> [发 CONTROL 的秒数]\n");
        return 2;
    }
    const double seconds = argc > 3 ? std::stod(argv[3]) : 1.5;
    try {
        State state;
        NetClient net(argv[1], static_cast<uint16_t>(std::stoi(argv[2])));
        net.start(state);
        if (!state.waitFor([&] { return state.hello.has_value(); }, 5000)) {
            fprintf(stderr, "5 秒里没有收到 HELLO\n");
            return 1;
        }
        const wire::Hello hello = *state.hello;

        // 60 Hz 的 CONTROL，每 200 毫秒一个 PING
        const int64_t startNs = nowNs();
        int64_t nextPingNs = startNs;
        uint32_t seq = 0;
        while (nowNs() - startNs < static_cast<int64_t>(seconds * static_cast<double>(kNsPerSecond))) {
            wire::Control control;
            control.seq = seq++;
            control.tClient = nowNs();
            control.keys = wire::keys::kW | wire::keys::kShift;
            control.bufferDepth = 8;
            control.dx = 1.5f;
            control.dy = -2.0f;
            net.sendControl(control);
            if (nowNs() >= nextPingNs) {
                state.ping(net, 1000 + seq);
                nextPingNs += 200 * kNsPerMs;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        const uint32_t controlSeq = seq;
        const bool gotFrames = state.waitFor([&] { return state.frames >= 4; }, 3000);
        const bool gotOffsets = state.waitFor([&] { return state.offsetSamples >= 3; }, 3000);

        wire::Control quit;
        quit.seq = seq++;
        quit.tClient = nowNs();
        quit.flags = wire::ctrl::kQuit;
        net.sendControl(quit);
        const bool sawDisconnect = state.waitFor([&] { return state.disconnected; }, 5000);
        net.stop();

        {
            const std::lock_guard lock(state.mutex);
            printf("{");
            printf("\"hello\":{\"protocol_version\":%u,\"width\":%u,\"height\":%u,\"fps\":%.9g,"
                   "\"frames_per_chunk\":%u,\"codec\":%u,\"flags\":%u,\"scene\":\"%s\",\"prompt\":\"%s\"},",
                   unsigned(hello.protocolVersion), unsigned(hello.width), unsigned(hello.height),
                   static_cast<double>(hello.fps), unsigned(hello.framesPerChunk), unsigned(hello.codec),
                   unsigned(hello.flags), hello.scene.c_str(), hello.prompt.c_str());
            printf("\"frames\":%llu,\"stats\":%llu,\"acks\":%llu,\"pongs\":%llu,\"last_chunk\":%u,"
                   "\"last_idx\":%u,",
                   static_cast<unsigned long long>(state.frames),
                   static_cast<unsigned long long>(state.stats),
                   static_cast<unsigned long long>(state.acks),
                   static_cast<unsigned long long>(state.pongs), state.lastChunk, state.lastIdx);
            printf("\"offset_samples\":%u,\"offset_min_ns\":%lld,\"offset_max_ns\":%lld,\"rtt_min_ns\":%lld,",
                   state.offsetSamples, static_cast<long long>(state.offsetMinNs),
                   static_cast<long long>(state.offsetMaxNs), static_cast<long long>(state.rttMinNs));
            printf("\"controls_sent\":%u,\"got_frames\":%s,\"got_offsets\":%s,\"disconnected\":%s}\n",
                   controlSeq, gotFrames ? "true" : "false", gotOffsets ? "true" : "false",
                   sawDisconnect ? "true" : "false");
        }
        return gotFrames && gotOffsets && sawDisconnect ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "net_test：%s\n", e.what());
        return 1;
    }
}
