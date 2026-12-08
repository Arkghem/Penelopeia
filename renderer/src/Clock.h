#pragma once

#include <chrono>
#include <cstdint>

// 客户端的时间戳一律取 std::chrono::steady_clock 的纳秒数，和 data/metrics/SCHEMA.md 的约定一致。
//
// 在这台 Mac 上它是 CLOCK_MONOTONIC_RAW：开机以来的时间，含睡眠。Python 的 time.monotonic_ns()
// 是 CLOCK_UPTIME_RAW，不含睡眠，两者相差开机以来睡眠的总时长（12 月 8 日实测相差 34.8 天）。
// 醒着的时候两个钟走速相同，所以 PING/PONG 估出来的时钟偏移是个常数，只是对着本机的
// 假桥接时它不是 0。
inline int64_t nowNs(void) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline constexpr int64_t kNsPerMs = 1'000'000;
inline constexpr int64_t kNsPerSecond = 1'000'000'000;
