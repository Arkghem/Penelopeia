#pragma once

#include <chrono>
#include <cstdint>

// 客户端的时间戳一律取 Mac 单调时钟的纳秒数，和 data/metrics/SCHEMA.md 的约定一致。
inline int64_t nowNs(void) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline constexpr int64_t kNsPerMs = 1'000'000;
inline constexpr int64_t kNsPerSecond = 1'000'000'000;
