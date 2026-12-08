// framebuffer_test：抖动缓冲的单元测试。不开窗口、不用 GPU。
//
//   1. 按帧号有序，look() 报出的 oldest、newest、count、latestDue
//   2. 满了丢最旧的，计入 overflowed；缩小容量也一样
//   3. take() 取走指定的帧，比它旧的一并丢掉；取不到时没有值
//   4. clear() 清空并报出丢了几帧
//   5. 两个线程：一个放、一个取，最后帧数对得上，取走的帧号各不相同
//   6. DecodeLoop 的播放序号：首个 13 帧 chunk 后不留空洞，跳 chunk 留空，重开清零
//
// 退出码：0 = 全部通过；非 0 = 失败，失败项打印到 stderr，带行号。

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <vector>

#include "video/DecodeLoop.h"
#include "video/FrameBuffer.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

VideoFrame makeFrame(uint64_t id) {
    VideoFrame frame;
    frame.frameId = id;
    frame.rgba = { uint8_t(id), uint8_t(id >> 8), uint8_t(id >> 16), 255 };
    return frame;
}

} // namespace

int main() {
    constexpr uint64_t kNoFrame = FrameBuffer::kNoFrame;

    // ---- 1. 顺序和 look() ----
    {
        FrameBuffer buffer(8);
        CHECK(buffer.look(kNoFrame).empty, "一开始是空的");
        CHECK(!buffer.take(0).has_value(), "空的时候取不到");
        for (uint64_t id = 3; id < 9; ++id) {
            CHECK(buffer.push(makeFrame(id), 1000) == 0, "没满时不丢");
        }
        const FrameBuffer::View all = buffer.look(kNoFrame);
        CHECK(all.count == 6 && all.oldest == 3 && all.newest == 8 && !all.empty, "6 帧，最旧 3，最新 8");
        CHECK(all.latestDue == 8, "不限 due 时 latestDue 是最新的");
        CHECK(buffer.look(6).latestDue == 6, "due 是 6 时 latestDue 是 6");
        CHECK(buffer.look(100).latestDue == 8, "due 超过最新帧时 latestDue 是最新的");
        CHECK(buffer.look(2).latestDue == kNoFrame, "没有不超过 due 的帧时 latestDue 没有值");
    }

    // ---- 2. 满了丢最旧的 ----
    {
        FrameBuffer buffer(4);
        for (uint64_t id = 0; id < 5; ++id) {
            buffer.push(makeFrame(id), 1000);
        }
        CHECK(buffer.overflowed() == 1, "第 5 帧进来时丢了最旧的 1 帧");
        CHECK(buffer.look(kNoFrame).newest == 4 && buffer.look(kNoFrame).count == 4, "剩 1 到 4");
        const VideoFrame taken = *buffer.take(1);
        CHECK(taken.rgba[0] == 1 && taken.tEnqueueNs == 1000, "取回的帧内容对，t_enqueue 是放进去的时刻");
        CHECK(taken.depthAtEnqueue == 2, "第 1 帧放进去时缓冲里是第 2 帧");
        buffer.setCapacity(2);
        CHECK(buffer.look(kNoFrame).count == 2 && buffer.look(kNoFrame).oldest == 3 && buffer.overflowed() == 2,
              "缩小容量丢掉最旧的，也计数");
    }

    // ---- 3. take() ----
    {
        FrameBuffer buffer(8);
        for (uint64_t id = 0; id < 6; ++id) {
            buffer.push(makeFrame(id), 1000);
        }
        CHECK(buffer.take(3).has_value(), "取走第 3 帧");
        const FrameBuffer::View after = buffer.look(kNoFrame);
        CHECK(after.count == 2 && after.newest == 5, "比它旧的 0、1、2 一并丢掉，剩 4、5");
        CHECK(buffer.overflowed() == 0, "take() 丢掉的不算溢出，那是节拍器的计数");
        CHECK(!buffer.take(3).has_value(), "取过的帧再取不到");
        CHECK(!buffer.take(1).has_value(), "比缓冲里最旧的还旧的帧取不到，也不动缓冲");
        CHECK(buffer.look(kNoFrame).count == 2, "取不到时缓冲不变");
        CHECK(!buffer.take(kNoFrame).has_value(), "哨兵值取不到帧");
        CHECK(buffer.look(kNoFrame).count == 2, "哨兵值也不动缓冲：看一眼是空的、取的时候已经有帧了，不能把它们当旧帧清掉");
    }

    // ---- 4. clear() ----
    {
        FrameBuffer buffer(8);
        for (uint64_t id = 0; id < 3; ++id) {
            buffer.push(makeFrame(id), 1000);
        }
        CHECK(buffer.clear() == 3, "clear() 报出丢了几帧");
        CHECK(buffer.look(kNoFrame).empty, "清空了");
        CHECK(buffer.clear() == 0, "再清一次是 0");
        CHECK(buffer.push(makeFrame(0), 2000) == 0, "清空以后帧号可以从头来（重开）");
    }

    // ---- 5. 两个线程 ----
    {
        FrameBuffer buffer(16);
        constexpr uint64_t kTotal = 2000;
        std::mutex takenMutex;
        std::set<uint64_t> taken;
        std::atomic<bool> producerDone{ false };
        std::thread producer([&] {
            for (uint64_t id = 0; id < kTotal; ++id) {
                buffer.push(makeFrame(id), static_cast<int64_t>(id));
            }
            producerDone = true;
        });
        std::thread consumer([&] {
            // 取最旧的：take() 会把比目标旧的帧一并丢掉而不计数，那部分归节拍器管
            while (true) {
                const FrameBuffer::View view = buffer.look(kNoFrame);
                if (view.empty) {
                    if (producerDone) {
                        break;
                    }
                    std::this_thread::yield();
                    continue;
                }
                if (const auto frame = buffer.take(view.oldest)) {
                    const std::lock_guard lock(takenMutex);
                    taken.insert(frame->frameId);
                }
            }
        });
        producer.join();
        consumer.join();
        const std::lock_guard lock(takenMutex);
        const size_t sum = taken.size() + buffer.look(kNoFrame).count + buffer.overflowed();
        if (sum != kTotal) {
            std::fprintf(stderr, "       取走 %zu，剩下 %zu，溢出 %zu\n", taken.size(),
                         buffer.look(kNoFrame).count, buffer.overflowed());
        }
        CHECK(sum == kTotal, "取走的 + 剩下的 + 溢出的 = 放进去的");
        CHECK(buffer.look(kNoFrame).empty, "生产者停下之后消费者把剩下的都取走了");
    }

    // ---- 6. DecodeLoop 的播放序号：13 帧首 chunk、跳 chunk、重开 ----
    {
        FrameBuffer buffer(64);
        auto wireRaw = [](uint32_t chunk, uint16_t idx) {
            wire::Frame f;
            f.chunk = chunk;
            f.idx = idx;
            f.stride = 16;
            f.width = 4;
            f.height = 4;
            f.codec = wire::kRaw;
            f.data.assign(4 * 4 * 3, static_cast<uint8_t>(idx));
            return f;
        };
        {
            DecodeLoop loop(4, 4, FrameCodec::Raw, buffer);
            for (uint16_t i = 0; i < 13; ++i) loop.submit(wireRaw(0, i));
            for (uint16_t i = 0; i < 4; ++i) loop.submit(wireRaw(1, i));
            loop.submit(wireRaw(3, 0)); // 跳过了 chunk 2
            while (loop.decoded() < 18) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(buffer.look(kNoFrame).count == 18, "18 帧全部进了缓冲");
            for (uint64_t expected = 0; expected < 17; ++expected) {
                const auto got = buffer.take(expected);
                CHECK(got.has_value() && got->frameId == expected,
                      "13 帧的 chunk 0 紧接 chunk 1，播放序号 0..16 连续不留空洞");
            }
            const auto afterGap = buffer.take(33);
            CHECK(afterGap.has_value() && afterGap->chunk == 3 && afterGap->idx == 0,
                  "跳过一整个 16 帧的 chunk 2，播放序号空出 16 帧到 33");

            // 帧号倒退：重开，清掉之前还没取的，序号从 0 重新开始
            loop.submit(wireRaw(3, 1));
            loop.submit(wireRaw(0, 0));
            while (loop.decoded() < 20) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(loop.restarts() == 1, "chunk 倒退记作一次重开");
            const FrameBuffer::View view = buffer.look(kNoFrame);
            CHECK(view.count == 1 && view.oldest == 0 && view.newest == 0,
                  "重开清掉了旧帧，新帧的播放序号回到 0");
        }
    }

    if (g_failures == 0) {
        std::printf("[PASS] framebuffer_test: %d checks\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
