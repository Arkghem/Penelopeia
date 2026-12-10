// gpu_timer_test — GPU 时间戳（A9）：先校准时间戳本身，再用它量 Composer 的各个通道。离屏，不开窗口。
//
// 检查：
//   1. 支持：timestampComputeAndGraphics、timestampPeriod、timestampValidBits。
//      运行时不支持时间戳查询就跳过，退出码 0
//   2. 顺序：用真的 Composer 画 20 拍（832x464 的神经帧画到 1664x928，一半的拍带上传），
//      该写的标记都写了且不递减，帧的时间不小于各段之和，带上传的拍上传时间大于 0
//   3. 上传的边际成本：不打上传之后的标记，比较带上传和不带上传的拍的帧时间，只打出来
//   4. rendering 里面的标记分不分得开：叠层画 1 次和 8 次交替着画，叠层的开头先写一个标记。
//      分得开的话多出的时间该落在标记之后。只打出来，结论写在 GpuTimer.h 里
//   5. 量纲：两个标记之间放 2 次和 8 次 32 MB 的 copyBuffer（交替着测），时间戳明显跟着长，
//      8 次那组的时间戳和墙钟时间（提交到 fence）之比在 0.5 到 1.05 之间。
//      这一条把“时间戳其实是 CPU 提交的时刻”和“周期不对”两种情况筛出来
//   6. 开销：6a 不量和量通道边界交替着画，比较每拍 CPU 录命令加提交的时间；
//      6b 边界标记一样、叠层里再写 0 个和 1 个标记交替着画，帧时间之差是一个取样的代价；
//      6c 一批帧连着提交、GPU 一直是满的，不量和量各一批交替着做，每拍的墙钟时间之差是打点整体
//      让 GPU 多花的时间。只打出来
//
// 量之前先连着画半秒左右预热：GPU 的时钟随负载变，刚起来时同一种帧能慢一倍多，
// 所以要互相比的都在同一段里交替着画。
//
// PENELOPEIA_GPU_TEST_VALIDATE=1 时开验证层。
// 退出码：0 = 全部通过；非 0 = 失败（失败项打印到 stderr，带行号）。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "RHI/O5MInstance.h"
#include "render/Composer.h"
#include "render/GpuTimer.h"
#include "render/Screenshot.h"
#include "video/Decoder.h"
#include "video/TextureRing.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
    }
}
#define CHECK(cond, msg) check((cond), (msg), __LINE__)

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

void waitFence(const vk::raii::Device& device, const vk::Fence& fence) {
    if (device.waitForFences(fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("等 fence 失败");
    }
}

double medianOf(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5;
}

double minOf(const std::vector<double>& values) {
    return values.empty() ? 0.0 : *std::min_element(values.begin(), values.end());
}

struct FrameSync {
    vk::raii::CommandBuffer command;
    vk::raii::Fence fence;
};

FrameSync makeFrameSync(const vk::raii::Device& device, const vk::raii::CommandPool& pool) {
    vk::raii::CommandBuffers commands(device, { *pool, vk::CommandBufferLevel::ePrimary, 1 });
    return FrameSync{
        .command = std::move(commands.front()),
        .fence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled)),
    };
}

} // namespace

int main() {
    try {
        // ---- 1. 实例、设备、时间戳的支持 ----
        const char* validateEnv = std::getenv("PENELOPEIA_GPU_TEST_VALIDATE");
        const bool validate = validateEnv != nullptr && std::string_view(validateEnv) == "1";
        O5MInstance instance(O5MInstanceSpec{
            .applicationName = "penelopeia_gpu_timer_test",
            .enableValidation = validate,
        });
        O5MDevice device = instance.createDevice();
        const vk::raii::PhysicalDevice& physicalDevice = device.getPhysicalDevice();
        const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
        std::cout << "设备：" << properties.deviceName << '\n';

        const GpuTimer::Support support = GpuTimer::probe(physicalDevice, device.getQueueFamilyIndex());
        std::cout << "时间戳查询：timestampComputeAndGraphics "
                  << (support.supported ? "真" : "假") << "，timestampPeriod " << support.periodNs
                  << " 纳秒，timestampValidBits " << support.validBits << '\n';
        if (!support.supported) {
            std::cout << "[跳过] 这个运行时不支持时间戳查询，渲染器在它上面不量 GPU 时间\n";
            std::cout << g_checks << " 项检查，" << g_failures << " 项失败\n";
            return 0;
        }

        vk::raii::CommandPool commandPool(device.getDevice(),
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                      device.getQueueFamilyIndex()));
        std::vector<FrameSync> frames;
        for (uint32_t i = 0; i < 2; ++i) {
            frames.push_back(makeFrameSync(device.getDevice(), commandPool));
        }

        const uint32_t kNeuralWidth = 832;
        const uint32_t kNeuralHeight = 464;
        TextureRing ring(device, kNeuralWidth, kNeuralHeight);
        Composer composer(device, vk::Format::eB8G8R8A8Srgb, ring.setLayout());
        OffscreenTarget target(device, vk::Extent2D{ 1664, 928 }, vk::Format::eB8G8R8A8Srgb, 2);
        GpuTimer timer(device.getDevice(), support, 2);

        VideoFrame frame;
        frame.rgba.assign(ring.stagingBytes(), 0);
        for (uint32_t y = 0; y < kNeuralHeight; ++y) {
            uint8_t* row = frame.rgba.data() + static_cast<size_t>(y) * ring.rowPitch();
            for (uint32_t x = 0; x < kNeuralWidth; ++x) {
                row[x * 4 + 0] = static_cast<uint8_t>(x * 255 / (kNeuralWidth - 1));
                row[x * 4 + 1] = static_cast<uint8_t>(y * 255 / (kNeuralHeight - 1));
                row[x * 4 + 2] = static_cast<uint8_t>((x ^ y) & 0xff);
                row[x * 4 + 3] = 255;
            }
        }

        // 叠层的画法：沿用还绑着的管线、描述符集和视口再画几次全屏三角形，代表 HUD。
        // marks 大于 0 时先在 rendering 里面写这么多个 kCompositeEnd。它们到渲染实例结束才取样
        // （见第 4 项），所以也是“渲染实例末尾多一个标记”，第 6b 项拿它量一次取样的代价。
        struct OverlaySpec {
            uint32_t draws = 1;
            uint32_t marks = 0;
        };
        const auto makeOverlay = [&](OverlaySpec spec) {
            return Composer::Overlay([spec, &timer](vk::raii::CommandBuffer& cmd) {
                for (uint32_t m = 0; m < spec.marks; ++m) {
                    timer.mark(cmd, GpuTimer::Mark::kCompositeEnd);
                }
                for (uint32_t d = 0; d < spec.draws; ++d) {
                    cmd.draw(3, 1, 0, 0);
                }
            });
        };

        // 画一拍：等这个槽的 fence、重置命令缓冲、上传（stageAndUpload 为真时先把测试图案传进下一个
        // 纹理槽）、提交、等它完成。withTimer 为空时不量。返回：
        //   recordMs  CPU 录命令加提交的时间
        //   wallMs    墙钟上从录命令到 fence
        //   times     读回的时间戳
        struct Drawn {
            double recordMs = 0.0;
            double wallMs = 0.0;
            std::optional<GpuTimer::Times> times;
        };
        uint32_t drawCounter = 0;
        size_t texSlot = 0;          // 最近一次上传到的纹理槽
        const auto drawFrame = [&](const Composer::Overlay& ov, bool stageAndUpload, GpuTimer* withTimer,
                                   bool uploadEnd = true) {
            const uint32_t slot = drawCounter % 2;
            ++drawCounter;
            FrameSync& f = frames[slot];
            waitFence(device.getDevice(), *f.fence);
            device.getDevice().resetFences(*f.fence);
            f.command.reset();
            if (stageAndUpload) {
                texSlot = ring.stage(frame);
            }
            const Composer::Timing timing{ withTimer, slot, uploadEnd };
            const int64_t t0 = nowNs();
            composer.draw(ring, texSlot, stageAndUpload, target.target(slot), ov, f.command, &f.fence,
                          nullptr, nullptr, nullptr, withTimer != nullptr ? &timing : nullptr);
            const int64_t t1 = nowNs();
            waitFence(device.getDevice(), *f.fence);
            Drawn d;
            d.recordMs = static_cast<double>(t1 - t0) / 1e6;
            d.wallMs = static_cast<double>(nowNs() - t0) / 1e6;
            if (withTimer != nullptr) {
                d.times = timer.readBack(slot);
            }
            return d;
        };

        // 预热：GPU 的时钟随负载变，刚起来时同一种帧能慢一倍多。先连着画半秒左右再量，
        // 要互相比的几种也在同一段里交替着画。
        {
            const Composer::Overlay overlay = makeOverlay({ 1, 0 });
            const int64_t until = nowNs() + 600 * 1000 * 1000;
            while (nowNs() < until) {
                drawFrame(overlay, drawCounter % 2 == 0, nullptr);
            }
        }

        // ---- 2. 顺序：真的 Composer，该写的标记都打 ----
        {
            const Composer::Overlay overlay = makeOverlay({ 1, 0 });
            std::vector<double> uploadMs, compositeMs, frameMs;            size_t uploaded = 0;
            size_t notUploaded = 0;
            for (uint32_t i = 0; i < 20; ++i) {
                const bool upload = i % 2 == 0;
                const Drawn d = drawFrame(overlay, upload, &timer);
                const std::optional<GpuTimer::Times>& t = d.times;
                CHECK(t.has_value(), "时间戳读回来了");
                if (!t.has_value()) {
                    continue;
                }
                uint32_t written = 0;
                for (uint32_t m = 0; m < GpuTimer::kMarks; ++m) {
                    if (t->ns[m].has_value()) {
                        written |= 1u << m;
                    }
                }
                // 不上传的拍没有 kUploadEnd。这里没有重投影的拍，所以也没有 kWarpEnd
                uint32_t expected = (1u << static_cast<uint32_t>(GpuTimer::Mark::kFrameStart)) |
                                    (1u << static_cast<uint32_t>(GpuTimer::Mark::kFrameEnd));
                if (upload) {
                    expected |= 1u << static_cast<uint32_t>(GpuTimer::Mark::kUploadEnd);
                }
                CHECK(written == expected, "该写的标记都写了");
                bool ordered = true;
                std::optional<double> previous;
                for (uint32_t m = 0; m < GpuTimer::kMarks; ++m) {
                    if (t->ns[m].has_value()) {
                        ordered = ordered && (!previous.has_value() || *t->ns[m] >= *previous);
                        previous = t->ns[m];
                    }
                }
                CHECK(ordered, "标记不递减");

                const std::optional<double> up = t->uploadMs();
                const std::optional<double> comp = t->compositeMs();
                const double total = t->frameMs();
                CHECK(comp.has_value(), "合成的时间有");
                if (upload) {
                    ++uploaded;
                    CHECK(up.has_value() && *up > 0.0, "带上传的拍上传时间大于 0");
                } else {
                    ++notUploaded;
                    CHECK(!up.has_value(), "不上传的拍没有上传时间");
                }
                if (comp.has_value()) {
                    CHECK(*comp > 0.0 && total > 0.0, "各段非负，帧的时间大于 0");
                    const double sum = *comp + up.value_or(0.0);
                    CHECK(total + 1e-9 >= sum, "帧的时间不小于各段之和");
                    if (up.has_value()) {
                        uploadMs.push_back(*up);
                    }
                    compositeMs.push_back(*comp);
                    frameMs.push_back(total);
                }
            }
            CHECK(uploaded == 10 && notUploaded == 10, "一半的拍带上传");
            std::cout << "[量] 带上传后打标记：上传 p50 " << medianOf(uploadMs) << " 毫秒，合成 p50 "
                      << medianOf(compositeMs) << "，帧 p50 " << medianOf(frameMs) << "（20 拍）\n";
        }

        // ---- 3. 上传的边际成本：不打 kUploadEnd，比较带上传和不带上传的拍 ----
        //    两种拍本来就在交替，帧时间之差就是上传的边际成本。和第 2 项里 kUploadEnd 量出来的上传时间对照，
        //    能看出那个标记自己占多少。
        {
            const Composer::Overlay overlay = makeOverlay({ 1, 0 });
            std::vector<double> frameMs[2];       // [是否带上传]
            for (uint32_t i = 0; i < 120; ++i) {
                const bool upload = i % 2 == 0;
                const Drawn d = drawFrame(overlay, upload, &timer, false);
                if (!d.times.has_value()) {
                    continue;
                }
                CHECK(!d.times->uploadMs().has_value(), "不打 kUploadEnd 时没有上传时间");
                frameMs[upload ? 1 : 0].push_back(d.times->frameMs());
            }
            std::cout << "[量] 不打上传之后的标记：带上传的拍帧 p50 " << medianOf(frameMs[1]) << " 毫秒（"
                      << frameMs[1].size() << " 拍），不带的上传 p50 " << medianOf(frameMs[0]) << "（"
                      << frameMs[0].size() << " 拍），差 " << (medianOf(frameMs[1]) - medianOf(frameMs[0])) * 1e3
                      << " 微秒\n";
        }

        // ---- 4. rendering 里面的标记分不分得开 ----
        //    两种叠层交替着画：1 次和 8 次全屏三角形，叠层的开头都先写一个标记。
        //    分得开的话，多出的时间该落在标记之后。
        {
            std::vector<double> before[2], after[2], frameMs[2];
            const uint32_t draws[2] = { 1, 8 };
            for (uint32_t i = 0; i < 120; ++i) {
                const int k = static_cast<int>(i % 2);
                const Composer::Overlay overlay = makeOverlay({ draws[k], 1 });
                const Drawn d = drawFrame(overlay, (i / 2) % 2 == 0, &timer);   // 每种都有一半的拍带上传
                if (!d.times.has_value()) {
                    continue;
                }
                const GpuTimer::Times& t = *d.times;
                const std::optional<double> from = t.ns[static_cast<size_t>(GpuTimer::Mark::kUploadEnd)].has_value()
                    ? t.since(GpuTimer::Mark::kUploadEnd, GpuTimer::Mark::kCompositeEnd)
                    : t.since(GpuTimer::Mark::kFrameStart, GpuTimer::Mark::kCompositeEnd);
                const std::optional<double> to = t.since(GpuTimer::Mark::kCompositeEnd, GpuTimer::Mark::kFrameEnd);
                CHECK(from.has_value() && to.has_value(), "标记前后的两段都有");
                if (from.has_value() && to.has_value()) {
                    before[k].push_back(*from);
                    after[k].push_back(*to);
                    frameMs[k].push_back(t.frameMs());
                }
            }
            for (int k = 0; k < 2; ++k) {
                std::cout << "[量] 叠层画 " << draws[k] << " 次、开头带标记：标记之前 p50 "
                          << medianOf(before[k]) << " 毫秒，标记之后 p50 " << medianOf(after[k])
                          << "，帧 p50 " << medianOf(frameMs[k]) << "（"
                          << frameMs[k].size() << " 拍）\n";
            }
            std::cout << "[量] 叠层从 1 次加到 8 次（交替着画）：标记之前变了 "
                      << (medianOf(before[1]) - medianOf(before[0])) * 1e3 << " 微秒，标记之后变了 "
                      << (medianOf(after[1]) - medianOf(after[0])) * 1e3 << " 微秒，帧变了 "
                      << (medianOf(frameMs[1]) - medianOf(frameMs[0])) * 1e3 << " 微秒\n";
        }

        // ---- 5. 量纲：裸命令缓冲里的 copyBuffer ----
        {
            const vk::DeviceSize kBytes = 32ull << 20;
            const vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eTransferSrc |
                                               vk::BufferUsageFlagBits::eTransferDst;
            auto src = device.createBuffer(kBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal);
            // 每次拷贝写目标里不同的一段，前后两次不碰同一块，中间不用加屏障
            auto dst = device.createBuffer(kBytes * 8, usage, vk::MemoryPropertyFlagBits::eDeviceLocal);
            vk::raii::Queue& queue = device.getQueue();
            const auto measureCopies = [&](uint32_t copies) {
                FrameSync& f = frames[0];
                waitFence(device.getDevice(), *f.fence);
                device.getDevice().resetFences(*f.fence);
                f.command.reset();
                f.command.begin({});
                timer.beginFrame(0, f.command);
                for (uint32_t c = 0; c < copies; ++c) {
                    f.command.copyBuffer(*src.first, *dst.first, vk::BufferCopy(0, c * kBytes, kBytes));
                }
                timer.mark(f.command, GpuTimer::Mark::kFrameEnd);
                f.command.end();
                vk::SubmitInfo submitInfo;
                submitInfo.setCommandBuffers(*f.command);
                const int64_t t0 = nowNs();
                queue.submit(submitInfo, *f.fence);
                waitFence(device.getDevice(), *f.fence);
                const int64_t t1 = nowNs();
                const std::optional<GpuTimer::Times> t = timer.readBack(0);
                const double gpu = t.has_value() ? t->frameMs() : 0.0;
                return std::pair<double, double>{ gpu, static_cast<double>(t1 - t0) / 1e6 };
            };

            measureCopies(1);        // 预热
            // 两种交替着测，GPU 的时钟变了也均摊在两边
            std::vector<double> gpu[2], wall[2];
            const uint32_t counts[2] = { 2, 8 };
            for (int sample = 0; sample < 9; ++sample) {
                for (int k = 0; k < 2; ++k) {
                    const auto [g, w] = measureCopies(counts[k]);
                    gpu[k].push_back(g);
                    wall[k].push_back(w);
                }
            }
            const double gpuRatio = medianOf(gpu[1]) / std::max(medianOf(gpu[0]), 1e-9);
            const double wallRatio = medianOf(gpu[1]) / std::max(medianOf(wall[1]), 1e-9);
            std::cout << "[量] copyBuffer 32 MB：2 次 GPU " << medianOf(gpu[0]) << " 毫秒，墙钟 "
                      << medianOf(wall[0]) << "；8 次 GPU " << medianOf(gpu[1]) << " 毫秒，墙钟 "
                      << medianOf(wall[1]) << "；GPU 的比值 " << gpuRatio << "，GPU 和墙钟之比 "
                      << wallRatio << '\n';
            // 理想的比值是 4。GPU 的时钟随机器状态变，8 次那组偶尔慢一倍多，所以这里只要求明显增长；
            // 时间戳的量纲靠下面“和墙钟对得上”那条，它不受这个影响。
            CHECK(gpuRatio >= 2.0 && gpuRatio <= 12.0, "拷贝从 2 次加到 8 次，时间戳明显跟着长（比值在 2 到 12 之间）");
            CHECK(wallRatio >= 0.5 && wallRatio <= 1.05, "时间戳和墙钟时间对得上（之比在 0.5 到 1.05 之间）");
        }

        // ---- 6. 开销 ----
        //    6a. CPU：不量和量通道边界交替着画，比较每拍录命令加提交的时间。
        //        到 fence 的墙钟也打出来，但它主要是线程睡醒的延迟，噪声有几十微秒，只作参考
        //    6b. GPU：边界标记一样，叠层里再写 0 个和 1 个标记交替着画，帧时间之差就是一个取样的代价
        //        （这时不用切换编码器，是标记代价的下限）。同一个查询两次写之间要重置，所以只能加一个
        {
            std::vector<double> record[2], wall[2];
            for (int batch = 0; batch < 20; ++batch) {
                for (int v = 0; v < 2; ++v) {
                    const Composer::Overlay overlay = makeOverlay({ 1, 0 });
                    for (uint32_t i = 0; i < 8; ++i) {
                        const Drawn d = drawFrame(overlay, i % 2 == 0, v == 0 ? nullptr : &timer);
                        record[v].push_back(d.recordMs);
                        wall[v].push_back(d.wallMs);
                    }
                }
            }
            for (int v = 0; v < 2; ++v) {
                std::cout << "[量] " << (v == 0 ? "不量" : "量通道边界") << "：每拍 CPU 录制加提交 最小 "
                          << minOf(record[v]) << " 毫秒，p50 " << medianOf(record[v])
                          << "；到 fence 的墙钟 最小 " << minOf(wall[v]) << " 毫秒，p50 "
                          << medianOf(wall[v]) << "（" << wall[v].size() << " 拍）\n";
            }
            std::cout << "[量] 时间戳每拍在 CPU 上多花 " << (minOf(record[1]) - minOf(record[0])) * 1e3
                      << " 微秒（最小值）、" << (medianOf(record[1]) - medianOf(record[0])) * 1e3
                      << " 微秒（p50）；到 fence 的墙钟多花 "
                      << (medianOf(wall[1]) - medianOf(wall[0])) * 1e3 << " 微秒（p50）\n";

            std::vector<double> frameMs[2];
            const uint32_t extra[2] = { 0, 1 };
            for (uint32_t i = 0; i < 200; ++i) {
                const int k = static_cast<int>(i % 2);
                const Composer::Overlay overlay = makeOverlay({ 1, extra[k] });
                const Drawn d = drawFrame(overlay, (i / 2) % 2 == 0, &timer);
                if (d.times.has_value()) {
                    frameMs[k].push_back(d.times->frameMs());
                }
            }
            std::cout << "[量] 渲染实例里多一个标记：GPU 的帧 p50 " << medianOf(frameMs[0]) << " 到 "
                      << medianOf(frameMs[1]) << " 毫秒，差 " << (medianOf(frameMs[1]) - medianOf(frameMs[0])) * 1e3
                      << " 微秒（各 " << frameMs[0].size() << " 拍）\n";

            //    6c. 整体的扰动：一批帧连着提交、中间不等，GPU 一直是满的（CPU 每拍录命令加提交只要
            //        二十微秒上下），这时每拍的墙钟时间就是 GPU 的时间。不量的话没有时间戳可用，
            //        这是唯一能量到“不打点时 GPU 到底花多久”的办法。不量和量各一批，交替六轮。
            //        一批里只有第一拍上传：上传要改上传缓冲，而纹理环只有四个槽，连着提交时不等它用完会踩。
            //        每拍各画一张目标图：隔着几拍复用同一张的话，布局转换和上一回的写出之间没有同步，
            //        渲染器里复用之前一定等过 fence，这里没有。
            {
                const uint32_t kBatchFrames = 120;
                std::vector<FrameSync> many;
                for (uint32_t i = 0; i < kBatchFrames; ++i) {
                    many.push_back(makeFrameSync(device.getDevice(), commandPool));
                }
                // 每个命令缓冲一个槽，一批之内不重用，查询不会被在飞的帧踩到
                GpuTimer batchTimer(device.getDevice(), support, kBatchFrames);
                OffscreenTarget batchTarget(device, vk::Extent2D{ 1664, 928 }, vk::Format::eB8G8R8A8Srgb,
                                            kBatchFrames);
                const Composer::Overlay overlay = makeOverlay({ 1, 0 });
                std::vector<double> perWall[2], perCpu[2], perGpu[2];
                for (int round = 0; round < 6; ++round) {
                    for (int v = 0; v < 2; ++v) {
                        const bool timed = v == 1;
                        device.getDevice().waitIdle();
                        device.getDevice().resetFences(*many.back().fence);
                        texSlot = ring.stage(frame);
                        const int64_t t0 = nowNs();
                        for (uint32_t i = 0; i < kBatchFrames; ++i) {
                            FrameSync& f = many[i];
                            f.command.reset();
                            const Composer::Timing timing{ timed ? &batchTimer : nullptr, i };
                            composer.draw(ring, texSlot, i == 0, batchTarget.target(i), overlay, f.command,
                                          i + 1 == kBatchFrames ? &f.fence : nullptr, nullptr, nullptr, nullptr,
                                          timed ? &timing : nullptr);
                        }
                        const int64_t tSubmitted = nowNs();
                        waitFence(device.getDevice(), *many.back().fence);
                        const int64_t t1 = nowNs();
                        perWall[v].push_back(static_cast<double>(t1 - t0) / 1e6 / kBatchFrames);
                        perCpu[v].push_back(static_cast<double>(tSubmitted - t0) / 1e6 / kBatchFrames);
                        if (timed) {
                            std::vector<double> gpu;
                            for (uint32_t i = kBatchFrames / 4; i < kBatchFrames * 3 / 4; ++i) {
                                if (const std::optional<GpuTimer::Times> t = batchTimer.readBack(i); t.has_value()) {
                                    gpu.push_back(t->frameMs());
                                }
                            }
                            perGpu[v].push_back(medianOf(gpu));
                        }
                    }
                }
                for (int v = 0; v < 2; ++v) {
                    std::cout << "[量] 连着提交、" << (v == 0 ? "不量" : "量通道边界") << "：每拍墙钟 "
                              << medianOf(perWall[v]) << " 毫秒，其中 CPU "
                              << medianOf(perCpu[v]) << "（六批，每批 " << kBatchFrames << " 拍）\n";
                }
                std::cout << "[量] 连着提交时打点让每拍多了 "
                          << (medianOf(perWall[1]) - medianOf(perWall[0])) * 1e3 << " 微秒（"
                          << medianOf(perWall[0]) * 1e3 << " 到 " << medianOf(perWall[1]) * 1e3
                          << "）；同一批里时间戳报的帧 p50 " << medianOf(perGpu[1]) * 1e3 << " 微秒\n";
            }
        }

        device.getDevice().waitIdle();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] 异常：" << e.what() << "\n";
        return 1;
    }
    std::cout << g_checks << " 项检查，" << g_failures << " 项失败\n";
    return g_failures == 0 ? 0 : 1;
}
