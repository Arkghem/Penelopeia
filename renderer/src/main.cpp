// Penelopeia 渲染器的入口：装配和主循环。
//
// 这个文件只管把各部分按生存期排好、把每一拍的事按顺序做掉。顺序是：窗口、实例、surface、
// 设备、交换链、帧资源、GPU 资源、HUD，析构时反过来，所以后面的必须声明在后面的。
//
// 渲染器的代码先包含 vulkan.hpp，再包含 o-5M 的头文件，vk:: 结构体一律用构造函数和 setter，
// 不用指定初始化器。o-5M 自己的 .cpp 有的会在包含之前定义 VULKAN_HPP_NO_STRUCT_CONSTRUCTORS，
// 那是它的写法，渲染器这边保持一种。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Args.h"
#include "Clock.h"
#include "Platform/O5MWindow.h"
#include "RHI/O5MInstance.h"
#include "RHI/O5MPipeline.h"
#include "RHI/O5MSwapchain.h"
#include "RenderGraph/O5MRendergraph.h"
#include "platform/WindowVisibility.h"

namespace {

// 同时在飞的帧数。录第 N 帧之前先等第 N−2 帧的 fence。
constexpr uint32_t kFramesInFlight = 2;
// 窗口被挡住、没有垂直同步可等的时候，主循环按这个节拍走。
constexpr int64_t kTickNs = kNsPerSecond / 60;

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

// 最近秩法的分位数，p 在 0 到 100 之间。values 要先排好序。
double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const size_t rank = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(sorted.size())));
    return sorted[std::min(rank, sorted.size()) - 1];
}

int run(const Args& args) {
    O5MWindow window("Penelopeia", args.windowWidth, args.windowHeight);

    O5MInstance instance(O5MInstanceSpec{
        .applicationName = "Penelopeia",
        .extensions = O5MWindow::getRequiredInstanceExtensions(),
        .enableValidation = args.validate,
    });
    vk::raii::SurfaceKHR surface = window.createSurface(instance.getInstance());
    O5MDevice device = instance.createDevice(surface);
    printf("设备：%s\n", device.getPhysicalDevice().getProperties().deviceName.data());

    const auto [fbWidth, fbHeight] = window.getFramebufferSize();
    O5MSwapchain swapchain(device, surface, vk::Extent2D{ fbWidth, fbHeight });
    printf("交换链：%u x %u，%u 张图，%s\n", swapchain.getExtent().width, swapchain.getExtent().height,
           swapchain.getImageCount(), vk::to_string(swapchain.getFormat()).c_str());

    vk::raii::CommandPool commandPool(device.getDevice(),
        vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                  device.getQueueFamilyIndex()));
    std::vector<FrameSync> frames;
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        frames.push_back(makeFrameSync(device.getDevice(), commandPool));
    }
    // 呈现要等的信号量，每张交换链图像一个。只增不减：重建交换链以后接着用，
    // 不去销毁可能还有呈现操作在等的信号量。
    std::vector<vk::raii::Semaphore> renderFinished;
    const auto ensureRenderFinished = [&]() {
        while (renderFinished.size() < swapchain.getImageCount()) {
            renderFinished.emplace_back(device.getDevice(), vk::SemaphoreCreateInfo());
        }
    };
    ensureRenderFinished();

    std::vector<double> frameMs;        // 相邻两帧提交之间的间隔，只在两帧都出了的时候记
    uint64_t presented = 0;
    uint64_t hiddenTicks = 0;
    bool rebuildRequested = false;
    bool previousPresented = false;
    int64_t previousPresentNs = 0;
    int64_t nextHiddenTickNs = 0;
    int64_t startNs = nowNs();
    while (!window.shouldClose()) {
        window.pollEvents();
        const int64_t now = nowNs();
        if (args.durationSeconds > 0.0 &&
            now - startNs >= static_cast<int64_t>(args.durationSeconds * static_cast<double>(kNsPerSecond))) {
            break;
        }

        if (window.takeResizeFlag()) {
            rebuildRequested = true;
        }
        if (rebuildRequested) {
            const auto [width, height] = window.getFramebufferSize();
            if (width > 0 && height > 0) {
                swapchain.rebuild(vk::Extent2D{ width, height });
                ensureRenderFinished();
                rebuildRequested = false;
            }
        }

        // 窗口被完全挡住时不出帧，原因见 platform/WindowVisibility.h。节拍照常走，
        // 以后的节奏控制和输入都挂在这个节拍上；等它重新露出来再接着出帧。
        if (!windowHasVisiblePart(window.getNativeWindow()) ||
            swapchain.getExtent().width == 0 || swapchain.getExtent().height == 0) {
            ++hiddenTicks;
            previousPresented = false;
            nextHiddenTickNs = std::max(nextHiddenTickNs + kTickNs, now);
            std::this_thread::sleep_until(std::chrono::steady_clock::time_point(
                std::chrono::nanoseconds(nextHiddenTickNs)));
            continue;
        }

        FrameSync& frame = frames[presented % kFramesInFlight];
        if (device.getDevice().waitForFences(*frame.fence, vk::True, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("等 fence 失败");
        }
        device.getDevice().resetFences(*frame.fence);

        const O5MSwapchain::AcquireResult acquired = swapchain.acquire(frame.imageAvailable);
        if (acquired.needsRebuild) {
            // 子最优时图像已经拿到，imageAvailable 已经发了信号；过时时什么都没拿到。两种情况
            // 都走重建。重建之后换掉这个信号量，免得下一次获取对已经发过信号的信号量再发一次。
            rebuildRequested = true;
            const auto [width, height] = window.getFramebufferSize();
            if (width > 0 && height > 0) {
                swapchain.rebuild(vk::Extent2D{ width, height });
                ensureRenderFinished();
                rebuildRequested = false;
            }
            frame.imageAvailable = vk::raii::Semaphore(device.getDevice(), vk::SemaphoreCreateInfo());
            previousPresented = false;
            continue;
        }

        const int64_t submitNs = nowNs();
        if (previousPresented) {
            frameMs.push_back(static_cast<double>(submitNs - previousPresentNs) / kNsPerMs);
        }
        previousPresentNs = submitNs;
        previousPresented = true;

        frame.command.reset();
        {
            O5MRendergraph graph(device);
            std::string backbufferName = "backbuffer";
            ResourceInfo backbufferInfo(backbufferName, swapchain.getExtent(), swapchain.getFormat(),
                                        ResourceSource::Imported);
            graph.importTexture(backbufferName, swapchain.getImages()[acquired.imageIndex],
                               *swapchain.getViews()[acquired.imageIndex], swapchain.getFormat(),
                               swapchain.getExtent(), vk::ImageUsageFlagBits::eColorAttachment,
                               vk::ImageLayout::eUndefined);
            graph.markOutput(backbufferInfo.handle);
            graph.addGraphicPass("composite",
                [&backbufferInfo](O5MPassBuilder& b) { b.write(backbufferInfo, TexWrite::Present); },
                [&backbufferInfo, clear = vk::ClearColorValue(0.02f, 0.02f, 0.03f, 1.0f),
                 extent = swapchain.getExtent()](O5MRenderContext& ctx, vk::raii::CommandBuffer& cmd) {
                    O5MPipeline::begin(cmd, O5MBeginInfo{
                        .colorViews = { ctx.getImageView(backbufferInfo.handle) },
                        .extent = extent,
                        .colorClear = clear,
                    });
                    O5MPipeline::end(cmd);
                });
            graph.compile();
            // 每帧新建的图只执行一次，所以按第 0 帧的屏障来：它们从导入时声明的布局出发。
            graph.execute(frame.command, *device.getQueue(), &frame.fence, 0,
                          &frame.imageAvailable, &renderFinished[acquired.imageIndex]);
        }
        if (!swapchain.present(*device.getQueue(), acquired.imageIndex,
                               renderFinished[acquired.imageIndex])) {
            rebuildRequested = true;
        }
        ++presented;
    }

    device.getDevice().waitIdle();

    std::sort(frameMs.begin(), frameMs.end());
    const double seconds = static_cast<double>(nowNs() - startNs) / kNsPerSecond;
    printf("%llu 帧，%.1f 秒，平均 %.1f 帧/秒；帧间隔 p50 %.2f 毫秒，p95 %.2f，p99 %.2f；"
           "窗口被挡住 %llu 拍\n",
           static_cast<unsigned long long>(presented), seconds,
           seconds > 0 ? static_cast<double>(presented) / seconds : 0.0,
           percentile(frameMs, 50), percentile(frameMs, 95), percentile(frameMs, 99),
           static_cast<unsigned long long>(hiddenTicks));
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
