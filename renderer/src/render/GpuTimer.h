#pragma once

// GPU 时间戳：在每一拍的命令缓冲里打几个标记，取回每一段在 GPU 上花了多久。
//
// 标记一律用 eAllCommands：它之前的命令全部做完时写下。相邻两个标记之差就是中间那一段的时间，
// 所以“帧”是 GPU 花在这一拍命令上的时间，不含等垂直同步、呈现和交换链图像，也和 CPU 侧的
// 帧间隔（约 16.7 毫秒）不是一回事。
//
// 标记只打在通道的边界上，也就是任何 rendering 之外。dynamic rendering 里面的标记分不开两次绘制：
// 2026-12-09 在 MoltenVK 1.4.1 上实测，叠层多画 7 次全屏三角形，多出的时间全落在那个标记之前，
// 标记之后的一段始终约 1.5 微秒，也就是它到渲染实例结束才取样（gpu_timer_test 的第 4 项）。
// 要分开同一个渲染实例里的两次绘制，只能拆成两个通道，TBDR 上要多一次 tile 的存和读，不划算。
//
// 代价（同一台 Apple M5、MoltenVK 1.4.1，gpu_timer_test 的第 6 项，日志在
// data/metrics/2026-12-09_A9_gpu_timestamps/）：命令缓冲开头的 kFrameStart 和末尾的 kFrameEnd
// 两个合起来让 GPU 每拍多花十几到四十微秒（这一项噪声大，测不准），CPU 每拍多花 5 到 10 微秒。
// 上传之后的 kUploadEnd 落在还开着的拷贝编码器里，不花时间。所以通道边界上的标记只加在真要量的
// 地方，比标记自己还小的段量了也不作数。
// 时间戳看到的也只是两个标记之间的部分：连着提交、GPU 满载时不打点的一拍是 55 到 103 微秒，
// 时间戳报 34 到 50。GPU 的时间还随状态变（时钟、别的程序在用）：60 Hz 下一拍只有零点几毫秒的活时，
// 同样的活在不同次运行里是 0.10 到 2.6 毫秒。不同次运行之间的数不能直接比。
//
// 查询按帧槽分开，同时在飞的帧各有自己的查询范围；重置和写入都录在命令缓冲里。调用方等过这一槽
// 的 fence 之后再 readBack，这时查询一定已经完成，不用等。录一个槽之前要先把它上一回的结果取走。
//
// 运行时不支持时间戳查询时（probe 的 supported 为假）不要构造它。2026-12-09 实测：MoltenVK 1.4.1
// 支持；KosmicKrisp（Mesa 26.2.0-devel）的 timestampComputeAndGraphics 是假，量不了。

#include <array>
#include <cstdint>
#include <optional>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

class GpuTimer {
public:
    // 标记的位置。值就是查询在这一帧里的序号，先后和命令缓冲里的顺序一致。
    // 加一个渲染通道时在这里加一个标记，排在它后面执行的那些依次后移。
    enum class Mark : uint32_t {
        kFrameStart = 0,    // 这一拍的第一个标记
        kUploadEnd,         // 神经帧从上传缓冲搬进纹理之后；这一拍不上传时没有
        kWarpEnd,           // 重投影通道的末尾；这一拍不重投影时没有
        kSceneEnd,          // 场景通道的末尾（背景和无人机画进场景图，C18）；不开无人机时没有
        kMotionEnd,         // 动态模糊通道的末尾（C20 的后半）；不开时没有
        kBloomEnd,          // 泛光最后一个升采样通道的末尾（C20）；不开后处理时没有
        kCompositeEnd,      // 只给测试用：合成通道里的标记，在 rendering 里面，见文件开头
        kFrameEnd,          // 最后一个标记
        kCount,
    };
    static constexpr uint32_t kMarks = static_cast<uint32_t>(Mark::kCount);

    struct Support {
        bool supported = false;     // limits.timestampComputeAndGraphics
        double periodNs = 0.0;      // 一个计数是多少纳秒
        uint32_t validBits = 0;     // 这个队列族的 timestampValidBits
    };
    static Support probe(const vk::raii::PhysicalDevice& physicalDevice, uint32_t queueFamily);

    // 一拍里各个标记写下的时刻，单位纳秒，相对这一拍的 kFrameStart。没写的标记是空的。
    struct Times {
        std::array<std::optional<double>, kMarks> ns{};

        std::optional<double> since(Mark earlier, Mark later) const;   // 两个标记之间，毫秒；有一个没写就是空
        std::optional<double> uploadMs(void) const;      // kFrameStart 到 kUploadEnd
        std::optional<double> warpMs(void) const;        // 上传之后（这一拍不上传就是 kFrameStart）到 kWarpEnd；不重投影的拍是空
        std::optional<double> sceneMs(void) const;       // 重投影之后（没有就是上传之后，再没有就是 kFrameStart）到 kSceneEnd；没有场景通道的拍是空
        std::optional<double> motionMs(void) const;      // 场景通道之后到模糊通道的末尾（C20 的后半）；不开动态模糊的拍是空
        std::optional<double> bloomMs(void) const;       // 模糊通道之后（没有就是场景通道之后）到最后一个升采样通道的末尾（C20）；不开后处理的拍是空
        std::optional<double> compositeMs(void) const;   // 场景通道之后（没有就是重投影之后、上传之后、帧的开头；开着动态模糊是 kMotionEnd 之后，开着后处理是 kBloomEnd 之后）到 kFrameEnd
        double frameMs(void) const;                      // kFrameStart 到 kFrameEnd
    private:
        Mark afterWarp(void) const;          // 场景和合成前面最近的那个标记
    };

    GpuTimer(const vk::raii::Device& device, const Support& support, uint32_t frameSlots);

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    // 录制：这一帧的第一个通道的第一条命令，要在任何 rendering 之外。重置这一槽的查询，写下 kFrameStart。
    void beginFrame(uint32_t frameSlot, vk::raii::CommandBuffer& command);

    // 录制：在当前位置写一个标记。要先用同一个槽 beginFrame 过。
    void mark(vk::raii::CommandBuffer& command, Mark which);

    // 等过这一槽的 fence 之后取这一帧的标记。这一槽没有待取的结果，或者查询还没完成时返回空；
    // 没完成的话待取的标志留着，下一次再问。
    std::optional<Times> readBack(uint32_t frameSlot);

    const Support& support(void) const { return m_support; }

private:
    uint32_t slotOf(uint32_t frameSlot) const { return frameSlot % m_frameSlots; }

    Support m_support;
    uint32_t m_frameSlots = 1;
    uint64_t m_validMask = 0;                 // 取到的计数先和它按位与，再去掉位数的限制
    vk::raii::QueryPool m_pool = nullptr;
    uint32_t m_current = 0;                   // 最近 beginFrame 的槽
    std::vector<bool> m_pending;              // 这一槽录了标记、还没取走
    std::vector<uint32_t> m_written;          // 这一槽写了哪些标记，按 Mark 的位
};
