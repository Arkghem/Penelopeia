#include "render/GpuTimer.h"

#include <stdexcept>
#include <vector>

GpuTimer::Support GpuTimer::probe(const vk::raii::PhysicalDevice& physicalDevice, uint32_t queueFamily) {
    Support s;
    const vk::PhysicalDeviceLimits& limits = physicalDevice.getProperties().limits;
    s.supported = limits.timestampComputeAndGraphics != 0;
    s.periodNs = static_cast<double>(limits.timestampPeriod);
    // 有效位数在队列族的属性里，不在 limits 里
    const std::vector<vk::QueueFamilyProperties> families = physicalDevice.getQueueFamilyProperties();
    s.validBits = queueFamily < families.size() ? families[queueFamily].timestampValidBits : 0;
    return s;
}

std::optional<double> GpuTimer::Times::since(Mark earlier, Mark later) const {
    const std::optional<double>& from = ns[static_cast<size_t>(earlier)];
    const std::optional<double>& to = ns[static_cast<size_t>(later)];
    if (!from.has_value() || !to.has_value()) {
        return std::nullopt;
    }
    return (*to - *from) * 1e-6;
}

std::optional<double> GpuTimer::Times::uploadMs(void) const {
    return since(Mark::kFrameStart, Mark::kUploadEnd);
}

std::optional<double> GpuTimer::Times::warpMs(void) const {
    return ns[static_cast<size_t>(Mark::kUploadEnd)].has_value()
        ? since(Mark::kUploadEnd, Mark::kWarpEnd) : since(Mark::kFrameStart, Mark::kWarpEnd);
}

// 场景通道和合成通道前面最近的那个标记：重投影之后，没有就是上传之后，再没有就是帧的开头
GpuTimer::Mark GpuTimer::Times::afterWarp(void) const {
    Mark from = Mark::kFrameStart;
    if (ns[static_cast<size_t>(Mark::kUploadEnd)].has_value()) {
        from = Mark::kUploadEnd;
    }
    if (ns[static_cast<size_t>(Mark::kWarpEnd)].has_value()) {
        from = Mark::kWarpEnd;
    }
    return from;
}

std::optional<double> GpuTimer::Times::sceneMs(void) const {
    return since(afterWarp(), Mark::kSceneEnd);
}

std::optional<double> GpuTimer::Times::motionMs(void) const {
    return since(Mark::kSceneEnd, Mark::kMotionEnd);
}

std::optional<double> GpuTimer::Times::bloomMs(void) const {
    const Mark from = ns[static_cast<size_t>(Mark::kMotionEnd)].has_value() ? Mark::kMotionEnd : Mark::kSceneEnd;
    return since(from, Mark::kBloomEnd);
}

std::optional<double> GpuTimer::Times::compositeMs(void) const {
    // 合成从它前面最近的那个标记起算：泛光之后、模糊通道之后、场景通道之后，没有就是重投影之后、上传之后、帧的开头
    Mark from = afterWarp();
    if (ns[static_cast<size_t>(Mark::kSceneEnd)].has_value()) {
        from = Mark::kSceneEnd;
    }
    if (ns[static_cast<size_t>(Mark::kMotionEnd)].has_value()) {
        from = Mark::kMotionEnd;
    }
    if (ns[static_cast<size_t>(Mark::kBloomEnd)].has_value()) {
        from = Mark::kBloomEnd;
    }
    return since(from, Mark::kFrameEnd);
}

double GpuTimer::Times::frameMs(void) const {
    return since(Mark::kFrameStart, Mark::kFrameEnd).value_or(0.0);
}

GpuTimer::GpuTimer(const vk::raii::Device& device, const Support& support, uint32_t frameSlots)
    : m_support(support), m_frameSlots(std::max(1u, frameSlots)) {
    if (!support.supported) {
        throw std::invalid_argument("GpuTimer：这个运行时不支持时间戳查询");
    }
    if (support.validBits == 0 || support.validBits > 64 || !(support.periodNs > 0.0)) {
        throw std::invalid_argument("GpuTimer：时间戳的有效位数或周期不对");
    }
    m_validMask = support.validBits == 64 ? ~0ull : ((1ull << support.validBits) - 1ull);
    vk::QueryPoolCreateInfo info(vk::QueryPoolCreateFlags(), vk::QueryType::eTimestamp,
                                 m_frameSlots * kMarks);
    m_pool = vk::raii::QueryPool(device, info);
    m_pending.assign(m_frameSlots, false);
    m_written.assign(m_frameSlots, 0);
}

void GpuTimer::beginFrame(uint32_t frameSlot, vk::raii::CommandBuffer& command) {
    m_current = slotOf(frameSlot);
    m_pending[m_current] = true;
    m_written[m_current] = 0;
    command.resetQueryPool(*m_pool, m_current * kMarks, kMarks);
    mark(command, Mark::kFrameStart);
}

void GpuTimer::mark(vk::raii::CommandBuffer& command, Mark which) {
    command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, *m_pool,
                           m_current * kMarks + static_cast<uint32_t>(which));
    m_written[m_current] |= 1u << static_cast<uint32_t>(which);
}

std::optional<GpuTimer::Times> GpuTimer::readBack(uint32_t frameSlot) {
    const uint32_t slot = slotOf(frameSlot);
    if (!m_pending[slot]) {
        return std::nullopt;
    }
    std::array<uint64_t, kMarks> raw{};
    const uint32_t written = m_written[slot];
    for (uint32_t i = 0; i < kMarks; ++i) {
        if ((written & (1u << i)) == 0) {
            continue;
        }
        // 一个一个取：这一段里混着没写的查询时，MoltenVK 整次调用都返回 eNotReady
        // 用带 DataType 的模板重载（1.3.x 返回 pair、1.4.x 返回 ResultValue，结构化绑定两种都吃；
        // Result 直接返回的重载 1.3.x 没有）
        uint64_t value = 0;
        const auto [result, values] = m_pool.getResults<uint64_t>(slot * kMarks + i, 1, sizeof(value),
                                                                  sizeof(value), vk::QueryResultFlagBits::e64);
        if (result != vk::Result::eSuccess) {
            return std::nullopt;   // 还没完成：待取的标志留着
        }
        raw[i] = values.front();
    }
    m_pending[slot] = false;

    Times t;
    if ((written & (1u << static_cast<uint32_t>(Mark::kFrameStart))) == 0) {
        return t;
    }
    // 差值在掩码之后算，位数不满 64 时回绕也错不了
    const double base = static_cast<double>(raw[0] & m_validMask);
    for (uint32_t i = 0; i < kMarks; ++i) {
        if ((written & (1u << i)) != 0) {
            t.ns[i] = (static_cast<double>(raw[i] & m_validMask) - base) * m_support.periodNs;
        }
    }
    return t;
}
