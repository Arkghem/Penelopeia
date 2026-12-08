// instance_verify — O5MInstance：实例、物理设备的选择、逻辑设备和队列的建立。
// 离屏，不开窗口。它经 O5MInstance 建设备，设备扩展按设备支持的启用，所以 MoltenVK 和
// KosmicKrisp 上都能跑，这正是 O5MInstance 要解决的事。
//
// 检查：
//   1. 队列族是图形队列族
//   2. dynamic rendering 可用：设备的 API 版本不低于 1.3，或者启用了它的扩展
//   3. VK_KHR_portability_subset 启用与否，和物理设备是否列出它一致
//   4. 请求设备没有的扩展时抛异常，报错里带扩展名
//   5. 队列能提交，并用栅栏等到结束
//
// 退出码：0 = 全部通过；非 0 = 失败（失败项打印到 stderr，带行号）。

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "RHI/O5MInstance.h"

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

bool has(const std::vector<const char*>& names, std::string_view name) {
    return std::ranges::any_of(names, [name](const char* n) {
        return n != nullptr && std::string_view(n) == name;
    });
}

} // namespace

int main() {
    try {
        // ---- 1. instance, device, queue ----
        O5MInstance instance;
        std::cout << "[ok] instance created\n";

        O5MDevice device = instance.createDevice();
        const vk::raii::PhysicalDevice& physicalDevice = device.getPhysicalDevice();
        const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
        std::cout << "[ok] device: " << properties.deviceName << "\n";

        const std::vector<vk::QueueFamilyProperties> families = physicalDevice.getQueueFamilyProperties();
        const uint32_t family = device.getQueueFamilyIndex();
        const bool graphics = family < families.size() &&
            (families[family].queueFlags & vk::QueueFlagBits::eGraphics) == vk::QueueFlagBits::eGraphics;
        CHECK(graphics, "the queue family is a graphics family");

        // ---- 2. dynamic rendering ----
        const std::vector<const char*>& enabled = device.getEnabledExtensions();
        const bool core13 = properties.apiVersion >= VK_API_VERSION_1_3;
        CHECK(core13 || has(enabled, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME),
              "dynamic rendering is available: 1.3, or the extension is enabled");

        // ---- 3. portability subset ----
        const std::vector<vk::ExtensionProperties> available =
            physicalDevice.enumerateDeviceExtensionProperties();
        const bool deviceHasPortability = std::ranges::any_of(available, [](const vk::ExtensionProperties& e) {
            return std::string_view(e.extensionName) == "VK_KHR_portability_subset";
        });
        CHECK(has(enabled, "VK_KHR_portability_subset") == deviceHasPortability,
              "VK_KHR_portability_subset is enabled exactly when the device has it");
        std::cout << "[ok] VK_KHR_portability_subset "
                  << (deviceHasPortability ? "enabled" : "absent, not requested") << "\n";

        // ---- 4. an unsupported extension is reported ----
        bool threw = false;
        std::string what;
        try {
            instance.createDevice(O5MDeviceSpec{ .extensions = { "VK_KHR_does_not_exist" } });
        } catch (const std::exception& e) {
            threw = true;
            what = e.what();
        }
        CHECK(threw, "an unsupported device extension must throw");
        CHECK(what.find("VK_KHR_does_not_exist") != std::string::npos, "the error names the extension");
        std::cout << "[ok] unsupported extension reported: " << what << "\n";

        // ---- 5. the queue submits ----
        vk::raii::CommandPool commandPool(device.getDevice(),
            { vk::CommandPoolCreateFlagBits::eResetCommandBuffer, family });
        vk::raii::CommandBuffers commandBuffers(
            device.getDevice(), { *commandPool, vk::CommandBufferLevel::ePrimary, 1 });

        commandBuffers[0].begin({});
        commandBuffers[0].end();

        vk::raii::Fence fence(device.getDevice(), vk::FenceCreateInfo());
        vk::SubmitInfo submitInfo;
        submitInfo.setCommandBuffers(*commandBuffers[0]);
        device.getQueue().submit(submitInfo, *fence);
        const vk::Result waited = device.getDevice().waitForFences(
            *fence, true, std::numeric_limits<uint64_t>::max());
        CHECK(waited == vk::Result::eSuccess, "an empty submit completes and the fence is signalled");
        std::cout << "[ok] empty submit + fence\n";

        if (g_failures == 0) {
            std::cout << "[PASS] instance_verify: " << g_checks << " checks\n";
            return 0;
        }
        std::cerr << "[FAIL] " << g_failures << "/" << g_checks << " checks failed\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] unexpected exception: " << e.what() << "\n";
        return 1;
    }
}
