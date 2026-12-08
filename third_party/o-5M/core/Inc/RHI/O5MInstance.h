#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include "RHI/O5MDevice.h"

struct O5MInstanceSpec {
    std::string applicationName = "o5m";
    uint32_t apiVersion = VK_API_VERSION_1_3;
    // What the caller needs on top of the essentials, e.g. O5MWindow::getRequiredInstanceExtensions().
    std::vector<const char*> extensions;
    // VK_LAYER_KHRONOS_validation with synchronisation validation. Throws when the layer is not
    // installed: an explicit request is not degraded silently.
    bool enableValidation = false;
};

struct O5MDeviceSpec {
    // What the caller needs on top of the essentials. A name the device does not have throws.
    std::vector<const char*> extensions;
};

// The instance, the choice of the physical device, and the logical device with its queue.
// Surface, swapchain and command pools stay where they were.
//
// Lifetime: declare the O5MInstance before the O5MDevice, the O5MSwapchain and everything else
// made through it, so that it is destroyed last.
class O5MInstance {
public:
    O5MInstance(const O5MInstanceSpec& spec = {});
    O5MInstance(const O5MInstance&) = delete;
    O5MInstance& operator=(const O5MInstance&) = delete;

    vk::raii::Instance& getInstance(void) { return m_instance; }

    // The first physical device with a graphics queue family; with a surface, one whose family
    // can also present to it. One queue of that family, index 0.
    O5MDevice createDevice(const O5MDeviceSpec& spec = {}) const;
    O5MDevice createDevice(const vk::raii::SurfaceKHR& surface,
                           const O5MDeviceSpec& spec = {}) const;
private:
    O5MDevice createDevice(const vk::raii::SurfaceKHR* surface,
                           const O5MDeviceSpec& spec) const;

    vk::raii::Context m_context;          // outlives the instance and everything made through it
    vk::raii::Instance m_instance = nullptr;
};
