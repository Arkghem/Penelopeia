#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS

#include "RHI/O5MInstance.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace {

bool lists(const std::vector<vk::ExtensionProperties>& extensions, const char* name) {
    return std::ranges::any_of(extensions, [name](const vk::ExtensionProperties& extension) {
        return std::string_view(extension.extensionName) == name;
    });
}

// The SDK header does not define VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME
constexpr const char* kPortabilitySubset = "VK_KHR_portability_subset";
constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr const char* kValidationFeatures = "VK_EXT_validation_features";

} // namespace

O5MInstance::O5MInstance(const O5MInstanceSpec& spec) {
    std::vector<const char*> extensions = spec.extensions;
    std::vector<const char*> layers;

    vk::ApplicationInfo appInfo{
        .pApplicationName = spec.applicationName.c_str(),
        .applicationVersion = 1,
        .pEngineName = "o5m",
        .engineVersion = 1,
        .apiVersion = spec.apiVersion
    };
    vk::InstanceCreateInfo instanceInfo;
    instanceInfo.setPApplicationInfo(&appInfo);

    // MoltenVK lists its devices only when they are enumerated as portability devices. Other
    // drivers do not offer this extension, so it is asked for only when the loader has it.
    const std::vector<vk::ExtensionProperties> instanceExtensions =
        m_context.enumerateInstanceExtensionProperties();
    if (lists(instanceExtensions, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instanceInfo.setFlags(vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR);
    }

    vk::ValidationFeaturesEXT validationFeatures;
    const vk::ValidationFeatureEnableEXT syncValidation =
        vk::ValidationFeatureEnableEXT::eSynchronizationValidation;
    if (spec.enableValidation) {
        const std::vector<vk::LayerProperties> layersAvailable =
            m_context.enumerateInstanceLayerProperties();
        const bool haveLayer = std::ranges::any_of(layersAvailable, [](const vk::LayerProperties& layer) {
            return std::string_view(layer.layerName) == kValidationLayer;
        });
        if (!haveLayer) {
            throw std::runtime_error("O5MInstance: validation was requested, but "
                                     "VK_LAYER_KHRONOS_validation is not installed");
        }
        layers.push_back(kValidationLayer);
        extensions.push_back(kValidationFeatures);
        validationFeatures.setEnabledValidationFeatures(syncValidation);
        instanceInfo.setPNext(&validationFeatures);
    }

    instanceInfo.setPEnabledLayerNames(layers)
                .setPEnabledExtensionNames(extensions);

    m_instance = vk::raii::Instance(m_context, instanceInfo);
}

O5MDevice O5MInstance::createDevice(const O5MDeviceSpec& spec) const {
    return createDevice(static_cast<const vk::raii::SurfaceKHR*>(nullptr), spec);
}

O5MDevice O5MInstance::createDevice(const vk::raii::SurfaceKHR& surface,
                                    const O5MDeviceSpec& spec) const {
    return createDevice(&surface, spec);
}

O5MDevice O5MInstance::createDevice(const vk::raii::SurfaceKHR* surface,
                                    const O5MDeviceSpec& spec) const {
    vk::raii::PhysicalDevices physicalDevices(m_instance);
    for (const vk::raii::PhysicalDevice& physicalDevice : physicalDevices) {
        const std::vector<vk::QueueFamilyProperties> families = physicalDevice.getQueueFamilyProperties();
        for (uint32_t family = 0; family < families.size(); ++family) {
            const bool graphics = (families[family].queueFlags & vk::QueueFlagBits::eGraphics)
                                  != vk::QueueFlagBits{};
            const bool presents = surface == nullptr ||
                                  physicalDevice.getSurfaceSupportKHR(family, **surface) == vk::True;
            if (!graphics || !presents) {
                continue;
            }

            const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
            const std::vector<vk::ExtensionProperties> available =
                physicalDevice.enumerateDeviceExtensionProperties();

            std::vector<const char*> extensions;
            // O5MPipeline::begin() records dynamic rendering: core from 1.3, the extension before
            if (properties.apiVersion < VK_API_VERSION_1_3) {
                extensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
            }
            if (surface != nullptr) {
                extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            }
            // MoltenVK has it and needs it; a conformant driver such as KosmicKrisp does not
            if (lists(available, kPortabilitySubset)) {
                extensions.push_back(kPortabilitySubset);
            }
            for (const char* wanted : spec.extensions) {
                if (std::ranges::find(extensions, wanted) != extensions.end()) {
                    continue;
                }
                if (!lists(available, wanted)) {
                    throw std::runtime_error(std::string("O5MInstance::createDevice: device '")
                                             + properties.deviceName.data() + "' does not support extension "
                                             + wanted);
                }
                extensions.push_back(wanted);
            }

            float queuePriority = 1.0f;
            vk::DeviceQueueCreateInfo queueInfo{
                .queueFamilyIndex = family,
                .queueCount = 1,
                .pQueuePriorities = &queuePriority
            };
            vk::PhysicalDeviceDynamicRenderingFeatures dynamicRendering{ .dynamicRendering = true };
            vk::DeviceCreateInfo deviceInfo;
            deviceInfo.setQueueCreateInfos(queueInfo)
                      .setPEnabledExtensionNames(extensions)
                      .setPNext(&dynamicRendering);

            return O5MDevice(physicalDevice, vk::raii::Device(physicalDevice, deviceInfo),
                             family, extensions);
        }
    }

    throw std::runtime_error(surface != nullptr
        ? "O5MInstance::createDevice: no physical device with a graphics queue family that can present to the surface"
        : "O5MInstance::createDevice: no physical device with a graphics queue family");
}
