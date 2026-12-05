// The Vulkan instance (Instance.hpp).
//
// Vulkan 1.3 RHI / core component.hpp.

#include "wxl/vulkan/render/rhi/Instance.hpp"

#include <format>
#include <string>
#include <vector>
#include "Internal/Features.hpp"

namespace wxl::vulkan::render::rhi {

    namespace {
        std::vector<std::string> InstanceExtensions() {
            uint32_t count = 0;
            vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> properties(count);
            vkEnumerateInstanceExtensionProperties(nullptr, &count, properties.data());
            std::vector<std::string> names;

            for (const VkExtensionProperties& property : properties) {
                names.emplace_back(property.extensionName);
            }

            return names;
        }

        bool HasLayer(const char* name) {
            uint32_t count = 0;
            vkEnumerateInstanceLayerProperties(&count, nullptr);
            std::vector<VkLayerProperties> layers(count);
            vkEnumerateInstanceLayerProperties(&count, layers.data());

            for (const VkLayerProperties& layer : layers) {
                if (std::string_view(layer.layerName) == name) {
                    return true;
                }
            }

            return false;
        }

        VKAPI_ATTR VkBool32 VKAPI_CALL OnValidation(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                                    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
            const auto* messenger = static_cast<const ValidationSink*>(user);
            const LogLevel level = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? LogLevel::Error : LogLevel::Warning;
            messenger->count->fetch_add(1, std::memory_order_relaxed);
            messenger->log.Write(level, std::format("render: validation: {}", data && data->pMessage ? data->pMessage : "?"));
            return VK_FALSE;
        }
    }

    std::string VersionString(uint32_t version) {
        return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version), VK_API_VERSION_PATCH(version));
    }

    std::string ResultString(VkResult result) {
        switch (result) {
            case VK_SUCCESS:
                return "VK_SUCCESS";
            case VK_ERROR_OUT_OF_HOST_MEMORY:
                return "VK_ERROR_OUT_OF_HOST_MEMORY";
            case VK_ERROR_OUT_OF_DEVICE_MEMORY:
                return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
            case VK_ERROR_INITIALIZATION_FAILED:
                return "VK_ERROR_INITIALIZATION_FAILED";
            case VK_ERROR_DEVICE_LOST:
                return "VK_ERROR_DEVICE_LOST";
            case VK_ERROR_LAYER_NOT_PRESENT:
                return "VK_ERROR_LAYER_NOT_PRESENT";
            case VK_ERROR_EXTENSION_NOT_PRESENT:
                return "VK_ERROR_EXTENSION_NOT_PRESENT";
            case VK_ERROR_FEATURE_NOT_PRESENT:
                return "VK_ERROR_FEATURE_NOT_PRESENT";
            case VK_ERROR_INCOMPATIBLE_DRIVER:
                return "VK_ERROR_INCOMPATIBLE_DRIVER";
            case VK_ERROR_TOO_MANY_OBJECTS:
                return "VK_ERROR_TOO_MANY_OBJECTS";
            case VK_ERROR_INVALID_EXTERNAL_HANDLE:
                return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
            case VK_TIMEOUT:
                return "VK_TIMEOUT";
            case VK_NOT_READY:
                return "VK_NOT_READY";
            default:
                return std::format("VkResult {}", static_cast<int32_t>(result));
        }
    }

    Result<std::unique_ptr<Instance>> Instance::Create(const InstanceDesc& desc) {
        if (volkInitialize() != VK_SUCCESS) {
            return Error { "no Vulkan loader on this machine (vulkan-1.dll is missing)", VK_ERROR_INITIALIZATION_FAILED };
        }

        std::unique_ptr<Instance> instance(new Instance());
        instance->m_log = desc.log;
        instance->m_loaderVersion = volkGetInstanceVersion();

        if (instance->m_loaderVersion < kFloorApiVersion) {
            return Error { std::format("the Vulkan loader is {}, the renderer needs 1.3", VersionString(instance->m_loaderVersion)),
                           VK_ERROR_INCOMPATIBLE_DRIVER };
        }

        const std::vector<std::string> available = InstanceExtensions();
        std::vector<const char*> extensions;
        std::vector<const char*> layers;
        const bool validation = desc.validation && HasLayer("VK_LAYER_KHRONOS_validation") &&
                                detail::HasExtension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        if (desc.validation && !validation) {
            desc.log.Warning("render: validation asked, but VK_LAYER_KHRONOS_validation is not installed: running without it");
        }

        if (validation) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        VkApplicationInfo application = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
        application.pApplicationName = desc.application;
        application.applicationVersion = desc.applicationVersion;
        application.pEngineName = "wxl-host";
        application.apiVersion = kFloorApiVersion;

        VkInstanceCreateInfo info = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        info.pApplicationInfo = &application;
        info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();
        info.enabledLayerCount = static_cast<uint32_t>(layers.size());
        info.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

        const VkResult result = vkCreateInstance(&info, nullptr, &instance->m_instance);

        if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
            return Error { "no GPU: the Vulkan loader finds no driver (vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER)", result };
        }

        if (result != VK_SUCCESS) {
            return Error { std::format("vkCreateInstance failed: {}", ResultString(result)), result };
        }

        volkLoadInstanceOnly(instance->m_instance);

        if (validation) {
            instance->m_messengerUser.log = instance->m_log;
            instance->m_messengerUser.count = &instance->m_validationMessages;
            VkDebugUtilsMessengerCreateInfoEXT messenger = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
            messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            messenger.pfnUserCallback = OnValidation;
            messenger.pUserData = &instance->m_messengerUser;
            vkCreateDebugUtilsMessengerEXT(instance->m_instance, &messenger, nullptr, &instance->m_messenger);
        }

        desc.log.Info("render: instance, loader {}, validation {}", VersionString(instance->m_loaderVersion), instance->m_messenger ? "on" : "off");
        return instance;
    }

    Instance::~Instance() {
        if (m_messenger) {
            vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
        }

        if (m_instance) {
            vkDestroyInstance(m_instance, nullptr);
        }
    }

    const std::vector<AdapterInfo>& Instance::Adapters() {
        if (!m_enumerated) {
            m_enumerated = true;
            m_adapters = EnumerateAdapters(m_instance);

            for (const AdapterInfo& adapter : m_adapters) {
                m_log.Write(adapter.floorMet ? LogLevel::Info : LogLevel::Warning, DescribeAdapter(adapter));
            }
        }

        return m_adapters;
    }

} // namespace wxl::vulkan::render::rhi
