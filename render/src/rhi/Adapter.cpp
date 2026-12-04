// The adapters, the floor and the choice (Adapter.hpp).
//
// Vulkan 1.3 RHI / core component.hpp.

#include "wxl/vulkan/render/rhi/Adapter.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include "Internal/Features.hpp"

namespace wxl::vulkan::render::rhi {

    namespace {
        using detail::HasExtension;

        std::vector<std::string> DeviceExtensions(VkPhysicalDevice device) {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> properties(count);
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, properties.data());
            std::vector<std::string> names;
            names.reserve(count);

            for (const VkExtensionProperties& property : properties) {
                names.emplace_back(property.extensionName);
            }

            return names;
        }

        void Memory(VkPhysicalDevice device, AdapterInfo& info) {
            VkPhysicalDeviceMemoryProperties memory;
            vkGetPhysicalDeviceMemoryProperties(device, &memory);

            for (uint32_t heap = 0; heap < memory.memoryHeapCount; heap++) {
                const VkMemoryHeap& h = memory.memoryHeaps[heap];

                if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    info.deviceLocalBytes = std::max<uint64_t>(info.deviceLocalBytes, h.size);
                } else {
                    info.systemBytes = std::max<uint64_t>(info.systemBytes, h.size);
                }
            }

            constexpr VkMemoryPropertyFlags kBar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

            for (uint32_t type = 0; type < memory.memoryTypeCount; type++) {
                if ((memory.memoryTypes[type].propertyFlags & kBar) == kBar) {
                    const VkMemoryHeap& h = memory.memoryHeaps[memory.memoryTypes[type].heapIndex];
                    info.hostVisibleLocalBytes = std::max<uint64_t>(info.hostVisibleLocalBytes, h.size);
                }
            }
        }

        void Queues(VkPhysicalDevice device, AdapterInfo& info) {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

            for (uint32_t family = 0; family < count; family++) {
                const VkQueueFlags flags = families[family].queueFlags;
                const bool draws = (flags & VK_QUEUE_GRAPHICS_BIT) && (flags & VK_QUEUE_COMPUTE_BIT);

                // The host draws off screen: no presentation support is asked of the queue.
                if (draws && info.graphicsFamily == kNoQueueFamily) {
                    info.graphicsFamily = family;
                }

                const bool dma = (flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT));

                if (dma && info.transferFamily == kNoQueueFamily) {
                    info.transferFamily = family;
                }
            }
        }

        AdapterInfo Inspect(VkPhysicalDevice device, uint32_t index) {
            AdapterInfo info;
            info.index = index;
            info.handle = device;
            info.extensions = DeviceExtensions(device);

            VkPhysicalDeviceProperties basic;
            vkGetPhysicalDeviceProperties(device, &basic);
            VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
            VkPhysicalDeviceIDProperties id = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
            VkPhysicalDeviceVulkan12Properties v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT host = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT };
            const bool hasHost = HasExtension(info.extensions, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);

            if (basic.apiVersion >= VK_API_VERSION_1_1) {
                void** next = &properties.pNext;
                *next = &id;
                next = &id.pNext;

                if (basic.apiVersion >= VK_API_VERSION_1_2) {
                    *next = &v12;
                    next = &v12.pNext;
                }

                if (hasHost) {
                    *next = &host;
                }

                vkGetPhysicalDeviceProperties2(device, &properties);

                if (basic.apiVersion >= VK_API_VERSION_1_2) {
                    info.driverName = v12.driverName;
                    info.driverInfo = v12.driverInfo;
                }

                if (id.deviceLUIDValid) {
                    uint32_t low = 0;
                    int32_t high = 0;
                    std::memcpy(&low, id.deviceLUID, sizeof(low));
                    std::memcpy(&high, id.deviceLUID + sizeof(low), sizeof(high));
                    info.luid = (static_cast<uint64_t>(static_cast<uint32_t>(high)) << 32) | low;
                }
            } else {
                properties.properties = basic;
            }

            info.name = properties.properties.deviceName;
            info.vendorId = properties.properties.vendorID;
            info.deviceId = properties.properties.deviceID;
            info.type = properties.properties.deviceType;
            info.apiVersion = properties.properties.apiVersion;
            Memory(device, info);
            Queues(device, info);

            if (info.apiVersion < kFloorApiVersion) {
                info.missing.push_back(std::format("Vulkan 1.3 (the driver offers {})", VersionString(info.apiVersion)));
            }

            for (const char* required : detail::FloorExtensions()) {
                if (!HasExtension(info.extensions, required)) {
                    info.missing.emplace_back(required);
                }
            }

            if (info.graphicsFamily == kNoQueueFamily) {
                info.missing.emplace_back("a queue that draws and computes");
            }

            OptionalCaps& caps = info.caps;
            caps.win32KeyedMutex = HasExtension(info.extensions, VK_KHR_WIN32_KEYED_MUTEX_EXTENSION_NAME);
            caps.externalMemoryHost = hasHost && host.minImportedHostPointerAlignment != 0;
            info.hostPointerAlignment = caps.externalMemoryHost ? host.minImportedHostPointerAlignment : 0;
            caps.memoryBudget = HasExtension(info.extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            caps.pushDescriptor = HasExtension(info.extensions, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
            caps.calibratedTimestamps = HasExtension(info.extensions, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) ||
                                        HasExtension(info.extensions, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
            caps.bufferMarker = HasExtension(info.extensions, VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
            caps.diagnosticCheckpoints = HasExtension(info.extensions, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);

            detail::ChainExtensions present;
            present.graphicsPipelineLibrary = HasExtension(info.extensions, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) &&
                                              HasExtension(info.extensions, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
            present.extendedDynamicState3 = HasExtension(info.extensions, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
            present.deviceFault = HasExtension(info.extensions, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
            present.diagnosticsConfig = HasExtension(info.extensions, VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME);

            if (info.apiVersion >= kFloorApiVersion) {
                detail::FeatureChain supported;
                vkGetPhysicalDeviceFeatures2(device, supported.Link(present));

                for (const detail::FloorFeature& feature : detail::FloorFeatures()) {
                    if (!feature.test(supported)) {
                        info.missing.emplace_back(feature.name);
                    }
                }

                caps.graphicsPipelineLibrary = present.graphicsPipelineLibrary && supported.gpl.graphicsPipelineLibrary;
                caps.extendedDynamicState3 = present.extendedDynamicState3;
                caps.deviceFault = present.deviceFault && supported.fault.deviceFault;
                caps.deviceFaultVendorBinary = caps.deviceFault && supported.fault.deviceFaultVendorBinary;
                caps.diagnosticsConfig = present.diagnosticsConfig && supported.diagnostics.diagnosticsConfig;
                caps.samplerAnisotropy = supported.core.features.samplerAnisotropy;
                caps.depthBiasClamp = supported.core.features.depthBiasClamp;
                caps.fillModeNonSolid = supported.core.features.fillModeNonSolid;
                caps.shaderClipDistance = supported.core.features.shaderClipDistance;
                caps.occlusionQueryPrecise = supported.core.features.occlusionQueryPrecise;
                caps.independentBlend = supported.core.features.independentBlend;
                caps.largePoints = supported.core.features.largePoints;
                caps.multiDrawIndirect = supported.core.features.multiDrawIndirect;
            }

            info.floorMet = info.missing.empty();
            return info;
        }

        int32_t TypeRank(VkPhysicalDeviceType type) {
            switch (type) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                    return 3;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                    return 2;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                    return 1;
                default:
                    return 0;
            }
        }

        std::string Mib(uint64_t bytes) {
            return std::format("{} MiB", bytes >> 20);
        }
    }

    const char* AdapterTypeName(VkPhysicalDeviceType type) {
        switch (type) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                return "discrete";
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                return "integrated";
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                return "virtual";
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
                return "cpu";
            default:
                return "other";
        }
    }

    std::string LuidString(uint64_t luid) {
        return std::format("{:08x}:{:08x}", static_cast<uint32_t>(luid >> 32), static_cast<uint32_t>(luid));
    }

    std::vector<AdapterInfo> EnumerateAdapters(VkInstance instance) {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(instance, &count, devices.data());
        std::vector<AdapterInfo> adapters;
        adapters.reserve(count);

        for (uint32_t i = 0; i < count; i++) {
            adapters.push_back(Inspect(devices[i], i));
        }

        return adapters;
    }

    uint32_t ChooseAdapter(const std::vector<AdapterInfo>& adapters, int32_t forced, std::string& why) {
        if (forced >= 0) {
            if (static_cast<size_t>(forced) < adapters.size() && adapters[static_cast<size_t>(forced)].floorMet) {
                why = std::format("adapter {} forced", forced);
                return static_cast<uint32_t>(forced);
            }

            why = std::format("adapter {} is not an adapter that meets the floor, chosen automatically: ", forced);
        } else {
            why.clear();
        }

        uint32_t best = kNoAdapter;

        for (const AdapterInfo& adapter : adapters) {
            if (!adapter.floorMet) {
                continue;
            }

            if (best == kNoAdapter) {
                best = adapter.index;
                continue;
            }

            const AdapterInfo& current = adapters[best];
            const int32_t rank = TypeRank(adapter.type);
            const int32_t currentRank = TypeRank(current.type);

            if (rank > currentRank || (rank == currentRank && adapter.deviceLocalBytes > current.deviceLocalBytes)) {
                best = adapter.index;
            }
        }

        if (best != kNoAdapter) {
            why += std::format("auto, the {} adapter with the most device memory that meets the floor", AdapterTypeName(adapters[best].type));
        } else {
            why += "no adapter meets the floor";
        }

        return best;
    }

    std::string DescribeAdapter(const AdapterInfo& adapter) {
        std::string line = std::format("render: adapter {}: {} ({}, {:04x}:{:04x}, luid {}), api {}, driver {} {}, memory local {} ({} host-visible), system {}",
                                       adapter.index, adapter.name, AdapterTypeName(adapter.type), adapter.vendorId, adapter.deviceId,
                                       LuidString(adapter.luid), VersionString(adapter.apiVersion), adapter.driverName.empty() ? "?" : adapter.driverName,
                                       adapter.driverInfo, Mib(adapter.deviceLocalBytes), Mib(adapter.hostVisibleLocalBytes), Mib(adapter.systemBytes));

        line += std::format(", queues graphics {} transfer {}", adapter.graphicsFamily == kNoQueueFamily ? std::string("none") : std::to_string(adapter.graphicsFamily),
                            adapter.transferFamily == kNoQueueFamily ? std::string("shared") : std::to_string(adapter.transferFamily));

        if (adapter.floorMet) {
            line += ", floor ok";
        } else {
            line += ", floor MISSING";

            for (size_t i = 0; i < adapter.missing.size(); i++) {
                line += (i ? ", " : " ") + adapter.missing[i];
            }
        }

        const OptionalCaps& c = adapter.caps;
        const std::pair<const char*, bool> optional[] = {
            { "win32_keyed_mutex", c.win32KeyedMutex },
            { "external_memory_host", c.externalMemoryHost },
            { "memory_budget", c.memoryBudget },
            { "graphics_pipeline_library", c.graphicsPipelineLibrary },
            { "extended_dynamic_state3", c.extendedDynamicState3 },
            { "device_fault", c.deviceFault },
            { "device_fault_vendor_binary", c.deviceFaultVendorBinary },
            { "buffer_marker", c.bufferMarker },
            { "diagnostic_checkpoints", c.diagnosticCheckpoints },
            { "diagnostics_config", c.diagnosticsConfig },
            { "calibrated_timestamps", c.calibratedTimestamps },
            { "push_descriptor", c.pushDescriptor },
            { "anisotropy", c.samplerAnisotropy },
            { "depthBiasClamp", c.depthBiasClamp },
            { "fillModeNonSolid", c.fillModeNonSolid },
            { "clipDistance", c.shaderClipDistance },
            { "occlusionQueryPrecise", c.occlusionQueryPrecise },
            { "independentBlend", c.independentBlend },
            { "largePoints", c.largePoints },
            { "multiDrawIndirect", c.multiDrawIndirect },
        };

        std::string has;
        std::string lacks;

        for (const auto& [name, present] : optional) {
            std::string& into = present ? has : lacks;
            into += into.empty() ? "" : " ";
            into += name;
        }

        line += "; optional: " + (has.empty() ? std::string("none") : has);
        line += "; absent: " + (lacks.empty() ? std::string("none") : lacks);
        return line;
    }

} // namespace wxl::vulkan::render::rhi
