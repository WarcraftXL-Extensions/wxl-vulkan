// The logical device (Device.hpp).
//
// Vulkan 1.3 RHI / core component. No swapchain; the floor's
// VK_KHR_external_memory_win32 always, the keyed mutex and the host-pointer import when the adapter has them.

#include "wxl/vulkan/render/rhi/Device.hpp"

#include <format>
#include "Internal/Features.hpp"
#include "wxl/vulkan/render/rhi/Instance.hpp"

namespace wxl::vulkan::render::rhi {

    Result<std::unique_ptr<Device>> Device::Create(Instance& instance, const AdapterInfo& adapter, const DeviceOptions& options) {
        if (!adapter.floorMet) {
            return Error { std::format("{} does not meet the floor", adapter.name), VK_ERROR_FEATURE_NOT_PRESENT };
        }

        std::unique_ptr<Device> device(new Device());
        device->m_adapter = adapter;
        device->m_log = instance.Log();

        const OptionalCaps& caps = adapter.caps;
        OptionalCaps& enabled = device->m_enabled;
        std::vector<std::string>& extensions = device->m_extensions;

        for (const char* required : detail::FloorExtensions()) {
            extensions.emplace_back(required);
        }

        auto pick = [&adapter, &extensions](const char* preferred, const char* alternate) {
            if (detail::HasExtension(adapter.extensions, preferred)) {
                extensions.emplace_back(preferred);
            } else if (alternate && detail::HasExtension(adapter.extensions, alternate)) {
                extensions.emplace_back(alternate);
            }
        };

        detail::ChainExtensions chain;

        if (caps.win32KeyedMutex) {
            pick(VK_KHR_WIN32_KEYED_MUTEX_EXTENSION_NAME, nullptr);
            enabled.win32KeyedMutex = true;
        }

        if (caps.externalMemoryHost) {
            pick(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, nullptr);
            enabled.externalMemoryHost = true;
        }

        if (caps.memoryBudget) {
            pick(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME, nullptr);
            enabled.memoryBudget = true;
        }

        if (caps.graphicsPipelineLibrary) {
            pick(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME, nullptr);
            pick(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME, nullptr);
            enabled.graphicsPipelineLibrary = chain.graphicsPipelineLibrary = true;
        }

        if (caps.extendedDynamicState3) {
            pick(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME, nullptr);
            enabled.extendedDynamicState3 = true; // the extension only: its states are chosen with the pipelines
        }

        if (caps.deviceFault) {
            pick(VK_EXT_DEVICE_FAULT_EXTENSION_NAME, nullptr);
            enabled.deviceFault = chain.deviceFault = true;
            enabled.deviceFaultVendorBinary = caps.deviceFaultVendorBinary;
        }

        // How far the GPU got, read back once the device is lost. Enabling them costs nothing: only the
        // commands that use them do (core::GpuTrail, Render.SwitchGpuTrail).
        if (caps.bufferMarker) {
            pick(VK_AMD_BUFFER_MARKER_EXTENSION_NAME, nullptr);
            enabled.bufferMarker = true;
        }

        if (caps.diagnosticCheckpoints) {
            pick(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME, nullptr);
            enabled.diagnosticCheckpoints = true;
        }

        // What the driver's dump of a fault holds (DeviceOptions::nvDiagnostics, Render.SwitchGpuTrail 3).
        const bool nvDiagnostics = options.nvDiagnostics && caps.diagnosticsConfig;
        if (nvDiagnostics) {
            pick(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME, nullptr);
            enabled.diagnosticsConfig = chain.diagnosticsConfig = true;
        }

        if (caps.calibratedTimestamps) {
            pick(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
            enabled.calibratedTimestamps = true;
        }

        if (caps.pushDescriptor) {
            pick(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, nullptr);
            enabled.pushDescriptor = true;
        }

        detail::FeatureChain features;
        detail::EnableFloor(features);
        VkPhysicalDeviceFeatures& core = features.core.features;
        core.samplerAnisotropy = enabled.samplerAnisotropy = caps.samplerAnisotropy;
        core.depthBiasClamp = enabled.depthBiasClamp = caps.depthBiasClamp;
        core.fillModeNonSolid = enabled.fillModeNonSolid = caps.fillModeNonSolid;
        core.shaderClipDistance = enabled.shaderClipDistance = caps.shaderClipDistance;
        core.occlusionQueryPrecise = enabled.occlusionQueryPrecise = caps.occlusionQueryPrecise;
        core.independentBlend = enabled.independentBlend = caps.independentBlend;
        core.largePoints = enabled.largePoints = caps.largePoints;
        core.multiDrawIndirect = enabled.multiDrawIndirect = caps.multiDrawIndirect;
        features.gpl.graphicsPipelineLibrary = chain.graphicsPipelineLibrary;
        features.fault.deviceFault = chain.deviceFault;
        features.fault.deviceFaultVendorBinary = enabled.deviceFaultVendorBinary ? VK_TRUE : VK_FALSE;
        features.diagnostics.diagnosticsConfig = chain.diagnosticsConfig ? VK_TRUE : VK_FALSE;
        VkDeviceDiagnosticsConfigCreateInfoNV diagnostics = { VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV };
        diagnostics.flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
                            VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queues[2] = {};
        uint32_t queueCount = 0;
        queues[queueCount] = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        queues[queueCount].queueFamilyIndex = adapter.graphicsFamily;
        queues[queueCount].queueCount = 1;
        queues[queueCount].pQueuePriorities = &priority;
        queueCount++;

        if (adapter.transferFamily != kNoQueueFamily) {
            queues[queueCount] = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
            queues[queueCount].queueFamilyIndex = adapter.transferFamily;
            queues[queueCount].queueCount = 1;
            queues[queueCount].pQueuePriorities = &priority;
            queueCount++;
        }

        std::vector<const char*> names;

        for (const std::string& name : extensions) {
            names.push_back(name.c_str());
        }

        VkDeviceCreateInfo info = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        info.pNext = features.Link(chain);
        if (chain.diagnosticsConfig) {
            diagnostics.pNext = const_cast<void*>(info.pNext);
            info.pNext = &diagnostics;
        }
        info.queueCreateInfoCount = queueCount;
        info.pQueueCreateInfos = queues;
        info.enabledExtensionCount = static_cast<uint32_t>(names.size());
        info.ppEnabledExtensionNames = names.data();

        const VkResult result = vkCreateDevice(adapter.handle, &info, nullptr, &device->m_device);

        if (result != VK_SUCCESS) {
            return Error { std::format("vkCreateDevice on {} failed: {}", adapter.name, ResultString(result)), result };
        }

        volkLoadDeviceTable(&device->m_table, device->m_device);
        device->m_table.vkGetDeviceQueue(device->m_device, adapter.graphicsFamily, 0, &device->m_graphicsQueue);

        if (adapter.transferFamily != kNoQueueFamily) {
            device->m_table.vkGetDeviceQueue(device->m_device, adapter.transferFamily, 0, &device->m_transferQueue);
        }

        std::string list;

        for (size_t i = 0; i < extensions.size(); i++) {
            list += (i ? " " : "") + extensions[i];
        }

        if (options.nvDiagnostics)
            device->m_log.Warning("render: NVIDIA device diagnostics (Render.SwitchGpuTrail 3): {}",
                                  nvDiagnostics ? "on (VK_NV_device_diagnostics_config: shader debug info, resource tracking, automatic checkpoints, shader "
                                                  "error reporting): a fault's vendor binary names the resource at its address and the last draws"
                                                : "not on this GPU (no VK_NV_device_diagnostics_config)");
        device->m_log.Info("render: device on {}: graphics queue family {}, transfer {}, extensions {}", adapter.name, adapter.graphicsFamily,
                           device->m_transferQueue ? std::to_string(adapter.transferFamily) : std::string("on the graphics queue"), list);
        return device;
    }

    namespace {

        const char* FaultAddressType(VkDeviceFaultAddressTypeEXT type) {
            switch (type) {
                case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "none";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "read of an invalid address";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "write to an invalid address";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "execution at an invalid address";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "instruction pointer (fault unknown)";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "instruction pointer (invalid instruction)";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "instruction pointer (the faulting one)";
                default: return "unknown type";
            }
        }

    } // namespace

    DeviceFault Device::Fault() const {
        DeviceFault fault;
        if (!m_enabled.deviceFault || !m_table.vkGetDeviceFaultInfoEXT) {
            fault.lines.emplace_back("VK_EXT_device_fault not enabled on this device: no fault report");
            return fault;
        }
        VkDeviceFaultCountsEXT counts = { VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
        VkResult result = m_table.vkGetDeviceFaultInfoEXT(m_device, &counts, nullptr);
        if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
            fault.lines.push_back(std::format("vkGetDeviceFaultInfoEXT (counts): {}", ResultString(result)));
            return fault;
        }
        std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
        fault.vendorBinary.resize(static_cast<size_t>(counts.vendorBinarySize));
        VkDeviceFaultInfoEXT info = { VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
        info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
        info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
        info.pVendorBinaryData = fault.vendorBinary.empty() ? nullptr : fault.vendorBinary.data();
        result = m_table.vkGetDeviceFaultInfoEXT(m_device, &counts, &info);
        if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
            fault.lines.push_back(std::format("vkGetDeviceFaultInfoEXT: {}", ResultString(result)));
            fault.vendorBinary.clear();
            return fault;
        }
        addresses.resize(counts.addressInfoCount);
        vendors.resize(counts.vendorInfoCount);
        fault.vendorBinary.resize(static_cast<size_t>(counts.vendorBinarySize));
        fault.read = true;
        fault.lines.push_back(std::format("the driver's description: \"{}\"; {} address(es), {} vendor record(s), vendor binary {} bytes{}",
                                          info.description, addresses.size(), vendors.size(), fault.vendorBinary.size(),
                                          result == VK_INCOMPLETE ? " (VK_INCOMPLETE)" : ""));
        for (const VkDeviceFaultAddressInfoEXT& a : addresses) {
            // The fault lies in [address & ~(precision - 1), that + precision) (VK_EXT_device_fault).
            const uint64_t precision = a.addressPrecision ? a.addressPrecision : 1;
            const uint64_t low = a.reportedAddress & ~(precision - 1);
            fault.addresses.push_back({ low, low + precision, a.addressType });
            fault.lines.push_back(std::format("address: {} at {:#018x}, precision {} bytes: [{:#018x}, {:#018x})", FaultAddressType(a.addressType),
                                              a.reportedAddress, precision, low, low + precision));
        }
        for (const VkDeviceFaultVendorInfoEXT& v : vendors) {
            fault.lines.push_back(std::format("vendor: \"{}\", code {:#x}, data {:#x}", v.description, v.vendorFaultCode, v.vendorFaultData));
        }
        return fault;
    }

    Device::~Device() {
        if (m_device) {
            m_table.vkDeviceWaitIdle(m_device);
            m_table.vkDestroyDevice(m_device, nullptr);
        }
    }

} // namespace wxl::vulkan::render::rhi
