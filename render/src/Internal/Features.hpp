// The feature structures the renderer reads and enables, chained for vkGetPhysicalDeviceFeatures2
// and vkCreateDevice, and the extension names behind each optional capability.
//
// Vulkan 1.3 RHI / core component. The host presents nothing
// (wxl_docs: host/vulkan-design/presentation.md#who-owns-what), so there are no swapchain structures; the
// floor includes VK_KHR_external_memory_win32, which the shared image needs
// (wxl_docs: host/vulkan-design/hardware.md#floor-and-variants).

#ifndef WXL_VULKAN_RENDER_RHI_FEATURES_HPP
#define WXL_VULKAN_RENDER_RHI_FEATURES_HPP

#include <algorithm>
#include <string>
#include <vector>
#include "wxl/vulkan/render/rhi/Adapter.hpp"
#include "wxl/vulkan/render/rhi/Vulkan.hpp"

namespace wxl::vulkan::render::rhi::detail {

    inline bool HasExtension(const std::vector<std::string>& extensions, const char* name) {
        return std::find(extensions.begin(), extensions.end(), name) != extensions.end();
    }

    /// The device extensions the floor asks for, beyond Vulkan 1.3.
    inline const std::vector<const char*>& FloorExtensions() {
        static const std::vector<const char*> extensions = {
            VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, // the image shared with the x86 (D3D11 texture by NT handle)
        };
        return extensions;
    }

    /// Which extension structures belong in a chain.
    struct ChainExtensions {
        bool graphicsPipelineLibrary = false;
        bool extendedDynamicState3 = false;
        bool deviceFault = false;
        bool diagnosticsConfig = false;  ///< VK_NV_device_diagnostics_config
    };

    /// The structures, zeroed, with their sType. Not copyable: Link points them at each other.
    struct FeatureChain {
        VkPhysicalDeviceFeatures2 core = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        VkPhysicalDeviceVulkan11Features v11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
        VkPhysicalDeviceVulkan12Features v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceVulkan13Features v13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
        VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT };
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT };
        VkPhysicalDeviceFaultFeaturesEXT fault = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT };
        VkPhysicalDeviceDiagnosticsConfigFeaturesNV diagnostics = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV };

        FeatureChain() = default;
        FeatureChain(const FeatureChain&) = delete;
        FeatureChain& operator=(const FeatureChain&) = delete;

        /// Chains the core structures and those of @p extensions; returns the chain's head.
        VkPhysicalDeviceFeatures2* Link(const ChainExtensions& extensions) {
            void** next = &core.pNext;
            auto append = [&next](auto& structure) {
                *next = &structure;
                next = &structure.pNext;
            };

            append(v11);
            append(v12);
            append(v13);

            if (extensions.graphicsPipelineLibrary) {
                append(gpl);
            }

            if (extensions.extendedDynamicState3) {
                append(eds3);
            }

            if (extensions.deviceFault) {
                append(fault);
            }

            if (extensions.diagnosticsConfig) {
                append(diagnostics);
            }

            *next = nullptr;
            return &core;
        }
    };

    /// The floor, one entry per feature: its name for the log and its test.
    struct FloorFeature {
        const char* name;
        bool (*test)(const FeatureChain& chain);
    };

    inline const std::vector<FloorFeature>& FloorFeatures() {
        static const std::vector<FloorFeature> features = {
            { "fullDrawIndexUint32", [](const FeatureChain& c) { return c.core.features.fullDrawIndexUint32 == VK_TRUE; } },
            { "textureCompressionBC", [](const FeatureChain& c) { return c.core.features.textureCompressionBC == VK_TRUE; } },
            { "shaderInt64", [](const FeatureChain& c) { return c.core.features.shaderInt64 == VK_TRUE; } },
            { "timelineSemaphore", [](const FeatureChain& c) { return c.v12.timelineSemaphore == VK_TRUE; } },
            { "bufferDeviceAddress", [](const FeatureChain& c) { return c.v12.bufferDeviceAddress == VK_TRUE; } },
            { "runtimeDescriptorArray", [](const FeatureChain& c) { return c.v12.runtimeDescriptorArray == VK_TRUE; } },
            { "descriptorBindingPartiallyBound", [](const FeatureChain& c) { return c.v12.descriptorBindingPartiallyBound == VK_TRUE; } },
            { "descriptorBindingSampledImageUpdateAfterBind", [](const FeatureChain& c) { return c.v12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE; } },
            { "descriptorBindingUpdateUnusedWhilePending", [](const FeatureChain& c) { return c.v12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE; } },
            { "descriptorBindingVariableDescriptorCount", [](const FeatureChain& c) { return c.v12.descriptorBindingVariableDescriptorCount == VK_TRUE; } },
            { "shaderSampledImageArrayNonUniformIndexing", [](const FeatureChain& c) { return c.v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE; } },
            { "dynamicRendering", [](const FeatureChain& c) { return c.v13.dynamicRendering == VK_TRUE; } },
            { "synchronization2", [](const FeatureChain& c) { return c.v13.synchronization2 == VK_TRUE; } },
            { "maintenance4", [](const FeatureChain& c) { return c.v13.maintenance4 == VK_TRUE; } },
            { "shaderDemoteToHelperInvocation", [](const FeatureChain& c) { return c.v13.shaderDemoteToHelperInvocation == VK_TRUE; } },
        };
        return features;
    }

    /// Sets in @p enabled the floor's features.
    inline void EnableFloor(FeatureChain& enabled) {
        enabled.core.features.fullDrawIndexUint32 = VK_TRUE;
        enabled.core.features.textureCompressionBC = VK_TRUE;
        enabled.core.features.shaderInt64 = VK_TRUE; // device addresses are 64-bit integers in shaders
        enabled.v12.timelineSemaphore = VK_TRUE;
        enabled.v12.bufferDeviceAddress = VK_TRUE;
        enabled.v12.runtimeDescriptorArray = VK_TRUE;
        enabled.v12.descriptorBindingPartiallyBound = VK_TRUE;
        enabled.v12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        enabled.v12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
        enabled.v12.descriptorBindingVariableDescriptorCount = VK_TRUE;
        enabled.v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        enabled.v13.dynamicRendering = VK_TRUE;
        enabled.v13.synchronization2 = VK_TRUE;
        enabled.v13.maintenance4 = VK_TRUE;
        enabled.v13.shaderDemoteToHelperInvocation = VK_TRUE;
    }

} // namespace wxl::vulkan::render::rhi::detail

#endif
