// The GPUs of the machine, what each offers against the renderer's floor, and which one to use.
//
// The floor is Vulkan 1.3 with the features the renderer is built on (dynamic rendering,
// synchronization2, timeline semaphores, buffer device addresses, descriptor indexing for one bindless
// set, demote to helper, 32-bit indices, BC textures, 64-bit integers in shaders), a queue that draws,
// and VK_KHR_external_memory_win32 for the image shared with the x86. Everything else is optional and
// decided at run time. An adapter below the floor is never used: the game stops with a message rather
// than fall back (wxl_docs: host/vulkan-design/hardware.md#below-the-floor).
//
// Vulkan 1.3 RHI / core component. The host presents nothing
// (wxl_docs: host/vulkan-design/presentation.md#who-owns-what): no swapchain and no Win32 presentation in the
// floor, no present_id, present_wait nor swapchain_maintenance1; the adapter's LUID (the x86 opens the shared
// image on the same GPU, wxl_docs: host/vulkan-design/presentation.md#the-numbers), the keyed mutex and the
// host-pointer import are read.

#ifndef WXL_VULKAN_RENDER_RHI_ADAPTER_HPP
#define WXL_VULKAN_RENDER_RHI_ADAPTER_HPP

#include <cstdint>
#include <string>
#include <vector>
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/rhi/Vulkan.hpp"

namespace wxl::vulkan::render::rhi {

    constexpr uint32_t kFloorApiVersion = VK_API_VERSION_1_3;
    constexpr uint32_t kNoQueueFamily = UINT32_MAX;
    constexpr uint32_t kNoAdapter = UINT32_MAX;

    /// What the renderer uses when present; each has a word in the adapter's log line.
    struct OptionalCaps {
        // Device extensions.
        bool win32KeyedMutex = false;        ///< VK_KHR_win32_keyed_mutex: the order with the x86's GPU work kept on the GPU (wxl_docs: host/vulkan-design/presentation.md)
        bool externalMemoryHost = false;     ///< VK_EXT_external_memory_host: the GPU writes into, and reads from, the shared section
        bool memoryBudget = false;           ///< VK_EXT_memory_budget
        bool graphicsPipelineLibrary = false; ///< VK_EXT_graphics_pipeline_library with VK_KHR_pipeline_library
        bool extendedDynamicState3 = false;  ///< VK_EXT_extended_dynamic_state3
        bool deviceFault = false;            ///< VK_EXT_device_fault
        bool deviceFaultVendorBinary = false; ///< its vendor binary (the driver's own dump of the fault)
        bool bufferMarker = false;           ///< VK_AMD_buffer_marker (NVIDIA has it too): the GPU writes how far it got
        bool diagnosticCheckpoints = false;  ///< VK_NV_device_diagnostic_checkpoints: the driver keeps how far it got
        bool diagnosticsConfig = false;      ///< VK_NV_device_diagnostics_config: what the driver's fault dump holds
        bool calibratedTimestamps = false;   ///< VK_KHR_ or VK_EXT_calibrated_timestamps
        bool pushDescriptor = false;         ///< VK_KHR_push_descriptor

        // Core features.
        bool samplerAnisotropy = false;
        bool depthBiasClamp = false;
        bool fillModeNonSolid = false;
        bool shaderClipDistance = false;
        bool occlusionQueryPrecise = false;
        bool independentBlend = false;
        bool largePoints = false;
        bool multiDrawIndirect = false;
    };

    struct AdapterInfo {
        uint32_t index = 0;
        VkPhysicalDevice handle = VK_NULL_HANDLE;
        std::string name;
        uint32_t vendorId = 0;
        uint32_t deviceId = 0;
        VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
        uint32_t apiVersion = 0;
        std::string driverName;
        std::string driverInfo;
        uint64_t luid = 0;                   ///< Windows' adapter LUID (HighPart << 32 | LowPart), 0 when the driver gives none
        uint64_t deviceLocalBytes = 0;       ///< the largest DEVICE_LOCAL heap
        uint64_t hostVisibleLocalBytes = 0;  ///< the largest heap with a DEVICE_LOCAL | HOST_VISIBLE type (BAR, ReBAR, UMA)
        uint64_t systemBytes = 0;            ///< the largest heap that is not DEVICE_LOCAL
        uint64_t hostPointerAlignment = 0;   ///< minImportedHostPointerAlignment, when externalMemoryHost
        uint32_t graphicsFamily = kNoQueueFamily; ///< draws, computes and copies
        uint32_t transferFamily = kNoQueueFamily; ///< copies only (a DMA engine), when there is one
        bool floorMet = false;
        std::vector<std::string> missing; ///< what the floor asks and the adapter lacks
        OptionalCaps caps;
        std::vector<std::string> extensions; ///< every device extension it offers
    };

    /// The adapters of @p instance, each checked against the floor.
    std::vector<AdapterInfo> EnumerateAdapters(VkInstance instance);

    /// The adapter to use: @p forced when it is a valid index of an adapter that meets the floor;
    /// otherwise the best that meets it (discrete before integrated before the rest, then the most
    /// device-local memory). kNoAdapter when none does. @p why says how it was chosen.
    uint32_t ChooseAdapter(const std::vector<AdapterInfo>& adapters, int32_t forced, std::string& why);

    /// One line about @p adapter, for the log.
    std::string DescribeAdapter(const AdapterInfo& adapter);

    /// "discrete", "integrated", "virtual", "cpu" or "other".
    const char* AdapterTypeName(VkPhysicalDeviceType type);

    /// "00000000:6d084808" (HighPart:LowPart, the way DXGI prints it).
    std::string LuidString(uint64_t luid);

} // namespace wxl::vulkan::render::rhi

#endif
