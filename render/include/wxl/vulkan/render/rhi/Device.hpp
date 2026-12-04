// The logical device on one adapter: the floor's features enabled, the optional ones the adapter
// has, a graphics queue and, when the adapter has a DMA engine, a transfer queue. Its entry points
// live in its own table (volk's VolkDeviceTable): no global device function pointer.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_RHI_DEVICE_HPP
#define WXL_VULKAN_RENDER_RHI_DEVICE_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Adapter.hpp"
#include "wxl/vulkan/render/rhi/Vulkan.hpp"

namespace wxl::vulkan::render::rhi {

    class Instance;

    /// What VK_EXT_device_fault says of a lost device (Device::Fault).
    struct DeviceFault {
        struct Address {
            uint64_t low = 0;   ///< the reported address rounded down to its precision
            uint64_t high = 0;  ///< low + its precision
            VkDeviceFaultAddressTypeEXT type = VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT;
        };
        bool read = false;                 ///< the driver answered
        std::vector<std::string> lines;    ///< one per record, for the log
        std::vector<Address> addresses;
        std::vector<uint8_t> vendorBinary; ///< the driver's dump (deviceFaultVendorBinary), empty without one
    };

    /// What a device is made with beyond the adapter's caps.
    struct DeviceOptions {
        /// VK_NV_device_diagnostics_config with shader debug info, resource tracking, automatic checkpoints
        /// and shader error reporting, so that the driver's dump of a fault (VK_EXT_device_fault's vendor binary, an
        /// Nsight Aftermath dump) names the resource at the faulting address and the last draw. NVIDIA only; it costs
        /// (the driver tracks every resource and checkpoints every draw): Render.SwitchGpuTrail 3 only.
        bool nvDiagnostics = false;
    };

    class Device {
        public:
        /// Fails when @p adapter does not meet the floor or the driver refuses the device.
        static Result<std::unique_ptr<Device>> Create(Instance& instance, const AdapterInfo& adapter, const DeviceOptions& options = {});

        ~Device();
        Device(const Device&) = delete;
        Device& operator=(const Device&) = delete;

        VkDevice Handle() const {
            return m_device;
        }

        const VolkDeviceTable& Vk() const {
            return m_table;
        }

        const AdapterInfo& Adapter() const {
            return m_adapter;
        }

        const Logger& Log() const {
            return m_log;
        }

        /// What was enabled: the adapter's optional caps the device asked for.
        const OptionalCaps& Enabled() const {
            return m_enabled;
        }

        /// Once the device is lost, what VK_EXT_device_fault reports (the driver's description, the faulting
        /// addresses, the vendor's records and binary). Call it only on a lost device.
        DeviceFault Fault() const;

        const std::vector<std::string>& EnabledExtensions() const {
            return m_extensions;
        }

        VkQueue GraphicsQueue() const {
            return m_graphicsQueue;
        }

        /// The DMA queue, or VK_NULL_HANDLE when copies go on the graphics queue.
        VkQueue TransferQueue() const {
            return m_transferQueue;
        }

        uint32_t GraphicsFamily() const {
            return m_adapter.graphicsFamily;
        }

        uint32_t TransferFamily() const {
            return m_transferQueue ? m_adapter.transferFamily : kNoQueueFamily;
        }

        private:
        Device() = default;

        VkDevice m_device = VK_NULL_HANDLE;
        VolkDeviceTable m_table = {};
        AdapterInfo m_adapter;
        OptionalCaps m_enabled;
        std::vector<std::string> m_extensions;
        VkQueue m_graphicsQueue = VK_NULL_HANDLE;
        VkQueue m_transferQueue = VK_NULL_HANDLE;
        Logger m_log;
    };

} // namespace wxl::vulkan::render::rhi

#endif
