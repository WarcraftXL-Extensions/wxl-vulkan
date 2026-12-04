// The one place the renderer includes Vulkan from: through volk, which finds the loader at run time,
// so the executable starts on a machine without one and says so instead of failing to load.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_RHI_VULKAN_HPP
#define WXL_VULKAN_RENDER_RHI_VULKAN_HPP

#include <volk.h>

#include <cstdint>
#include <string>

namespace wxl::vulkan::render::rhi {

    /// "1.3.262" for a packed API version.
    std::string VersionString(uint32_t version);

    /// The name of a VkResult ("VK_ERROR_DEVICE_LOST"), or its number.
    std::string ResultString(VkResult result);

} // namespace wxl::vulkan::render::rhi

#endif
