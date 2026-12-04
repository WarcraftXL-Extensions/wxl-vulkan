// SPDX-License-Identifier: GPL-3.0-or-later
// The render hooks other plugins register through wxl.host.vulkan (wxl/VulkanHostApi.h): one ordered list per
// insertion point, safe to change from any thread while the session's thread calls them.

#pragma once

#include "wxl/VulkanHostApi.h"

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace wxl::vulkan::plugin::api
{
    inline constexpr uint32_t kRenderPointCount = WXL_VK_HOST_POINT_COUNT;

    class RenderHooks
    {
    public:
        /// False on a short descriptor, an unknown point, an empty name or callback, or a name already at that point.
        bool Register(const WXL_VkRenderHookDesc& desc);
        bool Unregister(uint32_t point, const char* name);
        /// The hooks at @p point, or at every point when @p point >= kRenderPointCount.
        uint32_t Count(uint32_t point) const;
        /// Calls the hooks of @p point in ascending order, on a copy of the list taken under the lock.
        void Dispatch(uint32_t point, const WXL_VkFrameContext& context) const;
        void Clear();

    private:
        struct Entry
        {
            std::string        name;
            uint32_t           order    = 0;
            void*              user     = nullptr;
            WXL_VkRenderHookFn callback = nullptr;
        };

        mutable std::mutex                                m_lock;
        std::array<std::vector<Entry>, kRenderPointCount> m_points;
    };
}
