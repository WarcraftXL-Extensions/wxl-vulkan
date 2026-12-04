// SPDX-License-Identifier: GPL-3.0-or-later
// The three C tables of the plugin's services for other plugins (wxl/VulkanHostApi.h, VulkanRhiApi.h, VulkanFrameApi.h),
// published with the host's PublishService. The tables live as long as the DLL; their functions reach the VulkanApis
// object set here, and answer as without a session once it is withdrawn.

#pragma once

#include "wxl/HostPluginApi.h"

namespace wxl::vulkan::plugin::api
{
    class VulkanApis;

    /// Publishes wxl.host.vulkan, and wxl.host.rhi with wxl.host.frame when @p withDevice (Vulkan selected), for
    /// @p apis. A table the host refuses is said in the log; the others stay published.
    void Publish(const WXL_HostApi& host, VulkanApis& apis, bool withDevice);

    /// The tables' functions no longer reach the object (the plugin stops).
    void Withdraw();
}
