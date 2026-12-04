// SPDX-License-Identifier: GPL-3.0-or-later
// The entry point of wxl-host-vulkan64.dll, the engine's Vulkan side as a host plugin (wxl/HostPluginApi.h, version 2): the
// terminal loads it with the plugin-load call, passing its Render.* settings, when Render.VulkanBackend or Render.Probe is on.
// The plugin speaks protocol/VulkanOpcodes.hpp with the terminal, publishes its C services for other x64 plugins
// (include/wxl/Vulkan*Api.h, api/ApiTables.hpp) and reaches the host only through the C table.

#include "HostAccess.hpp"
#include "VulkanPlugin.hpp"

#include "wxl/HostPluginApi.h"
#include "wxl/host/protocol/VulkanOpcodes.hpp"

#include <memory>

namespace
{
    using wxl::vulkan::plugin::VulkanPlugin;

    std::unique_ptr<VulkanPlugin> g_plugin;

    int __cdecl OnStart(void* user)
    {
        using namespace wxl::vulkan::plugin;
        auto* plugin = static_cast<VulkanPlugin*>(user);
        SetServices(Services{
            static_cast<const WXL_HostFilesApi*>(Host().GetService(WXL_HOST_SVC_FILES, WXL_HOST_FILES_API_VERSION)),
            static_cast<const WXL_HostSchedulerApi*>(Host().GetService(WXL_HOST_SVC_SCHEDULER, WXL_HOST_SCHEDULER_API_VERSION)) });
        if (plugin->Start()) return 1;
        // The host does not call OnStop for a plugin that failed to start.
        plugin->Stop();
        return 0;
    }

    void __cdecl OnStop(void* user)
    {
        static_cast<VulkanPlugin*>(user)->Stop();
        g_plugin.reset();
    }
}

extern "C" __declspec(dllexport) int __cdecl WXL_HostPluginEntry(const WXL_HostApi* host, WXL_HostPluginDesc* outDesc)
{
    if (!host || host->apiVersion != WXL_HOST_PLUGIN_API_VERSION || !outDesc) return 0;
    wxl::vulkan::plugin::SetHost(host);
    g_plugin = std::make_unique<VulkanPlugin>();
    outDesc->name            = wxl::host::protocol::vulkan::kPluginName;
    outDesc->order           = 300u;
    outDesc->user            = g_plugin.get();
    outDesc->OnStart         = &OnStart;
    outDesc->OnStop          = &OnStop;
    outDesc->protocolVersion = wxl::host::protocol::vulkan::kProtocolVersion;
    return 1;
}
