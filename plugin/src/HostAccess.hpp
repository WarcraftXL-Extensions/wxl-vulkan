// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's one way to the host: the function table the entry point receives (wxl/HostPluginApi.h), the host's log, and
// the services the plugin reads (files, scheduler). Nothing of the host's own C++ is seen from here.

#pragma once

#include "wxl/HostPluginApi.h"

#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace wxl::vulkan::plugin
{
    /// The host's function table, kept by the entry point for the plugin's lifetime.
    void               SetHost(const WXL_HostApi* host);
    const WXL_HostApi& Host();

    /// The files and scheduler services of the host, resolved in OnStart; null when the host does not publish them.
    struct Services
    {
        const WXL_HostFilesApi*     files     = nullptr;
        const WXL_HostSchedulerApi* scheduler = nullptr;
    };
    void            SetServices(const Services& services);
    const Services& GetServices();

    /// The value of one of the plugin's settings, or nothing when the key is not set.
    std::optional<std::string> Setting(const char* key);

    /// Lines of the host's log, under the plugin's prefix.
    class Log
    {
    public:
        static void Line(uint32_t level, std::string_view text);

        template <class... A>
        static void Info(std::format_string<A...> format, A&&... args)
        {
            Line(WXL_HOST_LOG_INFO, std::format(format, std::forward<A>(args)...));
        }
    };

    /// Posts one plugin message to the terminal: the struct, then the variable part.
    bool PostToTerminal(uint16_t id, const void* fixed, uint32_t fixedBytes, const void* tail = nullptr, uint32_t tailBytes = 0);
}
