// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's access to the host (HostAccess.hpp).

#include "HostAccess.hpp"

#include "wxl/host/protocol/VulkanOpcodes.hpp"

#include <cstring>
#include <vector>

namespace wxl::vulkan::plugin
{
    namespace
    {
        const WXL_HostApi* g_host = nullptr;
        Services           g_services;
    }

    void SetHost(const WXL_HostApi* host) { g_host = host; }

    const WXL_HostApi& Host() { return *g_host; }

    void SetServices(const Services& services) { g_services = services; }

    const Services& GetServices() { return g_services; }

    std::optional<std::string> Setting(const char* key)
    {
        const uint32_t length = g_host->GetSetting(key, nullptr, 0);
        if (length == WXL_HOST_SETTING_ABSENT) return std::nullopt;
        std::string value(static_cast<size_t>(length) + 1, '\0');
        const uint32_t got = g_host->GetSetting(key, value.data(), static_cast<uint32_t>(value.size()));
        value.resize(got < length ? got : length);
        return value;
    }

    void Log::Line(uint32_t level, std::string_view text)
    {
        if (!g_host) return;
        const std::string line(text);
        g_host->Log(level, host::protocol::vulkan::kPluginName, line.c_str());
    }

    bool PostToTerminal(uint16_t id, const void* fixed, uint32_t fixedBytes, const void* tail, uint32_t tailBytes)
    {
        if (!g_host) return false;
        if (!tailBytes) return g_host->PostToTerminal(id, fixed, fixedBytes) != 0;
        std::vector<uint8_t> message(static_cast<size_t>(fixedBytes) + tailBytes);
        std::memcpy(message.data(), fixed, fixedBytes);
        std::memcpy(message.data() + fixedBytes, tail, tailBytes);
        return g_host->PostToTerminal(id, message.data(), static_cast<uint32_t>(message.size())) != 0;
    }
}
