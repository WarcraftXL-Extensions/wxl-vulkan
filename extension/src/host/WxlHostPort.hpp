// The HostPort of the extension: the public wxl.host service (wxl/Host.hpp), the only way this extension reaches the x64 side.

#pragma once

#include "host/HostPort.hpp"

#include <wxl/Host.hpp>

namespace wxl::vulkan::extension
{
    class WxlHostPort final : public HostPort
    {
    public:
        explicit WxlHostPort(const wxl::Host& host) : m_host(host) {}

        bool     IsReady() override { return m_host.IsReady(); }
        bool     EnsureReady() override { return m_host.EnsureReady(); }
        uint32_t EnginePid() override { return m_host.EnginePid(); }

        bool Post(uint16_t id, const void* payload, uint32_t bytes) override { return m_host.Post(id, payload, bytes); }

        bool OnMessage(uint16_t id, MessageFn fn, void* user) override { return m_host.OnMessage(id, fn, user); }

        bool LoadPlugin(const char* pathUtf8, const std::string& settings, uint32_t protocol, std::string& error) override
        {
            return m_host.LoadPlugin(pathUtf8, settings, protocol, error);
        }

    private:
        wxl::Host m_host;  ///< a copy of the service's handle: the table behind it lives as long as the host extension
    };
}
