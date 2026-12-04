// The HostPort (extension/src/host/HostPort.hpp) of the test that runs the real engine without Wow.exe: it goes
// straight to the terminal's link the caller started, where the extension goes through the wxl.host service the terminal
// publishes over that same link (terminal/src/bridges/HostBridge.cpp).

#pragma once

#include "host/HostPort.hpp"
#include "wxl/host/terminal/TerminalLink.hpp"

#include <cstdint>
#include <string>

namespace wxl::vulkan::extension
{
    class HostPortOverLink final : public HostPort
    {
    public:
        explicit HostPortOverLink(terminal::TerminalLink& link) : m_link(link) {}

        bool     IsReady() override { return m_link.Ready(); }
        bool     EnsureReady() override { return m_link.EnsureReady(); }
        uint32_t EnginePid() override { return m_link.EnginePid(); }

        bool Post(uint16_t id, const void* payload, uint32_t bytes) override { return m_link.Post(id, payload, bytes); }

        bool OnMessage(uint16_t id, MessageFn fn, void* user) override { return m_link.OnPluginMessage(id, fn, user); }

        /// The host service's load waits as long as this: a cold DLL, new to the antivirus, may take seconds to map.
        bool LoadPlugin(const char* pathUtf8, const std::string& settings, uint32_t protocol, std::string& error) override
        {
            return m_link.LoadPlugin(pathUtf8, settings, protocol, error, kLoadTimeoutMs);
        }

    private:
        static constexpr uint32_t kLoadTimeoutMs = 30000;

        terminal::TerminalLink& m_link;
    };
}
