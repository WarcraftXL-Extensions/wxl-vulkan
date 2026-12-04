// What the extension needs of the x64 host, without the SDK: the code that talks to the engine's Vulkan plugin (the display,
// the plugin's load) takes a HostPort. The extension implements it over the public wxl.host service (WxlHostPort.hpp); the
// test without Wow.exe implements it over the link it starts itself (tests/HostPortOverLink.hpp).

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::extension
{
    class HostPort
    {
    public:
        /// A message of the x64 side, called on the host's receiver thread.
        using MessageFn = void(__cdecl*)(void* user, uint16_t id, const void* payload, uint32_t bytes);

        virtual ~HostPort() = default;

        /// True once the engine has completed its handshake.
        virtual bool IsReady() = 0;

        /// Waits for the handshake when the engine starts asynchronously; true once it is ready.
        virtual bool EnsureReady() = 0;

        /// The engine's process id, 0 while it is not ready.
        virtual uint32_t EnginePid() = 0;

        /// Sends a message of the plugin's band, without a reply, from any thread; true when sent.
        virtual bool Post(uint16_t id, const void* payload, uint32_t bytes) = 0;

        /// Registers the handler of one message id of the plugin's band; true when set.
        virtual bool OnMessage(uint16_t id, MessageFn fn, void* user) = 0;

        /// Has the engine load a plugin (UTF-8 path) with its settings ("key=value" lines) and the protocol version this side
        /// was written for; false with the reason in @p error.
        virtual bool LoadPlugin(const char* pathUtf8, const std::string& settings, uint32_t protocol, std::string& error) = 0;
    };
}
