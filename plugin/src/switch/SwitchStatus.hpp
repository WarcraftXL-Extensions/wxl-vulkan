// What the switch's gateway tells the terminal about a session: GxSwitchStatus (plugin message 524, VulkanOpcodes.hpp), and
// how a session that cannot open, or must stop, says why (the plugin's own reason reaches the game; the terminal keeps it
// over the "stopped" that follows, SwitchDisplay.cpp).
//
// States of GxSwitchStatus: 1 running, 2 refused or failed, 3 stopped. The text that follows the state is cut at
// kMaxTextBytes, as RenderGpuReply's.
//
// Log lines (the host's log, under the plugin's prefix), written by Fail:
//   gx switch: refused (<why>)                         the session could not open (section, events, Vulkan)
//   gx switch: Resize(<w>x<h>) failed (<why>)
//   gx switch: BeginFrame failed (<why>)
//   gx switch: EndFrame failed (<why>)
//   gx switch: the stream stops: a chunk could not be read (frame <n>: <why>)

#pragma once

#include "HostAccess.hpp"

#include <cstdint>
#include <string_view>

namespace wxl::vulkan::plugin::sw
{
    /// The `state` of GxSwitchStatus.
    enum class SwitchState : uint32_t
    {
        running = 1,  ///< started, or resized
        failed  = 2,  ///< refused at the start, or failed during the session: the text says why
        stopped = 3,  ///< the session ended (after a failure, or on GxSwitchStop)
    };

    /// The most text a reply carries after its fixed part.
    inline constexpr uint32_t kMaxTextBytes = 4000;

    /// Posts @p fixed (a plugin message with a `textBytes` field, sent as Message::kId) followed by @p text, cut at
    /// kMaxTextBytes; `fixed.textBytes` is set here.
    template <class Message>
    void PostWithText(Message fixed, std::string_view text)
    {
        const uint32_t bytes = static_cast<uint32_t>(text.size() < kMaxTextBytes ? text.size() : kMaxTextBytes);
        fixed.textBytes      = bytes;
        PostToTerminal(Message::kId, &fixed, static_cast<uint32_t>(sizeof fixed), text.data(), bytes);
    }

    /// The session's answers to the terminal.
    class SwitchStatus
    {
    public:
        /// Sends GxSwitchStatus with @p state and @p text.
        void Post(SwitchState state, std::string_view text);

        void Running(std::string_view text) { Post(SwitchState::running, text); }
        void Stopped(std::string_view text) { Post(SwitchState::stopped, text); }

        /// A refusal or a failure: writes "gx switch: <what> (<why>)" and sends state 2 with @p why.
        void Fail(std::string_view what, std::string_view why);
    };
}
