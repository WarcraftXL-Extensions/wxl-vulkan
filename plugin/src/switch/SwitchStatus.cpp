// The switch session's answers to the terminal (SwitchStatus.hpp).

#include "switch/SwitchStatus.hpp"

#include "HostAccess.hpp"

#include "wxl/host/protocol/VulkanOpcodes.hpp"

namespace wxl::vulkan::plugin::sw
{
    void SwitchStatus::Post(SwitchState state, std::string_view text)
    {
        host::protocol::vulkan::GxSwitchStatus st{};
        st.state = static_cast<uint32_t>(state);
        PostWithText(st, text);
    }

    void SwitchStatus::Fail(std::string_view what, std::string_view why)
    {
        Log::Info("gx switch: {} ({})", what, why);
        Post(SwitchState::failed, why);
    }
}
