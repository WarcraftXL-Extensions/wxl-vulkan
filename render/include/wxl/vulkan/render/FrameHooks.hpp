// What a live session (GxSession) lets an outside caller record into its frames: the plugin's C services for other
// plugins (wxl.host.vulkan, wxl.host.rhi, wxl.host.frame) hang their work here. The session calls the hooks on its own
// thread, in the order below, with the frame's command buffer:
//   - FrameBegun: the frame's recording has begun, outside any render pass; what the hooks bind is bound again by
//     the replay after them;
//   - FrameEnding: the frame's last render pass is closed, before the back buffer is copied into the shared image;
//     the back buffer and the session's own images are not given to the hooks;
//   - FrameSubmitted: the frame's last submit, with the graphics timeline value it signals.
// A frame that fails before its submit calls no FrameSubmitted. The hooks outlive the session (GxSessionDesc).

#ifndef WXL_VULKAN_RENDER_FRAME_HOOKS_HPP
#define WXL_VULKAN_RENDER_FRAME_HOOKS_HPP

#include <cstdint>

#include "wxl/vulkan/render/rhi/Vulkan.hpp"

namespace wxl::vulkan::render {

    struct FrameHookContext {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        uint32_t slot = 0;         ///< the frame slot's index (core::FrameSlot::index)
        uint32_t width = 0;        ///< the session's size
        uint32_t height = 0;
        uint64_t serial = 0;       ///< the session's count of command buffers begun
        uint32_t clientFrame = 0;  ///< the client's frame number; 0 at FrameBegun (it comes with the frame's last chunk)
    };

    class FrameHooks {
        public:
        virtual ~FrameHooks() = default;

        virtual void FrameBegun(const FrameHookContext& context) = 0;
        virtual void FrameEnding(const FrameHookContext& context) = 0;
        virtual void FrameSubmitted(uint64_t timelineValue) = 0;
    };

} // namespace wxl::vulkan::render

#endif
