// SPDX-License-Identifier: GPL-3.0-or-later
// The shared screen-space targets of wxl.host.frame (wxl/VulkanFrameApi.h) for one session: four images of
// wxl.host.rhi at the session's size, their tracked barrier state (frame::StateForUse, the renderer's own table), the
// HDR target's clear and its copy into the present target when no plugin claims the post-process point.
//
// Not thread-safe: its owner (VulkanApis) locks. The images belong to Resources; Release hands them back to it,
// freed once the GPU is past them.

#pragma once

#include "api/Resources.hpp"

#include "wxl/VulkanFrameApi.h"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <array>
#include <cstdint>

namespace wxl::vulkan::plugin::api
{
    class FrameTargets
    {
    public:
        explicit FrameTargets(Resources& resources) : m_resources(resources) {}

        /// Makes the four targets at @p width x @p height when they are not there. False when one cannot be made (the
        /// others are released).
        bool Ensure(uint32_t width, uint32_t height);
        void Release();
        bool Ready() const { return m_targets[0].handle.id != 0ull; }

        WXL_RhiImageHandle   Handle(uint32_t kind) const;
        WXL_RhiBindlessIndex Bindless(uint32_t kind) const;
        bool                 Extent(uint32_t kind, uint32_t& width, uint32_t& height) const;

        /// Records the barrier from the target's tracked state to @p use (WXL_FrameResourceUse); nothing when they match.
        void Transition(VkCommandBuffer commands, uint32_t kind, uint32_t use);
        /// The HDR target cleared to opaque black.
        void ClearHdr(VkCommandBuffer commands);
        /// The HDR target copied into the present target as it is (the point POST_PROCESS unclaimed).
        void CopyHdrToPresent(VkCommandBuffer commands);

    private:
        struct Target
        {
            WXL_RhiImageHandle                 handle{};
            WXL_RhiBindlessIndex               bindless = WXL_RHI_INVALID_BINDLESS;
            VkImage                            image    = VK_NULL_HANDLE;
            bool                               depth    = false;
            render::frame::BarrierState        state;
        };

        Resources&                                    m_resources;
        std::array<Target, WXL_FRAME_TARGET_COUNT>    m_targets{};
        uint32_t                                      m_width  = 0;
        uint32_t                                      m_height = 0;
    };
}
