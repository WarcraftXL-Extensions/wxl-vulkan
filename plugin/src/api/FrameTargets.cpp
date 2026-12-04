// SPDX-License-Identifier: GPL-3.0-or-later
// The shared screen-space targets of wxl.host.frame (FrameTargets.hpp).

#include "api/FrameTargets.hpp"

namespace wxl::vulkan::plugin::api
{
    namespace frame = wxl::vulkan::render::frame;

    namespace
    {
        struct Spec
        {
            VkFormat    format;
            uint32_t    usage;
            const char* name;
        };

        constexpr Spec kSpecs[WXL_FRAME_TARGET_COUNT] = {
            { VK_FORMAT_R16G16B16A16_SFLOAT,
              WXL_RHI_IMAGE_SAMPLED | WXL_RHI_IMAGE_COLOR_ATTACHMENT | WXL_RHI_IMAGE_STORAGE | WXL_RHI_IMAGE_TRANSFER_SRC |
                  WXL_RHI_IMAGE_TRANSFER_DST,
              "Frame.HdrColor" },
            { VK_FORMAT_D32_SFLOAT_S8_UINT, WXL_RHI_IMAGE_SAMPLED | WXL_RHI_IMAGE_DEPTH_STENCIL | WXL_RHI_IMAGE_TRANSFER_DST,
              "Frame.DepthStencil" },
            { VK_FORMAT_A2B10G10R10_UNORM_PACK32,
              WXL_RHI_IMAGE_SAMPLED | WXL_RHI_IMAGE_COLOR_ATTACHMENT | WXL_RHI_IMAGE_STORAGE | WXL_RHI_IMAGE_TRANSFER_DST,
              "Frame.ViewNormals" },
            { VK_FORMAT_B8G8R8A8_UNORM,
              WXL_RHI_IMAGE_SAMPLED | WXL_RHI_IMAGE_COLOR_ATTACHMENT | WXL_RHI_IMAGE_STORAGE | WXL_RHI_IMAGE_TRANSFER_SRC |
                  WXL_RHI_IMAGE_TRANSFER_DST,
              "Frame.PresentOutput" },
        };

        /// WXL_FrameResourceUse in the renderer's terms; an unknown use is none.
        frame::ResourceUse UseOf(uint32_t use)
        {
            switch (use)
            {
                case WXL_FRAME_USE_WRITE_COLOR: return frame::ResourceUse::WriteColor;
                case WXL_FRAME_USE_WRITE_DEPTH: return frame::ResourceUse::WriteDepth;
                case WXL_FRAME_USE_READ_SAMPLED_FRAG: return frame::ResourceUse::ReadSampledFragment;
                case WXL_FRAME_USE_READ_SAMPLED_COMPUTE: return frame::ResourceUse::ReadSampledCompute;
                case WXL_FRAME_USE_STORAGE_COMPUTE: return frame::ResourceUse::ReadWriteStorageCompute;
                case WXL_FRAME_USE_TRANSFER_SRC: return frame::ResourceUse::TransferSrc;
                case WXL_FRAME_USE_TRANSFER_DST: return frame::ResourceUse::TransferDst;
                default: return frame::ResourceUse::Undefined;
            }
        }
    }

    bool FrameTargets::Ensure(uint32_t width, uint32_t height)
    {
        if (Ready()) return true;
        if (width == 0 || height == 0) return false;
        for (uint32_t kind = 0; kind < WXL_FRAME_TARGET_COUNT; ++kind)
        {
            WXL_RhiImageDesc desc{};
            desc.structSize    = sizeof(desc);
            desc.width         = width;
            desc.height        = height;
            desc.depth         = 1;
            desc.mipLevels     = 1;
            desc.arrayLayers   = 1;
            desc.vkFormat      = static_cast<uint32_t>(kSpecs[kind].format);
            desc.usageFlags    = kSpecs[kind].usage;
            desc.sampleCount   = 1;
            desc.bindlessFlags = WXL_RHI_BINDLESS_SAMPLED_IMAGE;
            desc.debugName     = kSpecs[kind].name;
            Target& target     = m_targets[kind];
            target.handle      = m_resources.CreateImage(desc);
            if (target.handle.id == 0ull)
            {
                Release();
                return false;
            }
            target.bindless = m_resources.GetBindlessIndex(target.handle.id);
            target.image    = static_cast<VkImage>(m_resources.GetRawImage(target.handle, nullptr));
            target.depth    = frame::FormatHasDepth(kSpecs[kind].format);
            target.state    = {};
        }
        m_width  = width;
        m_height = height;
        return true;
    }

    void FrameTargets::Release()
    {
        for (Target& target : m_targets)
        {
            if (target.handle.id) m_resources.DestroyImage(target.handle);
            target = {};
        }
        m_width  = 0;
        m_height = 0;
    }

    WXL_RhiImageHandle FrameTargets::Handle(uint32_t kind) const
    {
        return kind < WXL_FRAME_TARGET_COUNT ? m_targets[kind].handle : WXL_RhiImageHandle{ 0ull };
    }

    WXL_RhiBindlessIndex FrameTargets::Bindless(uint32_t kind) const
    {
        return kind < WXL_FRAME_TARGET_COUNT ? m_targets[kind].bindless : WXL_RHI_INVALID_BINDLESS;
    }

    bool FrameTargets::Extent(uint32_t kind, uint32_t& width, uint32_t& height) const
    {
        if (kind >= WXL_FRAME_TARGET_COUNT || m_targets[kind].handle.id == 0ull) return false;
        width  = m_width;
        height = m_height;
        return true;
    }

    void FrameTargets::Transition(VkCommandBuffer commands, uint32_t kind, uint32_t use)
    {
        if (!commands || kind >= WXL_FRAME_TARGET_COUNT) return;
        Target& target = m_targets[kind];
        if (!target.image) return;
        const frame::BarrierState next = frame::StateForUse(UseOf(use), target.depth);
        if (next == target.state) return;
        VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        barrier.srcStageMask  = target.state.stage;
        barrier.srcAccessMask = target.state.access;
        barrier.dstStageMask  = next.stage;
        barrier.dstAccessMask = next.access;
        barrier.oldLayout     = target.state.layout;
        barrier.newLayout     = next.layout;
        barrier.image         = target.image;
        barrier.subresourceRange = {
            target.depth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                         : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT),
            0, 1, 0, 1
        };
        VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers    = &barrier;
        m_resources.Device().Vk().vkCmdPipelineBarrier2(commands, &dependency);
        target.state = next;
    }

    void FrameTargets::ClearHdr(VkCommandBuffer commands)
    {
        const VkImage hdr = m_targets[WXL_FRAME_TARGET_HDR_COLOR].image;
        if (!hdr) return;
        Transition(commands, WXL_FRAME_TARGET_HDR_COLOR, WXL_FRAME_USE_TRANSFER_DST);
        const VkClearColorValue       black{ { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        m_resources.Device().Vk().vkCmdClearColorImage(commands, hdr, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    }

    void FrameTargets::CopyHdrToPresent(VkCommandBuffer commands)
    {
        const VkImage hdr     = m_targets[WXL_FRAME_TARGET_HDR_COLOR].image;
        const VkImage present = m_targets[WXL_FRAME_TARGET_PRESENT_OUTPUT].image;
        if (!hdr || !present) return;
        Transition(commands, WXL_FRAME_TARGET_HDR_COLOR, WXL_FRAME_USE_TRANSFER_SRC);
        Transition(commands, WXL_FRAME_TARGET_PRESENT_OUTPUT, WXL_FRAME_USE_TRANSFER_DST);
        VkImageBlit region{};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.srcOffsets[1]  = { static_cast<int32_t>(m_width), static_cast<int32_t>(m_height), 1 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.dstOffsets[1]  = region.srcOffsets[1];
        m_resources.Device().Vk().vkCmdBlitImage(commands, hdr, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, present,
                                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);
    }
}
