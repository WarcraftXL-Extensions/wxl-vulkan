// The window's depth snapshot for programmable Direct3D 9 draws that read sampler 13 (s13) over the backbuffer with
// depth writes off and no client texture bound on GxRs_Texture13 (wxl-modern-m2's DepthFade, wxl-modern-adt's water).
//
// In Vulkan dynamic rendering, the window's depth buffer is bound as the pass's depth attachment in
// VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL. Sampling that same image in the fragment shader would require a
// read-only layout or create a feedback loop. Instead, whenever an opaque draw or a depth clear writes the window's
// depth buffer (m_sceneDepthStale), the first later depth-reading draw copies the window's depth buffer into
// m_sceneDepthCopy outside the render pass, transitions m_sceneDepthCopy to VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
// and every consecutive blended draw in the pass reads that snapshot on stage 13 without breaking the render pass.

#include "replay/ReplayExecutor.hpp"

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::EnsureSceneDepthSnapshot() {
        if (!m_depthSampleView || !m_hasBackbuffer || !m_slot) return false;
        const uint32_t w = m_report.width, h = m_report.height;
        if (!w || !h) return false;

        if (!m_sceneDepthCopyView || m_sceneDepthCopyW != w || m_sceneDepthCopyH != h) {
            RetireSceneDepth();
            rhi::ImageDesc desc;
            desc.format = m_depthFormat;
            desc.width  = w;
            desc.height = h;
            desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            desc.name   = "replay-scene-depth-copy";
            auto res    = m_allocator->CreateImage(desc);
            if (!res) return false;
            m_sceneDepthCopy = res.Value();

            VkImageViewCreateInfo dv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            dv.image            = m_sceneDepthCopy.handle;
            dv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
            dv.format           = m_depthFormat;
            dv.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            if (m_device->Vk().vkCreateImageView(m_device->Handle(), &dv, nullptr, &m_sceneDepthCopyView) != VK_SUCCESS) {
                m_allocator->Destroy(m_sceneDepthCopy);
                m_sceneDepthCopy     = {};
                m_sceneDepthCopyView = VK_NULL_HANDLE;
                return false;
            }
            m_sceneDepthCopySlot = m_bindless->AddImage(m_sceneDepthCopyView);
            if (m_sceneDepthCopySlot == core::kNoSlot) {
                RetireSceneDepth();
                return false;
            }
            // 8-bit semantic stencil sampled view on the same snapshot image (zero feedback loop).
            if (DepthHasStencil()) {
                VkImageViewCreateInfo sv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
                sv.image                 = m_sceneDepthCopy.handle;
                sv.viewType              = VK_IMAGE_VIEW_TYPE_2D;
                sv.format                = m_depthFormat;
                sv.subresourceRange      = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1 };
                if (m_device->Vk().vkCreateImageView(m_device->Handle(), &sv, nullptr, &m_sceneStencilCopyView) == VK_SUCCESS) {
                    m_sceneStencilCopySlot = m_bindless->AddImage(m_sceneStencilCopyView);
                    if (m_sceneStencilCopySlot == core::kNoSlot) {
                        m_device->Vk().vkDestroyImageView(m_device->Handle(), m_sceneStencilCopyView, nullptr);
                        m_sceneStencilCopyView = VK_NULL_HANDLE;
                    }
                }
            }
            m_sceneDepthCopyLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            m_sceneDepthCopyW      = w;
            m_sceneDepthCopyH      = h;
            m_sceneDepthStale      = true;
        }

        if (m_sceneDepthStale) {
            EndRendering();
            const VkImageAspectFlags aspect = DepthAspectMask();
            TransitionTexture(m_depthBuffer.handle, aspect, m_depthLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
            TransitionTexture(m_sceneDepthCopy.handle, aspect, m_sceneDepthCopyLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 1);
            VkImageCopy region    = {};
            region.srcSubresource = { aspect, 0, 0, 1 };
            region.dstSubresource = { aspect, 0, 0, 1 };
            region.extent         = { w, h, 1 };
            m_device->Vk().vkCmdCopyImage(m_slot->commands, m_depthBuffer.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          m_sceneDepthCopy.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            TransitionTexture(m_depthBuffer.handle, aspect, m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
            TransitionTexture(m_sceneDepthCopy.handle, aspect, m_sceneDepthCopyLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
            m_sceneDepthStale = false;
        }
        return true;
    }

    uint32_t ReplayExecutor::SceneDepthStage13() {
        if (m_currentColorTex != 0) return 0;
        if (!EnsureSceneDepthSnapshot()) return 0;

        if (m_sceneDepthSampler == core::kNoSlot) {
            core::SamplerKey key;
            key.magFilter  = static_cast<uint8_t>(VK_FILTER_NEAREST);
            key.minFilter  = static_cast<uint8_t>(VK_FILTER_NEAREST);
            key.mipmapMode = static_cast<uint8_t>(VK_SAMPLER_MIPMAP_MODE_NEAREST);
            key.addressU = key.addressV = key.addressW = static_cast<uint8_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
            m_sceneDepthSampler = m_bindless->Sampler(key);
            if (m_sceneDepthSampler == core::kNoSlot) return 0;
        }

        return (m_sceneDepthCopySlot & 0xFFFFu) | ((m_sceneDepthSampler & 0xFFFFu) << 16);
    }

    void ReplayExecutor::RetireSceneDepth() {
        if (!m_sceneDepthCopy.handle && !m_sceneDepthCopyView && !m_sceneStencilCopyView) return;
        if (m_bindless && m_frames && m_sceneDepthCopySlot != core::kNoSlot) {
            m_bindless->RemoveImage(m_sceneDepthCopySlot, *m_frames);
        }
        if (m_bindless && m_frames && m_sceneStencilCopySlot != core::kNoSlot) {
            m_bindless->RemoveImage(m_sceneStencilCopySlot, *m_frames);
        }
        rhi::Device*    dev         = m_device;
        rhi::Allocator* alloc       = m_allocator;
        rhi::Image      img         = m_sceneDepthCopy;
        VkImageView     view        = m_sceneDepthCopyView;
        VkImageView     stencilView = m_sceneStencilCopyView;
        m_sceneDepthCopy            = {};
        m_sceneDepthCopyView        = VK_NULL_HANDLE;
        m_sceneStencilCopyView      = VK_NULL_HANDLE;
        m_sceneDepthCopySlot        = core::kNoSlot;
        m_sceneStencilCopySlot      = core::kNoSlot;
        m_sceneDepthCopyW           = 0;
        m_sceneDepthCopyH           = 0;
        m_sceneDepthCopyLayout      = VK_IMAGE_LAYOUT_UNDEFINED;
        m_sceneDepthStale           = true;
        auto destroyFn = [dev, alloc, img, view, stencilView]() mutable {
            if (stencilView) dev->Vk().vkDestroyImageView(dev->Handle(), stencilView, nullptr);
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames && m_slot) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

} // namespace wxl::vulkan::render::replay
