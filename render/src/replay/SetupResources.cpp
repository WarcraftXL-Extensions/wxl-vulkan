// SPDX-License-Identifier: GPL-3.0-or-later
// The executor's own resources made at setup (Setup.cpp), for the live session and the offline tool alike: the two
// backbuffers with their views and bindless slots, the depth buffer and its views, the dummy white texture and the
// dummy vertex buffer.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::CreateBackbuffer(uint32_t w, uint32_t h) {
        if (m_hasBackbuffer) return true;
        const char* names[2] = { "replay-backbuffer-0", "replay-backbuffer-1" };
        for (uint32_t i = 0; i < 2; ++i) {
            rhi::ImageDesc cDesc;
            cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
            cDesc.width  = w;
            cDesc.height = h;
            cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            cDesc.name   = names[i];
            auto cRes    = m_allocator->CreateImage(cDesc);
            if (!cRes) {
                m_report.error = std::format("CreateImage backbuffer[{}]: {}", i, cRes.Failure().what);
                return false;
            }
            m_backbuffer[i] = cRes.Value();

            VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            iv.image            = m_backbuffer[i].handle;
            iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
            iv.format           = m_backbuffer[i].format;
            iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &m_backbufferView[i]) != VK_SUCCESS) {
                m_report.error = std::format("vkCreateImageView backbuffer[{}]", i);
                return false;
            }
            m_backbufferLayout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
            if (m_bindless) {
                m_backbufferSlot[i] = m_bindless->AddImage(m_backbufferView[i]);
                if (m_backbufferSlot[i] == core::kNoSlot) {
                    m_report.error = std::format("Bindless::AddImage backbuffer[{}]", i);
                    return false;
                }
            }
        }
        m_activeBackbuffer = 0;

        // The native passes read the window's depth (the world's), when the GPU can sample its format.
        VkFormatProperties depthProps = {};
        vkGetPhysicalDeviceFormatProperties(m_device->Adapter().handle, m_depthFormat, &depthProps);
        const bool depthSampled = (depthProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        rhi::ImageDesc dDesc;
        dDesc.format = m_depthFormat;
        dDesc.width  = w;
        dDesc.height = h;
        dDesc.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | (depthSampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u);
        dDesc.name   = "replay-depth";
        auto dRes = m_allocator->CreateImage(dDesc);
        if (!dRes) {
            m_report.error = std::format("CreateImage depth: {}", dRes.Failure().what);
            return false;
        }
        m_depthBuffer = dRes.Value();

        VkImageViewCreateInfo dv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        dv.image            = m_depthBuffer.handle;
        dv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        dv.format           = m_depthFormat;
        dv.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &dv, nullptr, &m_depthView) != VK_SUCCESS) {
            m_report.error = "vkCreateImageView depth";
            return false;
        }
        if (DepthHasStencil()) {
            // Combined DEPTH | STENCIL attachment view restricted to DEPTH_STENCIL_ATTACHMENT usage
            // so Vulkan 1.3 validation accepts SAMPLED_BIT on the backing image.
            VkImageViewUsageCreateInfo dsUsage = { VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO };
            dsUsage.usage                      = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            VkImageViewCreateInfo dsv          = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            dsv.pNext                          = &dsUsage;
            dsv.image                          = m_depthBuffer.handle;
            dsv.viewType                       = VK_IMAGE_VIEW_TYPE_2D;
            dsv.format                         = m_depthFormat;
            dsv.subresourceRange               = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1 };
            if (m_device->Vk().vkCreateImageView(m_device->Handle(), &dsv, nullptr, &m_depthStencilView) != VK_SUCCESS) {
                m_report.error = "vkCreateImageView depth-stencil";
                return false;
            }
        }
        if (depthSampled && m_bindless) {
            if (m_device->Vk().vkCreateImageView(m_device->Handle(), &dv, nullptr, &m_depthSampleView) != VK_SUCCESS) {
                m_report.error = "vkCreateImageView depth (sampled)";
                return false;
            }
            m_depthSampleSlot = m_bindless->AddImage(m_depthSampleView);
        }

        // First clear of the active backbuffer and of the depth/stencil buffer (stencil 0 = Sky).
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(),
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 1);
        ActiveBackbufferLayout() = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const VkClearColorValue black = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkImageSubresourceRange cRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        m_device->Vk().vkCmdClearColorImage(m_slot->commands, ActiveBackbuffer().handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            &black, 1, &cRange);

        const VkImageAspectFlags dAspect = DepthAspectMask();
        ImageBarrier(m_device->Vk(), m_slot->commands, m_depthBuffer.handle, dAspect,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearDepthStencilValue dsClear = { 1.0f, 0u };
        const VkImageSubresourceRange  dRange  = { dAspect, 0, 1, 0, 1 };
        m_device->Vk().vkCmdClearDepthStencilImage(m_slot->commands, m_depthBuffer.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                   &dsClear, 1, &dRange);
        ImageBarrier(m_device->Vk(), m_slot->commands, m_depthBuffer.handle, dAspect,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
        m_depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        m_hasBackbuffer = true;
        return true;
    }

    bool ReplayExecutor::CreateDummyTexture() {
        rhi::ImageDesc desc;
        desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        desc.width  = 1;
        desc.height = 1;
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = "replay-dummy-white";
        auto res = m_allocator->CreateImage(desc);
        if (!res) {
            m_report.error = std::format("CreateImage dummy: {}", res.Failure().what);
            return false;
        }
        m_dummyImage = res.Value();

        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = m_dummyImage.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = VK_FORMAT_R8G8B8A8_UNORM;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &m_dummyView) != VK_SUCCESS) {
            m_report.error = "vkCreateImageView dummy";
            return false;
        }

        const core::RingSpan sp = m_slot->staging->Allocate(4, 4);
        const uint32_t white = 0xFFFFFFFFu;
        std::memcpy(sp.data, &white, 4);

        ImageBarrier(m_device->Vk(), m_slot->commands, m_dummyImage.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy cp = {};
        cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        cp.imageExtent      = { 1, 1, 1 };
        m_device->Vk().vkCmdCopyBufferToImage(m_slot->commands, sp.buffer, m_dummyImage.handle,
                                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);

        ImageBarrier(m_device->Vk(), m_slot->commands, m_dummyImage.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);

        m_dummySlot        = m_bindless->AddImage(m_dummyView);
        m_dummySamplerSlot = m_bindless->Sampler(core::SamplerKey{});

        rhi::BufferDesc vbDesc;
        vbDesc.size  = 16;
        vbDesc.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        vbDesc.use   = rhi::MemoryUse::CpuToGpu;
        vbDesc.name  = "replay-dummy-vb";
        auto vbRes   = m_allocator->CreateBuffer(vbDesc);
        if (!vbRes) {
            m_report.error = std::format("CreateBuffer dummy vb: {}", vbRes.Failure().what);
            return false;
        }
        m_dummyVertex = vbRes.Value();
        const float zeroVert[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        std::memcpy(m_dummyVertex.mapped, zeroVert, sizeof(zeroVert));

        return m_dummySlot != core::kNoSlot && m_dummySamplerSlot != core::kNoSlot;
    }

} // namespace wxl::vulkan::render::replay
