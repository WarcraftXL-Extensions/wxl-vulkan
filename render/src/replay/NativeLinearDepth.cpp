// The world's linear depth (R32F, yards) and its Hi-Z (RG32F min/max, half the resolution and down), made the first
// time a pass of the frame asks for them.

#include "replay/ReplayExecutor.hpp"
#include "replay/NativeSlot.hpp"

#include "kNativeHizCs.hpp"
#include "kNativeFullscreenVs.hpp"
#include "kNativeLinearDepthPs.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <string>
#include <utility>

namespace wxl::vulkan::render::replay {

    using namespace detail;

    bool ReplayExecutor::EnsureNativeLinearDepth(std::string& why) {
        if (m_linearFrame == m_nativeFrame && m_linearDepths[m_linearIndex].image.handle) return true;
        if (!m_sceneHasCur) {
            why = "no world frame block (kChunkNativeFrame) before it";
            return false;
        }
        if (m_nativeSamplers[cap::kNativeSamplerPointClamp] == core::kNoSlot) {
            why = "no sampler made yet (no pass ran)";
            return false;
        }
        if (!m_depthSampleView || !m_hasBackbuffer) {
            why = "this GPU cannot sample the depth format";
            return false;
        }
        const uint32_t w = m_report.width, h = m_report.height;
        m_linearIndex     = m_nativeFrame & 1u;
        NativeImage& lin  = m_linearDepths[m_linearIndex];
        if (lin.width != w || lin.height != h) {
            RetireNativeImage(lin);
            m_linearFrames[m_linearIndex] = 0;
            if (!MakeNativeImage(lin, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_SFLOAT, w, h, 1, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                 false, "native-linear-depth", why))
                return false;
        }
        const uint32_t w0 = (w + 1) / 2, h0 = (h + 1) / 2;
        if (m_hizW0 != w0 || m_hizH0 != h0 || !m_hizBuffer.handle) {
            if (m_hizBuffer.handle) {
                rhi::Allocator* alloc = m_allocator;
                rhi::Buffer     old   = m_hizBuffer;
                m_frames->Defer([alloc, old]() mutable { alloc->Destroy(old); });
                m_hizBuffer = {};
            }
            uint32_t levels = 1, texels = 0, lw = w0, lh = h0;
            while (((w0 > h0 ? w0 : h0) >> levels) > 0) ++levels;
            for (uint32_t l = 0; l < levels; ++l) {
                texels += lw * lh;
                lw = (std::max)(lw >> 1, 1u);
                lh = (std::max)(lh >> 1, 1u);
            }
            rhi::BufferDesc bd;
            bd.size  = static_cast<uint64_t>(texels) * 8;
            bd.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bd.use   = rhi::MemoryUse::GpuOnly;
            bd.name  = "native-hiz";
            auto buffer = m_allocator->CreateBuffer(bd);
            if (!buffer) {
                why = std::format("its Hi-Z's memory could not be made: {}", buffer.Failure().what);
                return false;
            }
            m_hizBuffer = buffer.Value();
            m_hizW0     = w0;
            m_hizH0     = h0;
            m_hizLevels = levels;
            m_hizTexels = texels;
            std::string note = std::format("native linear depth: {}x{} R32F (two, one a frame) and its Hi-Z {}x{} of {} levels ({} texels, RG32F "
                                           "by address) made",
                                           w, h, w0, h0, levels, texels);
            m_report.nativePassNotes.push_back(note);
            m_nativeNotes.push_back(std::move(note));
        }
        auto pipelineOf = [&](const uint32_t* words, size_t bytes, const char* entry, VkFormat format) {
            static const uint64_t vertexKey = core::Pipelines::CodeKey(kNativeFullscreenVs, sizeof(kNativeFullscreenVs));
            core::GraphicsPipelineDesc desc;
            desc.vertex           = { kNativeFullscreenVs, sizeof(kNativeFullscreenVs), "VsMain" };
            desc.vertex.codeKey   = vertexKey;
            desc.fragment         = { words, bytes, entry };
            desc.fragment.codeKey = core::Pipelines::CodeKey(words, bytes);
            desc.colorCount       = 1;
            desc.colorFormats[0]  = format;
            desc.depthFormat      = VK_FORMAT_UNDEFINED;
            desc.name             = "native-scene";
            return m_pipelines->Get(desc);
        };
        if (!m_linearPipeline) m_linearPipeline = pipelineOf(kNativeLinearDepthPs, sizeof(kNativeLinearDepthPs), "PsLinearDepth", VK_FORMAT_R32_SFLOAT);
        if (!m_hizPipeline) {
            core::ShaderCode code;
            code.words   = kNativeHizCs;
            code.bytes   = sizeof(kNativeHizCs);
            code.entry   = "CsHiz";
            code.codeKey = core::Pipelines::CodeKey(kNativeHizCs, sizeof(kNativeHizCs));
            m_hizPipeline = m_pipelines->GetCompute(code, "native-hiz");
        }
        if (!m_linearPipeline || !m_hizPipeline) {
            why = "its pipelines were refused (Pipelines' line says why)";
            return false;
        }
        const double zMin = m_sceneCur.viewport[4], zMax = m_sceneCur.viewport[5], range = zMax - zMin;
        const double projA = m_sceneCur.projection[14], projB = m_sceneCur.projection[10];
        const float  linearParams[4] = { static_cast<float>(projA * range), static_cast<float>(zMin + projB * range), static_cast<float>(zMax), 0.0f };
        const core::RingSpan sp = m_slot->constants->Allocate(16 + 32ull * m_hizLevels, 16);
        if (!sp.data) {
            why = "the constants ring is full";
            return false;
        }
        std::memcpy(sp.data, linearParams, 16);
        {
            uint32_t sw = w, sh = h, dw = m_hizW0, dh = m_hizH0, src = 0, dst = 0;
            for (uint32_t l = 0; l < m_hizLevels; ++l) {
                const uint32_t level[8] = { sw, sh, dw, dh, src, dst, l == 0 ? 1u : 0u, 0u };
                std::memcpy(static_cast<uint8_t*>(sp.data) + 16 + 32 * l, level, 32);
                if (l) src += sw * sh;
                dst += dw * dh;
                sw = dw;
                sh = dh;
                dw = (std::max)(dw >> 1, 1u);
                dh = (std::max)(dh >> 1, 1u);
            }
        }

        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;
        int32_t stamp = NativeStampBegin(cmd, "wxl-host/(linear depth)");

        auto draw = [&](VkPipeline pipeline, VkImageView view, uint32_t tw, uint32_t th, const shaders::NativePush& push) {
            VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color.imageView                 = view;
            color.imageLayout               = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp                    = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
            const VkRect2D  area            = { { 0, 0 }, { tw, th } };
            VkRenderingInfo info            = { VK_STRUCTURE_TYPE_RENDERING_INFO };
            info.renderArea                 = area;
            info.layerCount                 = 1;
            info.colorAttachmentCount       = 1;
            info.pColorAttachments          = &color;
            vk.vkCmdBeginRendering(cmd, &info);
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            m_bindless->Bind(cmd);
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            const VkViewport viewport = { 0.0f, 0.0f, static_cast<float>(tw), static_cast<float>(th), 0.0f, 1.0f };
            vk.vkCmdSetViewport(cmd, 0, 1, &viewport);
            vk.vkCmdSetScissor(cmd, 0, 1, &area);
            vk.vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
            vk.vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);
            vk.vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
            vk.vkCmdSetDepthTestEnable(cmd, VK_FALSE);
            vk.vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
            vk.vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_ALWAYS);
            vk.vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
            vk.vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
            const float blendConstants[4] = {};
            vk.vkCmdSetBlendConstants(cmd, blendConstants);
            vk.vkCmdSetStencilTestEnable(cmd, VK_FALSE);
            vk.vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                                 VK_COMPARE_OP_ALWAYS);
            vk.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
            vk.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
            vk.vkCmdDraw(cmd, 3, 1, 0, 0);
            vk.vkCmdEndRendering(cmd);
        };
        shaders::NativePush push = {};
        push.scene               = RENDER_NATIVE_NO_SLOT;
        for (uint32_t& input : push.inputs) input = RENDER_NATIVE_NO_SLOT;
        push.frame = m_nativeFrame;

        TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
        NativeImageLayout(lin, 0, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        push.params     = sp.address;
        push.paramBytes = 16;
        push.depth      = Slot(m_depthSampleSlot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
        push.targetSize = { static_cast<float>(w), static_cast<float>(h) };
        draw(m_linearPipeline, lin.view, w, h, push);
        TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
        NativeImageLayout(lin, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        NativeStampEnd(cmd, stamp);
        stamp = NativeStampBegin(cmd, "wxl-host/(hi-z)");

        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hizPipeline);
        m_bindless->Bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
        push.depth      = RENDER_NATIVE_NO_SLOT;
        push.inputs[0]  = Slot(lin.slot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
        push.buffers[0] = m_hizBuffer.address;
        push.paramBytes = 32;
        uint32_t dw = m_hizW0, dh = m_hizH0;
        for (uint32_t l = 0; l < m_hizLevels; ++l) {
            push.params  = sp.address + 16 + 32ull * l;
            push.groupsX = (dw + 7) / 8;
            push.groupsY = (dh + 7) / 8;
            push.groupsZ = 1;
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            vk.vkCmdDispatch(cmd, push.groupsX, push.groupsY, 1);
            VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            mb.srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask    = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            mb.dstAccessMask    = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            VkDependencyInfo dep   = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &mb;
            vk.vkCmdPipelineBarrier2(cmd, &dep);
            dw = (std::max)(dw >> 1, 1u);
            dh = (std::max)(dh >> 1, 1u);
        }
        NativeStampEnd(cmd, stamp);
        m_bound                       = {};
        m_linearFrame                 = m_nativeFrame;
        m_linearFrames[m_linearIndex] = m_nativeFrame;
        return true;
    }

} // namespace wxl::vulkan::render::replay
