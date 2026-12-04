// Dynamic command-buffer state binding and fixed-function texgen notes for ReplayExecutor draws.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    void ReplayExecutor::NoteTexGen(const legacy::Dx9FixedDesc& desc) {
        bool any = false;
        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            if (desc.stages[s].colorOp == RENDER_DX9_TOP_DISABLE) break;
            if (desc.stages[s].generation != RENDER_DX9_FIXED_GEN_PASSTHRU) any = true;
        }
        if (!any) return;
        m_frameTexGenDraws++;
        m_report.fixedTexGenDraws++;
        if (m_report.texGenNotes.size() >= 8) return;
        std::string note = std::format("draw {} (blend {} depth test {} func {} offset {:g} diffuse {:#010x} target {:#x}):", m_report.draws,
                                       m_renderStates[gxconst::kRsBlendingMode].words[0], m_renderStates[gxconst::kRsDepthTest].words[0],
                                       m_renderStates[gxconst::kRsDepthFunc].words[0], BitsToFloat(m_renderStates[gxconst::kRsPolygonOffset].words[0]),
                                       m_renderStates[gxconst::kRsMatDiffuse].words[0], m_currentColorTex);
        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            if (desc.stages[s].colorOp == RENDER_DX9_TOP_DISABLE) break;
            const float* x = m_state.xforms[s].m;
            note += std::format(" stage {} texgen {} shader {} count {}{} tex xform d ({:.3f}, {:.3f}, {:.3f}) generation {};", s,
                                m_renderStates[gxconst::kRsTexGen0 + s].words[0], m_renderStates[gxconst::kRsTextureShader0 + s].words[0],
                                desc.stages[s].transformCount, desc.stages[s].projected ? " projected" : "", x[12], x[13], x[14],
                                m_texGens.identity[s] ? "identity" : "made");
        }
        m_report.texGenNotes.push_back(std::move(note));
    }

    void ReplayExecutor::BindDrawState(VkCommandBuffer cmd, VkPipeline pipeline, const shaders::Dx9Push& push,
                                       VkPrimitiveTopology topology, bool zTest, bool zWrite,
                                       const BoundStream* streams, uint32_t streamCount,
                                       uint64_t vsId, const TranslatedShader* vsProg,
                                       uint64_t psId, const TranslatedShader* psProg) {
        const auto& vk = m_device->Vk();
        if (m_bound.begun != m_slot->begun) {
            if (m_bound.begun != 0 || m_bound.pipeline || m_bound.pushValid || m_bound.descriptors)
                Suspect("a draw's bound state kept from another command buffer (bound again)",
                        std::format("command buffer {} then {}, pipeline {}, push constants {}", m_bound.begun, m_slot->begun,
                                    m_bound.pipeline ? "kept" : "none", m_bound.pushValid ? "kept" : "none"));
            m_bound       = {};
            m_bound.begun = m_slot->begun;
        }
        if ((vsId && !push.vertexRegisters) || (psId && !push.pixelRegisters))
            Suspect("a draw whose register file's address is 0",
                    std::format("vs {:#x} (dx9 {:#018x}) registers {:#x}, ps {:#x} (dx9 {:#018x}) registers {:#x}", vsId, vsProg ? vsProg->dx9Hash : 0,
                                push.vertexRegisters, psId, psProg ? psProg->dx9Hash : 0, push.pixelRegisters));
        const bool pipelineChanged = (m_bound.pipeline != pipeline);
        if (pipelineChanged) {
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            m_bound.pipeline = pipeline;
        }
        if (!m_bound.descriptors) {
            m_bindless->Bind(cmd);
            m_bound.descriptors = true;
        }
        // Always push constants when pipeline changes as well as when bytes change (defensive guard).
        if (!m_bound.pushValid || pipelineChanged || std::memcmp(&m_bound.push, &push, sizeof(push)) != 0) {
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            m_bound.push      = push;
            m_bound.pushValid = true;
        }
        DrawLap(6);

        const VkViewport vp = CurrentViewport();
        const VkRect2D   sc = CurrentScissor();
        if (!m_bound.viewportValid || std::memcmp(&m_bound.viewport, &vp, sizeof(vp)) != 0) {
            vk.vkCmdSetViewport(cmd, 0, 1, &vp);
            m_bound.viewport      = vp;
            m_bound.viewportValid = true;
        }
        if (!m_bound.scissorValid || std::memcmp(&m_bound.scissor, &sc, sizeof(sc)) != 0) {
            vk.vkCmdSetScissor(cmd, 0, 1, &sc);
            m_bound.scissor      = sc;
            m_bound.scissorValid = true;
        }

        const uint32_t cull      = (m_state.appMasterEnables & (1u << 5)) ? m_renderStates[gxconst::kRsCulling].words[0] : 0u;
        VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT;
        VkFrontFace     frontFace = VK_FRONT_FACE_CLOCKWISE;
        if (cull == 0) {
            cullMode = VK_CULL_MODE_NONE;
        } else if (cull == 1) {
            frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        }
        if (m_bound.cull != static_cast<int64_t>(cullMode)) {
            vk.vkCmdSetCullMode(cmd, cullMode);
            m_bound.cull = cullMode;
        }
        if (m_bound.front != static_cast<int64_t>(frontFace)) {
            vk.vkCmdSetFrontFace(cmd, frontFace);
            m_bound.front = frontFace;
        }
        if (m_bound.topology != static_cast<int64_t>(topology)) {
            vk.vkCmdSetPrimitiveTopology(cmd, topology);
            m_bound.topology = topology;
        }

        const VkBool32    depthTest  = m_activeHasDepth && zTest ? VK_TRUE : VK_FALSE;
        const VkBool32    depthWrite = m_activeHasDepth && zWrite ? VK_TRUE : VK_FALSE;
        const VkCompareOp depthCmp   = zTest ? MapDepthCmp(m_renderStates[gxconst::kRsDepthFunc].words[0]) : VK_COMPARE_OP_ALWAYS;
        if (m_bound.depthTest != static_cast<int64_t>(depthTest)) {
            vk.vkCmdSetDepthTestEnable(cmd, depthTest);
            m_bound.depthTest = depthTest;
        }
        if (m_bound.depthWrite != static_cast<int64_t>(depthWrite)) {
            vk.vkCmdSetDepthWriteEnable(cmd, depthWrite);
            m_bound.depthWrite = depthWrite;
        }
        if (m_bound.depthCompare != static_cast<int64_t>(depthCmp)) {
            vk.vkCmdSetDepthCompareOp(cmd, depthCmp);
            m_bound.depthCompare = depthCmp;
        }

        constexpr float kDepthBiasSteps = 16777216.0f;
        const float     bias     = -BitsToFloat(m_renderStates[gxconst::kRsPolygonOffset].words[0]) * kDepthBiasSteps;
        const VkBool32  biasOn   = bias != 0.0f ? VK_TRUE : VK_FALSE;
        uint32_t        biasBits = 0;
        std::memcpy(&biasBits, &bias, 4);
        if (m_bound.depthBiasEnable != static_cast<int64_t>(biasOn)) {
            vk.vkCmdSetDepthBiasEnable(cmd, biasOn);
            m_bound.depthBiasEnable = biasOn;
        }
        if (m_bound.depthBias != static_cast<int64_t>(biasBits)) {
            vk.vkCmdSetDepthBias(cmd, bias, 0.0f, 0.0f);
            m_bound.depthBias = biasBits;
        }

        const uint32_t bfBits = m_renderStates[gxconst::kRsBlendFactor].words[0];
        if (m_bound.blendFactor != static_cast<int64_t>(bfBits)) {
            const float bf            = BitsToFloat(bfBits);
            const float blendConst[4] = { bf, bf, bf, bf };
            vk.vkCmdSetBlendConstants(cmd, blendConst);
            m_bound.blendFactor = bfBits;
        }

        // Semantic 8-bit stencil tagging on backbuffer draws when m_sceneTag != 0.
        // Only solid depth-writing geometry (zWrite) and water surfaces stamp the stencil buffer so transparent
        // billboards, particles, and 3D floating player/NPC names (zWrite == false) never punch holes in the sky mask.
        const uint8_t tagCat = static_cast<uint8_t>(m_sceneTag & 0x3Fu);
        const bool writeStencil =
            (m_currentColorTex == 0 && m_currentDepthTex == 0 && DepthHasStencil() && m_activeHasDepth &&
             (m_sceneTag & 0xFFu) != 0u && (zWrite || tagCat == cap::kSceneTagWater));
        const VkBool32 stencilEnable = writeStencil ? VK_TRUE : VK_FALSE;
        const uint32_t stencilRef    = writeStencil ? (m_sceneTag & 0xFFu) : 0u;
        if (!m_bound.stencilDefaultsSet) {
            vk.vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                                 VK_COMPARE_OP_ALWAYS);
            vk.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
            m_bound.stencilDefaultsSet = true;
        }
        if (m_bound.stencilEnable != static_cast<int64_t>(stencilEnable)) {
            vk.vkCmdSetStencilTestEnable(cmd, stencilEnable);
            m_bound.stencilEnable = stencilEnable;
        }
        if (m_bound.stencilRef != static_cast<int64_t>(stencilRef)) {
            vk.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencilRef);
            m_bound.stencilRef = stencilRef;
        }

        VkBuffer     vkBufs[core::kMaxVertexBindings] = {};
        VkDeviceSize vkOffs[core::kMaxVertexBindings] = {};
        for (uint32_t s = 0; s < streamCount; s++) {
            vkBufs[s] = streams[s].buffer;
            vkOffs[s] = streams[s].offset;
        }
        if (m_bound.vertexCount != streamCount || std::memcmp(m_bound.vertexBuffers, vkBufs, streamCount * sizeof(VkBuffer)) != 0 ||
            std::memcmp(m_bound.vertexOffsets, vkOffs, streamCount * sizeof(VkDeviceSize)) != 0) {
            vk.vkCmdBindVertexBuffers(cmd, 0, streamCount, vkBufs, vkOffs);
            m_bound.vertexCount = streamCount;
            std::memcpy(m_bound.vertexBuffers, vkBufs, sizeof(vkBufs));
            std::memcpy(m_bound.vertexOffsets, vkOffs, sizeof(vkOffs));
        }
        DrawLap(7);
    }

} // namespace wxl::vulkan::render::replay
