/// Native Vulkan 1.3 M2 Renderer: slot management, submesh visibility, and opaque/AlphaKey indirect draw pass.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "m2/M2RendererInternal.hpp"

#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    using namespace detail;

    void M2Renderer::UpsertInstances(std::span<const wxl::host::capture::NativeM2InstanceRecord> records) {
        for (const wxl::host::capture::NativeM2InstanceRecord& rec : records) {
            if (rec.slotId >= kMaxSlots) {
                continue;
            }
            if (rec.slotId >= m_slots.size()) {
                m_slots.resize(static_cast<size_t>(rec.slotId) + 1u);
            }
            InstanceSlot& slot   = m_slots[rec.slotId];
            const bool    wasAct = slot.active;
            const bool    nowAct = (rec.flags & wxl::host::capture::kNativeM2InstActive) != 0u && rec.modelKey != 0u;
            slot.active          = nowAct;
            if (wasAct != nowAct) {
                m_activeSlotCount = nowAct ? (m_activeSlotCount + 1u)
                                           : (m_activeSlotCount > 0u ? m_activeSlotCount - 1u : 0u);
            }
            if (!nowAct) {
                slot.modelKey    = 0u;
                slot.boundsValid = false;
                m_animSystem.EvictSlot(rec.slotId);
                m_animOverrides.erase(rec.slotId);
                m_splitAnims.erase(rec.slotId);
                m_boneOverrides.erase(rec.slotId);
                m_submeshVisMasks.erase(rec.slotId);
                m_texOverrides.erase(rec.slotId);
                m_modelTints.erase(rec.slotId);
                EvictPhysicsSlot(rec.slotId);
                continue;
            }
            slot.modelKey     = rec.modelKey;
            slot.lodLevel     = rec.lodLevel;
            slot.flags        = rec.flags;
            slot.diffuseScale = (rec.flags & wxl::host::capture::kNativeM2InstHasDiffuseScale) ? rec.diffuseScale : 255u;
            slot.fadeAlpha    = (rec.flags & wxl::host::capture::kNativeM2InstHasFadeAlpha) ? rec.fadeAlpha : 255u;
            std::memcpy(slot.worldRow0, rec.worldRow0, sizeof(slot.worldRow0));
            std::memcpy(slot.worldRow1, rec.worldRow1, sizeof(slot.worldRow1));
            std::memcpy(slot.worldRow2, rec.worldRow2, sizeof(slot.worldRow2));
            slot.boundsValid = false;
        }
    }

    void M2Renderer::ClearInstances() noexcept {
        m_slots.clear();
        m_activeSlotCount = 0u;
        m_animOverrides.clear();
        m_unanchoredSteadySlots.clear();
        m_splitAnims.clear();
        m_boneOverrides.clear();
        m_submeshVisMasks.clear();
        m_texOverrides.clear();
        m_modelTints.clear();
        ClearPhysicsStates();
        m_animSystem.ClearCache();
    }

    void M2Renderer::UpsertSubmeshVisibility(std::span<const wxl::host::capture::NativeM2SubmeshVisRecord> records) {
        for (const wxl::host::capture::NativeM2SubmeshVisRecord& rec : records) {
            if (rec.slotId >= kMaxSlots) {
                continue;
            }
            if ((rec.flags & wxl::host::capture::kNativeM2SubmeshVisAllVisible) != 0u) {
                m_submeshVisMasks.erase(rec.slotId);
            } else {
                SetInstanceSubmeshMask(rec.slotId, rec.mask);
            }
        }
    }

    void M2Renderer::SetInstanceSubmeshMask(uint32_t slotId, const uint64_t (&mask)[4]) {
        if (slotId >= kMaxSlots) {
            return;
        }
        SubmeshVisMask m{};
        std::memcpy(m.words, mask, sizeof(m.words));
        if (m.IsAllVisible()) {
            m_submeshVisMasks.erase(slotId);
            return;
        }
        m_submeshVisMasks[slotId] = m;
    }

    void M2Renderer::SetInstanceSubmeshMask(uint32_t slotId, uint64_t maskLo, uint64_t maskHi) {
        const uint64_t full[4] = { maskLo, maskHi, ~0ull, ~0ull };
        SetInstanceSubmeshMask(slotId, full);
    }

    void M2Renderer::ClearInstanceSubmeshMask(uint32_t slotId) noexcept {
        m_submeshVisMasks.erase(slotId);
    }

    M2DrawStats M2Renderer::DrawOpaque(VkCommandBuffer cmd,
                                       uint32_t frameSlot,
                                       const M2DrawContext& ctx,
                                       std::span<const uint64_t> visibleBits) {
        M2DrawStats stats;
        AnchorSteadyAnimClock(ctx.animTimeMs);
        if (!cmd || !m_device || !m_allocator || !m_bindless || !m_cache ||
            visibleBits.empty() || m_slots.empty() || ctx.colorView == VK_NULL_HANDLE) {
            return stats;
        }

        if (!CollectAndCullVisibleSlots(visibleBits, ctx, false, stats)) {
            return stats;
        }

        // Select distance LODs and group surviving instances by (modelKey, submeshMask, lodIndex, isFading).
        m_groupIndex.clear();
        m_drawnModelKeys.clear();
        for (ModelGroup& g : m_groups) {
            g.entries.clear();
        }
        uint32_t usedGroups        = 0u;
        uint32_t totalIndirects    = 0u;
        uint32_t totalGpuInstances = 0u;

        auto pushGroupEntry = [&](uint64_t modelKey,
                                  const GpuM2Model* model,
                                  uint8_t lodIdx,
                                  bool isFading,
                                  SubmeshVisMask visMask,
                                  bool hasCustomMask,
                                  uint32_t slotId,
                                  uint8_t fadeFactor,
                                  uint8_t invert) {
            const auto& opaqueDraws      = model->lods[lodIdx].opaqueDraws;
            uint32_t    visibleDrawCount = static_cast<uint32_t>(opaqueDraws.size());
            if (hasCustomMask) {
                visibleDrawCount = 0u;
                for (const GpuM2OpaqueDraw& od : opaqueDraws) {
                    if (visMask.IsVisible(od.submeshIndex)) {
                        ++visibleDrawCount;
                    }
                }
                if (visibleDrawCount == 0u) {
                    return;
                }
            }

            GroupKey gKey{};
            gKey.modelKey = modelKey;
            std::memcpy(gKey.mask, visMask.words, sizeof(gKey.mask));
            gKey.lodIndex = lodIdx;
            gKey.isFading = isFading ? 1u : 0u;
            auto [it, inserted] = m_groupIndex.emplace(gKey, usedGroups);
            if (inserted) {
                if (usedGroups == m_groups.size()) {
                    m_groups.emplace_back();
                }
                ModelGroup& grp   = m_groups[usedGroups];
                grp.model         = model;
                grp.lodIndex      = lodIdx;
                grp.isFading      = isFading;
                grp.hasCustomMask = hasCustomMask;
                grp.visMask       = visMask;
                grp.entries.clear();
                totalIndirects += visibleDrawCount;
                ++usedGroups;
            }
            m_groups[it->second].entries.push_back({ slotId, fadeFactor, invert });
            ++totalGpuInstances;
        };

        const bool anyCustomMasks = !m_submeshVisMasks.empty();
        for (const uint32_t soaIdx : m_cullResult.indices) {
            const uint32_t      slotId = m_cullSlotIds[soaIdx];
            const InstanceSlot& slot   = m_slots[slotId];
            const GpuM2Model*   model  = m_cache->Get(slot.modelKey);
            if (!model || model->lods.empty()) {
                continue;
            }

            SubmeshVisMask visMask{};
            bool           hasCustomMask = false;
            if (anyCustomMasks) {
                if (auto vmIt = m_submeshVisMasks.find(slotId); vmIt != m_submeshVisMasks.end()) {
                    visMask       = vmIt->second;
                    hasCustomMask = !visMask.IsAllVisible();
                }
            }

            M2LodSelection sel{ 0u, 0u, 0u };
            if (!hasCustomMask && ctx.enableLod && model->lods.size() > 1u) {
                const float dx   = slot.worldCenter[0] - ctx.cameraPos[0];
                const float dy   = slot.worldCenter[1] - ctx.cameraPos[1];
                const float dz   = slot.worldCenter[2] - ctx.cameraPos[2];
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                sel = SelectM2Lod(dist, slot.worldRadius, static_cast<uint32_t>(model->lods.size()), ctx.lodConfig);
                if (sel.primaryLod >= model->lods.size() || model->lods[sel.primaryLod].opaqueDraws.empty()) {
                    sel = { 0u, 0u, 0u };
                } else if (sel.IsCrossFading() &&
                           (sel.secondaryLod >= model->lods.size() || model->lods[sel.secondaryLod].opaqueDraws.empty())) {
                    sel.secondaryLod = sel.primaryLod;
                    sel.fadeFactor   = 0u;
                }
            }

            const bool alphaFading = (slot.fadeAlpha < 255u);
            if (sel.IsCrossFading()) {
                pushGroupEntry(slot.modelKey, model, sel.primaryLod, true, visMask, hasCustomMask, slotId, sel.fadeFactor, 0u);
                pushGroupEntry(slot.modelKey, model, sel.secondaryLod, true, visMask, hasCustomMask, slotId, sel.fadeFactor, 1u);
                ++stats.crossFadeInstances;
            } else {
                pushGroupEntry(slot.modelKey, model, sel.primaryLod, alphaFading, visMask, hasCustomMask, slotId, 0u, 0u);
            }
            ++stats.lodDraws[sel.primaryLod & 3u];
            m_drawnModelKeys.insert(slot.modelKey);
        }
        if (totalIndirects == 0u || totalGpuInstances == 0u) {
            return stats;
        }
        stats.modelsDrawn = static_cast<uint32_t>(m_drawnModelKeys.size());

        const PipelineSet* pipeSet = EnsurePipelines(ctx.colorFormat, ctx.depthFormat);
        if (!pipeSet) {
            return stats;
        }

        FrameBuffers&   fb = m_frameBuffers[frameSlot % core::kMaxFramesInFlight];
        PassDynamicData dyn;
        if (!UploadPassDynamicBuffers(fb, usedGroups, ctx, totalGpuInstances, totalIndirects, stats, dyn)) {
            return stats;
        }

        double camX = 0.0, camY = 0.0, camZ = 0.0;
        const uint64_t frameUniformAddr = WriteFrameUniforms(fb, ctx, camX, camY, camZ);

        // Compact M2GpuInstance[] per model and emit VkDrawIndexedIndirectCommand[] from pre-filtered opaqueDraws.
        for (uint32_t v = 0u; v < kPipelineVariants; ++v) {
            m_variantDraws[v].clear();
        }
        auto* instDst = static_cast<M2GpuInstance*>(fb.instances.mapped);
        auto* cmdDst  = static_cast<VkDrawIndexedIndirectCommand*>(fb.indirect.mapped);

        for (uint32_t g = 0u; g < usedGroups; ++g) {
            ModelGroup&       group = m_groups[g];
            const GpuM2Model* model = group.model;
            if (!model || group.lodIndex >= model->lods.size() || group.entries.empty()) {
                continue;
            }
            const auto& opaqueDraws = model->lods[group.lodIndex].opaqueDraws;
            if (opaqueDraws.empty()) {
                continue;
            }

            group.firstInstance        = fb.instanceCursor;
            group.instanceCount        = static_cast<uint32_t>(group.entries.size());
            bool groupNeedsAlphaTest   = group.isFading;

            for (const GroupEntry& ge : group.entries) {
                PackGpuInstance(m_slots[ge.slotId], ge.slotId, group.lodIndex, ge.lodFade, ge.lodInvert,
                                camX, camY, camZ, dyn, instDst[fb.instanceCursor++], nullptr, &groupNeedsAlphaTest);
            }

            for (const GpuM2OpaqueDraw& od : opaqueDraws) {
                if (group.hasCustomMask && !group.visMask.IsVisible(od.submeshIndex)) {
                    continue;
                }
                const uint32_t                cmdIdx = fb.indirectCursor++;
                VkDrawIndexedIndirectCommand& ic     = cmdDst[cmdIdx];
                ic.indexCount    = od.indexCount;
                ic.instanceCount = group.instanceCount;
                ic.firstIndex    = od.firstIndex;
                ic.vertexOffset  = 0;
                ic.firstInstance = 0u;

                const uint8_t  targetVariant = groupNeedsAlphaTest ? static_cast<uint8_t>(od.variant | 2u) : od.variant;
                const uint32_t matSlot       = (od.materialSlotIndex != 0xFFFFu)
                                                   ? (static_cast<uint32_t>(od.materialSlotIndex) + 1u)
                                                   : core::kNoSlot;
                m_variantDraws[targetVariant].push_back({
                    model,
                    group.firstInstance,
                    od.batchIndex,
                    matSlot,
                    static_cast<uint64_t>(cmdIdx) * sizeof(VkDrawIndexedIndirectCommand),
                });
            }
        }

        FlushPassBuffers(fb, true, dyn);

        bool        hasDepth = false;
        const auto& vk       = m_device->Vk();
        BeginDynamicPass(cmd, ctx, hasDepth);

        const VkDeviceSize zeroOffset = 0u;
        for (uint32_t v = 0u; v < kPipelineVariants; ++v) {
            if (m_variantDraws[v].empty()) {
                continue;
            }
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSet->pipelines[v]);
            const GpuM2Model* boundModel = nullptr;

            for (const DrawItem& item : m_variantDraws[v]) {
                if (item.model != boundModel) {
                    boundModel = item.model;
                    vk.vkCmdBindVertexBuffers(cmd, 0u, 1u, &boundModel->vertexBuffer.handle, &zeroOffset);
                    vk.vkCmdBindIndexBuffer(cmd, boundModel->indexBuffer.handle, 0u, VK_INDEX_TYPE_UINT32);
                }
                M2Push push{};
                push.frameAddr        = frameUniformAddr;
                push.instanceAddr     = fb.instances.address + static_cast<uint64_t>(item.firstInstance) * sizeof(M2GpuInstance);
                push.batchAddr        = boundModel->batchBuffer.address;
                push.batchIndex       = item.batchIndex;
                push.dummySlot        = ctx.dummySlot;
                push.dummySamplerSlot = ctx.dummySamplerSlot;
                push.flags            = ctx.flipClipY ? kPushFlagFlipClipY : 0u;
                push.materialSlot     = item.materialSlot;
                vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0u, sizeof(push), &push);
                vk.vkCmdDrawIndexedIndirect(cmd, fb.indirect.handle, item.indirectOffset, 1u,
                                            sizeof(VkDrawIndexedIndirectCommand));
                ++stats.indirectDraws;
            }
        }

        vk.vkCmdEndRendering(cmd);
        return stats;
    }

} // namespace wxl::vulkan::render::m2
