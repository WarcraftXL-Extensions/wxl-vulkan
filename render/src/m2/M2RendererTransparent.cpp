/// Sorted transparent M2 pass (blendMode 2..6) for M2Renderer with SIMD culling and back-to-front ordering.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "m2/M2RendererInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    using namespace detail;

    namespace {

        /// Computes the world-space sort point for a transparent submesh from its local sortCenter or instance center.
        void ComputeSortPoint(const float row0[4],
                              const float row1[4],
                              const float row2[4],
                              const float worldCenter[3],
                              const float localSortCenter[3],
                              float outPos[3]) noexcept {
            const bool hasLocal = (localSortCenter[0] != 0.0f || localSortCenter[1] != 0.0f || localSortCenter[2] != 0.0f);
            if (!hasLocal) {
                outPos[0] = worldCenter[0];
                outPos[1] = worldCenter[1];
                outPos[2] = worldCenter[2];
                return;
            }
            outPos[0] = row0[0] * localSortCenter[0] + row0[1] * localSortCenter[1] + row0[2] * localSortCenter[2] + row0[3];
            outPos[1] = row1[0] * localSortCenter[0] + row1[1] * localSortCenter[1] + row1[2] * localSortCenter[2] + row1[3];
            outPos[2] = row2[0] * localSortCenter[0] + row2[1] * localSortCenter[1] + row2[2] * localSortCenter[2] + row2[3];
        }

    } // namespace

    M2DrawStats M2Renderer::DrawTransparent(VkCommandBuffer cmd,
                                            uint32_t frameSlot,
                                            const M2DrawContext& ctx,
                                            std::span<const uint64_t> visibleBits) {
        M2DrawStats stats;
        AnchorSteadyAnimClock(ctx.animTimeMs);
        if (!cmd || !m_device || !m_allocator || !m_bindless || !m_cache ||
            visibleBits.empty() || m_slots.empty() || ctx.colorView == VK_NULL_HANDLE) {
            return stats;
        }

        if (!CollectAndCullVisibleSlots(visibleBits, ctx, true, stats)) {
            return stats;
        }

        // Group surviving transparent instances by (modelKey, lodIndex) to reuse animation/texture/material passes.
        m_groupIndex.clear();
        m_drawnModelKeys.clear();
        for (ModelGroup& g : m_groups) {
            g.entries.clear();
        }
        uint32_t   usedGroups        = 0u;
        uint32_t   totalGpuInstances = 0u;
        const bool anyCustomMasks    = !m_submeshVisMasks.empty();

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

            uint8_t lodIdx = 0u;
            if (!hasCustomMask && ctx.enableLod && model->lods.size() > 1u) {
                const float dx   = slot.worldCenter[0] - ctx.cameraPos[0];
                const float dy   = slot.worldCenter[1] - ctx.cameraPos[1];
                const float dz   = slot.worldCenter[2] - ctx.cameraPos[2];
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const M2LodSelection sel =
                    SelectM2Lod(dist, slot.worldRadius, static_cast<uint32_t>(model->lods.size()), ctx.lodConfig);
                if (sel.primaryLod < model->lods.size() && !model->lods[sel.primaryLod].transparentDraws.empty()) {
                    lodIdx = sel.primaryLod;
                }
            }

            GroupKey gKey{};
            gKey.modelKey = slot.modelKey;
            gKey.lodIndex = lodIdx;
            gKey.isFading = 0u;
            std::memcpy(gKey.mask, visMask.words, sizeof(gKey.mask));
            auto [it, inserted] = m_groupIndex.emplace(gKey, usedGroups);
            if (inserted) {
                if (usedGroups == m_groups.size()) {
                    m_groups.emplace_back();
                }
                ModelGroup& grp   = m_groups[usedGroups];
                grp.model         = model;
                grp.lodIndex      = lodIdx;
                grp.isFading      = false;
                grp.hasCustomMask = hasCustomMask;
                grp.visMask       = visMask;
                grp.entries.clear();
                ++usedGroups;
            }
            m_groups[it->second].entries.push_back({ slotId, 0u, 0u });
            ++totalGpuInstances;
            ++stats.lodDraws[lodIdx & 3u];
            m_drawnModelKeys.insert(slot.modelKey);
        }
        if (totalGpuInstances == 0u) {
            return stats;
        }
        stats.modelsDrawn = static_cast<uint32_t>(m_drawnModelKeys.size());

        const PipelineSet* pipeSet = EnsurePipelines(ctx.colorFormat, ctx.depthFormat);
        if (!pipeSet) {
            return stats;
        }

        FrameBuffers&   fb = m_frameBuffers[frameSlot % core::kMaxFramesInFlight];
        PassDynamicData dyn;
        if (!UploadPassDynamicBuffers(fb, usedGroups, ctx, totalGpuInstances, 0u, stats, dyn)) {
            return stats;
        }

        double camX = 0.0, camY = 0.0, camZ = 0.0;
        const uint64_t frameUniformAddr = WriteFrameUniforms(fb, ctx, camX, camY, camZ);

        // Upload M2GpuInstance records and collect visible transparent draws, skipping alpha <= 1e-4.
        m_transparentDraws.clear();
        auto*              instDst            = static_cast<M2GpuInstance*>(fb.instances.mapped);
        constexpr uint32_t kFloatsPerMaterial = sizeof(M2GpuMaterialState) / sizeof(float);

        for (uint32_t g = 0u; g < usedGroups; ++g) {
            const ModelGroup& group = m_groups[g];
            const GpuM2Model* model = group.model;
            if (!model || group.lodIndex >= model->lods.size() || group.entries.empty()) {
                continue;
            }
            const auto& transpDraws = model->lods[group.lodIndex].transparentDraws;

            for (const GroupEntry& ge : group.entries) {
                const InstanceSlot& slot      = m_slots[ge.slotId];
                const uint32_t      gpuInstId = fb.instanceCursor++;
                uint32_t            localMat  = core::kNoSlot;
                PackGpuInstance(slot, ge.slotId, group.lodIndex, 0u, 0u,
                                camX, camY, camZ, dyn, instDst[gpuInstId], &localMat, nullptr);

                for (const GpuM2TransparentDraw& td : transpDraws) {
                    if (group.hasCustomMask && !group.visMask.IsVisible(td.submeshIndex)) {
                        continue;
                    }
                    if (td.blendMode < 2u || td.blendMode > 6u) {
                        continue;
                    }
                    if (td.materialSlotIndex != 0xFFFFu && localMat != core::kNoSlot) {
                        const size_t alphaIdx =
                            static_cast<size_t>(localMat + 1u + td.materialSlotIndex) * kFloatsPerMaterial + 3u;
                        if (alphaIdx < m_passMaterialData.size() && m_passMaterialData[alphaIdx] <= 1.0e-4f) {
                            continue;
                        }
                    }

                    float sortPos[3] = {};
                    ComputeSortPoint(slot.worldRow0, slot.worldRow1, slot.worldRow2,
                                     slot.worldCenter, td.sortCenter, sortPos);
                    const float   dx     = sortPos[0] - ctx.cameraPos[0];
                    const float   dy     = sortPos[1] - ctx.cameraPos[1];
                    const float   dz     = sortPos[2] - ctx.cameraPos[2];
                    const float   distSq = dx * dx + dy * dy + dz * dz;
                    const uint8_t twoS   = ((td.materialFlags & 0x04u) != 0u) ? 1u : 0u;
                    const uint8_t dTest  = ((td.materialFlags & 0x08u) == 0u) ? 1u : 0u;
                    const uint8_t pIdx   = static_cast<uint8_t>((td.blendMode - 2u) * 2u + twoS);

                    m_transparentDraws.push_back({
                        model,
                        gpuInstId,
                        td.firstIndex,
                        td.indexCount,
                        td.batchIndex,
                        (td.materialSlotIndex != 0xFFFFu) ? (static_cast<uint32_t>(td.materialSlotIndex) + 1u) : core::kNoSlot,
                        pIdx,
                        dTest,
                        td.priorityPlane,
                        distSq,
                    });
                }
            }
        }

        if (m_transparentDraws.empty()) {
            return stats;
        }

        // Sort back-to-front by (priorityPlane ascending, cameraDistSq descending).
        std::sort(m_transparentDraws.begin(), m_transparentDraws.end(),
                  [](const TransparentDrawItem& a, const TransparentDrawItem& b) noexcept {
                      if (a.priorityPlane != b.priorityPlane) {
                          return a.priorityPlane < b.priorityPlane;
                      }
                      return a.camDistSq > b.camDistSq;
                  });

        FlushPassBuffers(fb, false, dyn);

        bool        hasDepth = false;
        const auto& vk       = m_device->Vk();
        BeginDynamicPass(cmd, ctx, hasDepth);

        const VkDeviceSize zeroOffset   = 0u;
        const GpuM2Model*  boundModel   = nullptr;
        uint32_t           boundPipeIdx = UINT32_MAX;
        uint32_t           boundDTest   = UINT32_MAX;

        for (const TransparentDrawItem& item : m_transparentDraws) {
            if (item.pipeIndex != boundPipeIdx) {
                boundPipeIdx = item.pipeIndex;
                vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeSet->transparentPipelines[boundPipeIdx]);
            }
            const uint32_t wantDTest = (hasDepth && item.depthTest != 0u) ? 1u : 0u;
            if (wantDTest != boundDTest) {
                boundDTest = wantDTest;
                vk.vkCmdSetDepthTestEnable(cmd, wantDTest ? VK_TRUE : VK_FALSE);
            }
            if (item.model != boundModel) {
                boundModel = item.model;
                vk.vkCmdBindVertexBuffers(cmd, 0u, 1u, &boundModel->vertexBuffer.handle, &zeroOffset);
                vk.vkCmdBindIndexBuffer(cmd, boundModel->indexBuffer.handle, 0u, VK_INDEX_TYPE_UINT32);
            }

            M2Push push{};
            push.frameAddr        = frameUniformAddr;
            push.instanceAddr     = fb.instances.address + static_cast<uint64_t>(item.gpuInstance) * sizeof(M2GpuInstance);
            push.batchAddr        = boundModel->batchBuffer.address;
            push.batchIndex       = item.batchIndex;
            push.dummySlot        = ctx.dummySlot;
            push.dummySamplerSlot = ctx.dummySamplerSlot;
            push.flags            = ctx.flipClipY ? kPushFlagFlipClipY : 0u;
            push.materialSlot     = item.materialSlot;
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0u, sizeof(push), &push);
            vk.vkCmdDrawIndexed(cmd, item.indexCount, 1u, item.firstIndex, 0, 0u);
            ++stats.indirectDraws;
        }

        vk.vkCmdEndRendering(cmd);
        return stats;
    }

} // namespace wxl::vulkan::render::m2
