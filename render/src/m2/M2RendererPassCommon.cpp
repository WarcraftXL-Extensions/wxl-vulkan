/// Shared per-pass helpers for M2Renderer: visibility culling, camera-relative uniforms,
/// instance packing, dynamic buffer uploads, and Dynamic Rendering setup.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "m2/M2RendererInternal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    using namespace detail;

    namespace {

        /// Converts one linear RGB component in [0, 1] to sRGB.
        float LinearToSrgbChannel(float c) noexcept {
            if (!(c > 0.0f) || !std::isfinite(c)) {
                return 0.0f;
            }
            if (c >= 1.0f) {
                return 1.0f;
            }
            return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
        }

        /// Multiplies two row-major 4x4 matrices in double precision.
        void MulMat44(const float a[16], const float b[16], float out[16]) noexcept {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        s += static_cast<double>(a[r * 4 + k]) * static_cast<double>(b[k * 4 + c]);
                    }
                    out[r * 4 + c] = static_cast<float>(s);
                }
            }
        }

        /// Normalizes a 3D vector, falling back to +Z when degenerate or non-finite.
        void Normalize3(const float in[3], float out[3]) noexcept {
            const float lenSq = in[0] * in[0] + in[1] * in[1] + in[2] * in[2];
            if (lenSq > 1.0e-12f && std::isfinite(lenSq)) {
                const float inv = 1.0f / std::sqrt(lenSq);
                out[0] = in[0] * inv;
                out[1] = in[1] * inv;
                out[2] = in[2] * inv;
            } else {
                out[0] = 0.0f;
                out[1] = 0.0f;
                out[2] = 1.0f;
            }
        }

        /// Computes a tight world-space AABB from local M2 bounds and transposed 3x4 affine rows (Arvo method).
        void ComputeWorldBounds(const GpuM2Model& model,
                                const float row0[4],
                                const float row1[4],
                                const float row2[4],
                                float outMin[3],
                                float outMax[3]) noexcept {
            float lMin[3] = { model.boundingBoxMin[0], model.boundingBoxMin[1], model.boundingBoxMin[2] };
            float lMax[3] = { model.boundingBoxMax[0], model.boundingBoxMax[1], model.boundingBoxMax[2] };

            const bool degenerate = !(lMax[0] > lMin[0] || lMax[1] > lMin[1] || lMax[2] > lMin[2]);
            if (degenerate) {
                const float r = (model.boundingSphereRadius > 0.1f && std::isfinite(model.boundingSphereRadius))
                                    ? model.boundingSphereRadius
                                    : 4.0f;
                lMin[0] = lMin[1] = lMin[2] = -r;
                lMax[0] = lMax[1] = lMax[2] = r;
            }

            const float cx = 0.5f * (lMin[0] + lMax[0]);
            const float cy = 0.5f * (lMin[1] + lMax[1]);
            const float cz = 0.5f * (lMin[2] + lMax[2]);
            const float ex = 0.5f * std::fabs(lMax[0] - lMin[0]);
            const float ey = 0.5f * std::fabs(lMax[1] - lMin[1]);
            const float ez = 0.5f * std::fabs(lMax[2] - lMin[2]);

            const float wcx = row0[0] * cx + row0[1] * cy + row0[2] * cz + row0[3];
            const float wcy = row1[0] * cx + row1[1] * cy + row1[2] * cz + row1[3];
            const float wcz = row2[0] * cx + row2[1] * cy + row2[2] * cz + row2[3];

            const float wex = std::fabs(row0[0]) * ex + std::fabs(row0[1]) * ey + std::fabs(row0[2]) * ez;
            const float wey = std::fabs(row1[0]) * ex + std::fabs(row1[1]) * ey + std::fabs(row1[2]) * ez;
            const float wez = std::fabs(row2[0]) * ex + std::fabs(row2[1]) * ey + std::fabs(row2[2]) * ez;

            outMin[0] = wcx - wex;
            outMin[1] = wcy - wey;
            outMin[2] = wcz - wez;
            outMax[0] = wcx + wex;
            outMax[1] = wcy + wey;
            outMax[2] = wcz + wez;
        }

        inline uint64_t MakeSlotLodKey(uint32_t slotId, uint8_t lodIdx) noexcept {
            return (static_cast<uint64_t>(slotId) << 8u) | static_cast<uint64_t>(lodIdx);
        }

    } // namespace

    void M2Renderer::ComputeSlotWorldBounds(InstanceSlot& slot, const GpuM2Model& model) noexcept {
        ComputeWorldBounds(model, slot.worldRow0, slot.worldRow1, slot.worldRow2, slot.worldMin, slot.worldMax);
        ComputeWorldCenterRadius(slot.worldMin, slot.worldMax, slot.worldCenter, slot.worldRadius);
        slot.boundsValid = true;
    }

    void M2Renderer::AnchorSteadyAnimClock(uint32_t sceneTimeMs) noexcept {
        if (m_unanchoredSteadySlots.empty()) {
            return;
        }
        for (uint32_t slotId : m_unanchoredSteadySlots) {
            if (auto it = m_animOverrides.find(slotId);
                it != m_animOverrides.end() && it->second.steadyRate && !it->second.hasBaseSceneTime) {
                it->second.baseSceneTimeMs  = sceneTimeMs;
                it->second.hasBaseSceneTime = true;
            }
        }
        m_unanchoredSteadySlots.clear();
    }

    bool M2Renderer::CollectAndCullVisibleSlots(std::span<const uint64_t> visibleBits,
                                                const M2DrawContext& ctx,
                                                bool transparentPass,
                                                M2DrawStats& stats) {
        m_cullBounds.Clear();
        m_cullSlotIds.clear();
        m_cullResult.Clear();

        for (size_t wIdx = 0u; wIdx < visibleBits.size(); ++wIdx) {
            uint64_t word = visibleBits[wIdx];
            if (word == 0ull) {
                continue;
            }
            const uint32_t baseSlot = static_cast<uint32_t>(wIdx * 64u);
            while (word != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                word &= (word - 1ull);
                const uint32_t slotId = baseSlot + bit;
                if (slotId >= m_slots.size()) {
                    continue;
                }
                InstanceSlot& slot = m_slots[slotId];
                if (!slot.active || slot.fadeAlpha == 0u) {
                    continue;
                }
                const GpuM2Model* model = m_cache->Get(slot.modelKey);
                if (!model) {
                    ++stats.pendingInstances;
                    continue;
                }
                if (model->lods.empty() || model->vertexCount == 0u || model->indexCount == 0u || !model->batchBuffer.handle) {
                    continue;
                }
                const bool hasDraws = transparentPass ? !model->lods[0].transparentDraws.empty()
                                                      : !model->lods[0].opaqueDraws.empty();
                if (!hasDraws) {
                    continue;
                }
                if (!slot.boundsValid) {
                    ComputeSlotWorldBounds(slot, *model);
                }

                world::WorldBounds wb;
                std::memcpy(wb.min, slot.worldMin, sizeof(wb.min));
                std::memcpy(wb.max, slot.worldMax, sizeof(wb.max));
                // Union Follow 3D armor bounds with their parent body bounds so skinned armor never pops at screen edges.
                if (const auto spIt = m_splitAnims.find(slotId);
                    spIt != m_splitAnims.end() && spIt->second.followParent &&
                    spIt->second.followParentSlot < m_slots.size()) {
                    InstanceSlot& pSlot = m_slots[spIt->second.followParentSlot];
                    if (pSlot.active) {
                        if (!pSlot.boundsValid) {
                            if (const GpuM2Model* pModel = m_cache->Get(pSlot.modelKey)) {
                                ComputeSlotWorldBounds(pSlot, *pModel);
                            }
                        }
                        if (pSlot.boundsValid) {
                            for (int a = 0; a < 3; ++a) {
                                wb.min[a] = (std::min)(wb.min[a], pSlot.worldMin[a]);
                                wb.max[a] = (std::max)(wb.max[a], pSlot.worldMax[a]);
                            }
                        }
                    }
                }
                m_cullBounds.Push(static_cast<world::EntityHandle>(slotId), world::VisibilityBits::Visible, wb);
                m_cullSlotIds.push_back(slotId);
            }
        }

        stats.visibleSlots = static_cast<uint32_t>(m_cullBounds.Count());
        if (stats.visibleSlots == 0u) {
            return false;
        }

        float viewProj[16] = {};
        MulMat44(ctx.view, ctx.proj, viewProj);
        const world::Frustum frustum = world::Frustum::FromViewProjection(viewProj, true);
        world::CullVisible(m_cullBounds, frustum, world::VisibilityBits::Visible, world::VisibilityBits::Culled, m_cullResult);

        stats.drawnInstances  = static_cast<uint32_t>(m_cullResult.indices.size());
        stats.culledInstances = stats.visibleSlots - stats.drawnInstances;
        return stats.drawnInstances > 0u;
    }

    bool M2Renderer::UploadPassDynamicBuffers(FrameBuffers& fb,
                                              uint32_t usedGroups,
                                              const M2DrawContext& ctx,
                                              uint32_t neededInstances,
                                              uint32_t neededIndirects,
                                              M2DrawStats& stats,
                                              PassDynamicData& out) {
        if (fb.frameSerial != ctx.frameSerial) {
            fb.uniformCursor     = 0u;
            fb.instanceCursor    = 0u;
            fb.indirectCursor    = 0u;
            fb.boneCursor        = 0u;
            fb.texOverrideCursor = 0u;
            fb.materialCursor    = 0u;
            fb.frameSerial       = ctx.frameSerial;
        }

        out.animRes          = EvaluatePassAnimations(usedGroups, ctx);
        const uint32_t fB    = static_cast<uint32_t>(m_followBoneArena.size());
        out.totalPassBones   = out.animRes.totalBones + fB;
        out.texOvWords       = BuildPassTexOverrides(usedGroups, ctx, fb.texOverrideCursor);
        out.matCount         = EvaluatePassMaterials(usedGroups, ctx, fb.materialCursor);
        stats.animatedInstances = static_cast<uint32_t>(m_animJobs.size() + m_followJobs.size());
        stats.uploadedBones     = out.totalPassBones;

        if (!EnsureFrameBuffers(fb, fb.uniformCursor + 1u, fb.instanceCursor + neededInstances,
                                fb.indirectCursor + neededIndirects, fb.boneCursor + out.totalPassBones,
                                fb.texOverrideCursor + out.texOvWords, fb.materialCursor + out.matCount, m_defaultFrames)) {
            return false;
        }

        out.bonePassBase = 0u;
        if (out.totalPassBones > 0u && fb.bones.mapped) {
            out.bonePassBase = fb.boneCursor;
            auto* boneDst    = static_cast<animation::BoneMat3x4*>(fb.bones.mapped) + out.bonePassBase;
            if (out.animRes.totalBones > 0u) {
                std::memcpy(boneDst, out.animRes.boneArena.data(),
                            static_cast<size_t>(out.animRes.totalBones) * sizeof(animation::BoneMat3x4));
            }
            if (fB > 0u) {
                std::memcpy(boneDst + out.animRes.totalBones, m_followBoneArena.data(),
                            static_cast<size_t>(fB) * sizeof(animation::BoneMat3x4));
            }
            fb.boneCursor += out.totalPassBones;
        }

        if (out.texOvWords > 0u && fb.texOverrides.mapped) {
            std::memcpy(static_cast<uint32_t*>(fb.texOverrides.mapped) + fb.texOverrideCursor,
                        m_passTexOverrides.data(),
                        static_cast<size_t>(out.texOvWords) * sizeof(uint32_t));
            fb.texOverrideCursor += out.texOvWords;
        }

        if (out.matCount > 0u && fb.materials.mapped) {
            std::memcpy(static_cast<M2GpuMaterialState*>(fb.materials.mapped) + fb.materialCursor,
                        m_passMaterialData.data(),
                        static_cast<size_t>(out.matCount) * sizeof(M2GpuMaterialState));
            fb.materialCursor += out.matCount;
        }
        return true;
    }

    uint64_t M2Renderer::WriteFrameUniforms(FrameBuffers& fb,
                                            const M2DrawContext& ctx,
                                            double& outCamX,
                                            double& outCamY,
                                            double& outCamZ) {
        M2FrameUniforms u = {};
        outCamX           = static_cast<double>(ctx.cameraPos[0]);
        outCamY           = static_cast<double>(ctx.cameraPos[1]);
        outCamZ           = static_cast<double>(ctx.cameraPos[2]);
        float viewRel[16] = {};
        std::memcpy(viewRel, ctx.view, sizeof(viewRel));
        viewRel[12] = static_cast<float>(outCamX * static_cast<double>(ctx.view[0]) +
                                         outCamY * static_cast<double>(ctx.view[4]) +
                                         outCamZ * static_cast<double>(ctx.view[8]) +
                                         static_cast<double>(ctx.view[12]));
        viewRel[13] = static_cast<float>(outCamX * static_cast<double>(ctx.view[1]) +
                                         outCamY * static_cast<double>(ctx.view[5]) +
                                         outCamZ * static_cast<double>(ctx.view[9]) +
                                         static_cast<double>(ctx.view[13]));
        viewRel[14] = static_cast<float>(outCamX * static_cast<double>(ctx.view[2]) +
                                         outCamY * static_cast<double>(ctx.view[6]) +
                                         outCamZ * static_cast<double>(ctx.view[10]) +
                                         static_cast<double>(ctx.view[14]));
        viewRel[15] = static_cast<float>(outCamX * static_cast<double>(ctx.view[3]) +
                                         outCamY * static_cast<double>(ctx.view[7]) +
                                         outCamZ * static_cast<double>(ctx.view[11]) +
                                         static_cast<double>(ctx.view[15]));
        float viewProjRel[16] = {};
        MulMat44(viewRel, ctx.proj, viewProjRel);

        std::memcpy(u.view, viewRel, sizeof(u.view));
        std::memcpy(u.proj, ctx.proj, sizeof(u.proj));
        std::memcpy(u.viewProj, viewProjRel, sizeof(u.viewProj));
        u.cameraPos[0] = ctx.cameraPos[0];
        u.cameraPos[1] = ctx.cameraPos[1];
        u.cameraPos[2] = ctx.cameraPos[2];
        Normalize3(ctx.sunDir, u.sunDir);
        for (int c = 0; c < 3; ++c) {
            u.sunColor[c]     = ctx.colorsAreLinear ? LinearToSrgbChannel(ctx.sunColor[c]) : ctx.sunColor[c];
            u.directColor[c]  = ctx.colorsAreLinear ? LinearToSrgbChannel(ctx.directColor[c]) : ctx.directColor[c];
            u.ambientColor[c] = ctx.colorsAreLinear ? LinearToSrgbChannel(ctx.ambientColor[c]) : ctx.ambientColor[c];
            u.fogColor[c]     = ctx.fogColorIsLinear ? LinearToSrgbChannel(ctx.fogColor[c]) : ctx.fogColor[c];
        }
        u.directColor[3]   = 1.0f;
        u.ambientColor[3]  = 1.0f;
        u.fogParams[0]     = ctx.fogStart;
        u.fogParams[1]     = ctx.fogEnd;
        u.fogParams[2]     = (ctx.fogDensity > 1.0e-4f) ? ctx.fogDensity : 1.0f;
        u.fogParams[3]     = ctx.farClip;
        u.lightsAddr       = ctx.lightsAddr;
        u.lightCount       = ctx.lightCount;
        const uint32_t dt  = (std::min<uint32_t>)(ctx.debugTintMode, 2u);
        u.flags            = (ctx.flipClipY ? kPushFlagFlipClipY : 0u) |
                             ((ctx.fogEnd > ctx.fogStart) ? kFrameFlagHasFog : 0u) |
                             (ctx.sunDirIsViewSpace ? kFrameFlagViewSun : 0u) |
                             (dt << kFrameFlagDebugTintShift);
        u.bonesAddr        = (fb.boneCursor > 0u) ? fb.bones.address : 0u;
        u.boneCount        = fb.boneCursor;
        u.padBones         = 0u;
        u.texOverridesAddr = (fb.texOverrideCursor > 0u) ? fb.texOverrides.address : 0u;
        u.texOverrideWords = fb.texOverrideCursor;
        u.padTexOverrides  = 0u;
        u.materialsAddr    = (fb.materialCursor > 0u) ? fb.materials.address : 0u;
        u.materialCount    = fb.materialCursor;
        u.padMaterials     = 0u;

        const uint64_t uniformOffsetBytes = fb.uniformCursor * kUniformBlockBytes;
        std::memcpy(static_cast<uint8_t*>(fb.uniforms.mapped) + uniformOffsetBytes, &u, sizeof(u));
        const uint64_t frameUniformAddr = fb.uniforms.address + uniformOffsetBytes;
        ++fb.uniformCursor;
        return frameUniformAddr;
    }

    void M2Renderer::PackGpuInstance(const InstanceSlot& slot,
                                     uint32_t slotId,
                                     uint8_t lodIndex,
                                     uint8_t lodFade,
                                     uint8_t lodInvert,
                                     double camX,
                                     double camY,
                                     double camZ,
                                     const PassDynamicData& dyn,
                                     detail::M2GpuInstance& dst,
                                     uint32_t* outLocalMat,
                                     bool* outHasHiddenOpaque) const noexcept {
        std::memcpy(dst.worldRow0, slot.worldRow0, sizeof(dst.worldRow0));
        std::memcpy(dst.worldRow1, slot.worldRow1, sizeof(dst.worldRow1));
        std::memcpy(dst.worldRow2, slot.worldRow2, sizeof(dst.worldRow2));
        dst.worldRow0[3] = static_cast<float>(static_cast<double>(slot.worldRow0[3]) - camX);
        dst.worldRow1[3] = static_cast<float>(static_cast<double>(slot.worldRow1[3]) - camY);
        dst.worldRow2[3] = static_cast<float>(static_cast<double>(slot.worldRow2[3]) - camZ);

        dst.materialBase = core::kNoSlot;
        if (outLocalMat) {
            *outLocalMat = core::kNoSlot;
        }
        if (dyn.matCount > 0u) {
            const uint64_t matKey = MakeSlotLodKey(slotId, lodIndex);
            if (const auto mIt = m_slotLodMatBase.find(matKey); mIt != m_slotLodMatBase.end()) {
                dst.materialBase = mIt->second;
            }
            if (outLocalMat) {
                if (const auto lIt = m_slotLodMatLocal.find(matKey); lIt != m_slotLodMatLocal.end()) {
                    *outLocalMat = lIt->second;
                }
            }
            if (outHasHiddenOpaque && !*outHasHiddenOpaque && m_slotLodHasHiddenOpaque.contains(matKey)) {
                *outHasHiddenOpaque = true;
            }
        }

        const uint32_t lodBits = static_cast<uint32_t>(lodIndex & 3u) << 25u;
        dst.flagsAndScale      = static_cast<uint32_t>(slot.fadeAlpha) |
                                 (static_cast<uint32_t>(slot.diffuseScale) << 8u) |
                                 (static_cast<uint32_t>(lodFade) << 16u) |
                                 (static_cast<uint32_t>(lodInvert & 1u) << 24u) |
                                 lodBits;

        dst.texOverrideMeta = core::kNoSlot;
        if (dyn.texOvWords > 0u) {
            if (const auto ovIt = m_slotTexOverrideMeta.find(slotId); ovIt != m_slotTexOverrideMeta.end()) {
                dst.texOverrideMeta = ovIt->second;
            }
        }

        dst.boneBaseOffset = core::kNoSlot;
        if (dyn.totalPassBones > 0u) {
            if (const auto fIt = m_slotFollowBoneOff.find(slotId); fIt != m_slotFollowBoneOff.end()) {
                dst.boneBaseOffset = dyn.bonePassBase + fIt->second;
            } else if (const auto jobIt = m_slotAnimJobIdx.find(slotId);
                       jobIt != m_slotAnimJobIdx.end() && jobIt->second < dyn.animRes.jobBoneOffsets.size()) {
                const uint32_t relOff = dyn.animRes.jobBoneOffsets[jobIt->second];
                if (relOff != animation::M2AnimationSystem::kNoBoneOffset) {
                    dst.boneBaseOffset = dyn.bonePassBase + relOff;
                }
            }
        }
    }

    void M2Renderer::FlushPassBuffers(FrameBuffers& fb, bool hasIndirects, const PassDynamicData& dyn) {
        m_allocator->Flush(fb.uniforms);
        m_allocator->Flush(fb.instances);
        if (hasIndirects) {
            m_allocator->Flush(fb.indirect);
        }
        if (dyn.totalPassBones > 0u) {
            m_allocator->Flush(fb.bones);
        }
        if (dyn.texOvWords > 0u) {
            m_allocator->Flush(fb.texOverrides);
        }
        if (dyn.matCount > 0u) {
            m_allocator->Flush(fb.materials);
        }
    }

    void M2Renderer::BeginDynamicPass(VkCommandBuffer cmd, const M2DrawContext& ctx, bool& outHasDepth) {
        const auto& vk = m_device->Vk();

        VkRenderingAttachmentInfo colorAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView   = ctx.colorView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
        colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        outHasDepth           = (ctx.depthView != VK_NULL_HANDLE);
        const bool hasStencil = outHasDepth && ctx.hasStencil && FormatHasStencil(ctx.depthFormat);

        VkRenderingAttachmentInfo depthAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depthAtt.imageView   = ctx.depthView;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
        depthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea           = ctx.renderArea;
        ri.layerCount           = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments    = &colorAtt;
        ri.pDepthAttachment     = outHasDepth ? &depthAtt : nullptr;
        ri.pStencilAttachment   = hasStencil ? &depthAtt : nullptr;

        vk.vkCmdBeginRendering(cmd, &ri);
        m_bindless->Bind(cmd);
        vk.vkCmdSetViewport(cmd, 0u, 1u, &ctx.viewport);
        vk.vkCmdSetScissor(cmd, 0u, 1u, &ctx.scissor);

        if (hasStencil) {
            vk.vkCmdSetStencilTestEnable(cmd, VK_TRUE);
            vk.vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                 VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
            vk.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
            vk.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, ctx.stencilRef & 0xFFu);
        } else {
            vk.vkCmdSetStencilTestEnable(cmd, VK_FALSE);
            vk.vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                 VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
            vk.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
            vk.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
        }
    }

} // namespace wxl::vulkan::render::m2
