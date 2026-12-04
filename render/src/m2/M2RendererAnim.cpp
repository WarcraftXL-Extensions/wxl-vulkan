/// Multithreaded M2 animation batch dispatch and per-slot animation override management for M2Renderer.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    void M2Renderer::UpsertAnimStates(std::span<const wxl::host::capture::NativeM2AnimRecord> records) {
        for (const wxl::host::capture::NativeM2AnimRecord& rec : records) {
            if (rec.slotId >= kMaxSlots) {
                continue;
            }
            if ((rec.flags & wxl::host::capture::kNativeM2AnimClear) != 0u) {
                ClearInstanceAnimState(rec.slotId);
                continue;
            }
            M2InstanceAnimState state{};
            state.seqIndex         = rec.seqIndex;
            state.timeMs           = rec.timeMs;
            state.useCustomTime    = (rec.flags & wxl::host::capture::kNativeM2AnimUseCustomTime) != 0u;
            state.loopSequence     = (rec.flags & wxl::host::capture::kNativeM2AnimLoopSequence) != 0u;
            state.steadyRate       = (rec.flags & wxl::host::capture::kNativeM2AnimSteadyRate) != 0u;
            state.hasBaseSceneTime = false;
            if ((rec.flags & wxl::host::capture::kNativeM2AnimHasBlend) != 0u && std::isfinite(rec.blendWeight)) {
                state.prevSeqIndex = rec.prevSeqIndex;
                state.prevTimeMs   = rec.prevTimeMs;
                state.blendWeight  = std::clamp(rec.blendWeight, 0.0f, 1.0f);
            }
            SetInstanceAnimState(rec.slotId, state);
        }
    }

    void M2Renderer::SetInstanceAnimState(uint32_t slotId, const M2InstanceAnimState& state) {
        if (slotId >= kMaxSlots) {
            return;
        }
        auto it = m_animOverrides.find(slotId);
        if (it != m_animOverrides.end()) {
            const M2InstanceAnimState& prev = it->second;
            if (prev.seqIndex != state.seqIndex || prev.prevSeqIndex != state.prevSeqIndex ||
                (prev.blendWeight > 0.0f) != (state.blendWeight > 0.0f)) {
                m_animSystem.EvictSlot(slotId);
            }
            it->second = state;
        } else {
            m_animOverrides.emplace(slotId, state);
            m_animSystem.EvictSlot(slotId);
        }
        if (state.steadyRate && !state.hasBaseSceneTime) {
            m_unanchoredSteadySlots.push_back(slotId);
        }
    }

    void M2Renderer::ClearInstanceAnimState(uint32_t slotId) noexcept {
        if (m_animOverrides.erase(slotId) > 0u) {
            m_animSystem.EvictSlot(slotId);
        }
    }

    void M2Renderer::UpsertSplitAnims(std::span<const wxl::host::capture::NativeM2SplitAnimRecord> records) {
        for (const wxl::host::capture::NativeM2SplitAnimRecord& rec : records) {
            if (rec.slotId >= kMaxSlots) {
                continue;
            }
            if ((rec.flags & wxl::host::capture::kNativeM2SplitClear) != 0u) {
                ClearInstanceSplitAnim(rec.slotId);
                continue;
            }
            M2InstanceSplitAnim state{};
            state.hasUpperTrack = (rec.flags & wxl::host::capture::kNativeM2SplitHasUpper) != 0u;
            if (state.hasUpperTrack) {
                state.upperSeqIndex = rec.upperSeqIndex;
                state.upperTimeMs   = rec.upperTimeMs;
                if ((rec.flags & wxl::host::capture::kNativeM2SplitUpperHasBlend) != 0u && std::isfinite(rec.upperBlendWeight)) {
                    state.upperPrevSeqIdx  = rec.upperPrevSeqIndex;
                    state.upperPrevTimeMs  = rec.upperPrevTimeMs;
                    state.upperBlendWeight = std::clamp(rec.upperBlendWeight, 0.0f, 1.0f);
                }
                std::memcpy(state.upperBoneMask, rec.upperBoneMask, sizeof(state.upperBoneMask));
            }
            state.followParent     = (rec.flags & wxl::host::capture::kNativeM2SplitFollowParent) != 0u;
            state.followParentSlot = state.followParent ? rec.followParentSlot : 0u;
            SetInstanceSplitAnim(rec.slotId, state);
        }
    }

    void M2Renderer::SetInstanceSplitAnim(uint32_t slotId, const M2InstanceSplitAnim& state) {
        if (slotId >= kMaxSlots) {
            return;
        }
        if (!state.hasUpperTrack && !state.followParent) {
            ClearInstanceSplitAnim(slotId);
            return;
        }
        m_splitAnims[slotId] = state;
        m_animSystem.EvictSlot(slotId);
    }

    void M2Renderer::ClearInstanceSplitAnim(uint32_t slotId) noexcept {
        if (m_splitAnims.erase(slotId) > 0u) {
            m_animSystem.EvictSlot(slotId);
        }
    }

    void M2Renderer::UpsertBoneOverrides(uint32_t slotId,
                                         std::span<const wxl::host::capture::NativeM2BoneOverrideEntry> entries) {
        if (slotId >= kMaxSlots) {
            return;
        }
        if (entries.empty()) {
            ClearInstanceBoneOverrides(slotId);
            return;
        }
        std::vector<animation::BoneOverride>& dst = m_boneOverrides[slotId];
        dst.resize(entries.size());
        for (size_t i = 0u; i < entries.size(); ++i) {
            dst[i].boneIndex = entries[i].boneIndex;
            dst[i].transform = animation::UnpackMat3x4(entries[i].row0, entries[i].row1, entries[i].row2);
            dst[i].replace   = (entries[i].flags & wxl::host::capture::kNativeM2BoneOverrideReplace) != 0u;
        }
        m_animSystem.EvictSlot(slotId);
    }

    void M2Renderer::ClearInstanceBoneOverrides(uint32_t slotId) noexcept {
        if (m_boneOverrides.erase(slotId) > 0u) {
            m_animSystem.EvictSlot(slotId);
        }
    }

    animation::AnimBatchResult M2Renderer::EvaluatePassAnimations(uint32_t usedGroups, const M2DrawContext& ctx) {
        m_animJobs.clear();
        m_slotAnimJobIdx.clear();
        m_followJobs.clear();
        m_followParentMatIdx.clear();
        m_usedFollowParentMats = 0u;
        m_slotFollowBoneOff.clear();
        m_followBoneArena.clear();
        if (m_cache) {
            m_cache->DrainReadyAnims();
        }

        // Pushes a standard (non-Follow) skeleton evaluation job for slotId.
        auto enqueueSlotJob = [&](uint32_t slotId, const GpuM2Model* model, bool forceOutMats) {
            if (!model || slotId >= m_slots.size() || m_slotAnimJobIdx.contains(slotId)) {
                return;
            }
            const vulkan::m2::M2SkeletonData* skelPtr   = model->hasSkeleton ? &model->skeleton : nullptr;
            const uint32_t                boneCount = animation::ActiveBoneCount(&model->cpuModel, skelPtr);
            if (boneCount == 0u) {
                return;
            }

            const auto ovIt    = m_animOverrides.find(slotId);
            const bool hasOv   = (ovIt != m_animOverrides.end());
            const auto spIt    = m_splitAnims.find(slotId);
            const bool hasSp   = (spIt != m_splitAnims.end() && spIt->second.hasUpperTrack);
            const auto boIt    = m_boneOverrides.find(slotId);
            const bool hasBo   = (boIt != m_boneOverrides.end() && !boIt->second.empty());
            const bool hasPhys = model->physicsRig.valid;
            if (!model->isAnimated && !hasOv && !hasSp && !hasBo && !hasPhys && !forceOutMats) {
                return;
            }

            const InstanceSlot& slot = m_slots[slotId];
            animation::AnimJob  job{};
            job.slotId         = slotId;
            job.model          = &model->cpuModel;
            job.skeleton       = skelPtr;
            job.instanceWorld  = animation::UnpackMat3x4(slot.worldRow0, slot.worldRow1, slot.worldRow2);
            job.enableWindSway = (ctx.windStrength > 1.0e-5f);

            const float dx = slot.worldRow0[3] - ctx.cameraPos[0];
            const float dy = slot.worldRow1[3] - ctx.cameraPos[1];
            const float dz = slot.worldRow2[3] - ctx.cameraPos[2];
            job.distanceSq = dx * dx + dy * dy + dz * dz;

            if (hasOv) {
                const M2InstanceAnimState& ov = ovIt->second;
                job.anim.seqIndex     = ov.seqIndex;
                job.anim.timeMs       = EffectiveAnimTimeMs(ov, ctx.animTimeMs);
                job.anim.prevSeqIndex = ov.prevSeqIndex;
                job.anim.prevTimeMs   = ov.prevTimeMs;
                job.anim.blendWeight  = ov.blendWeight;
                job.anim.globalTimeMs = ctx.animTimeMs;
                job.anim.loopSequence = ov.loopSequence;
                job.forceEvaluate     = ov.forceEval;
            } else {
                job.anim.seqIndex     = 0u;
                job.anim.timeMs       = ctx.animTimeMs;
                job.anim.globalTimeMs = ctx.animTimeMs;
                job.anim.loopSequence = true;
            }

            if (hasSp) {
                const M2InstanceSplitAnim& sp = spIt->second;
                job.hasSecondaryAnim            = true;
                job.secondaryAnim.seqIndex      = sp.upperSeqIndex;
                job.secondaryAnim.timeMs        = sp.upperTimeMs;
                job.secondaryAnim.prevSeqIndex  = sp.upperPrevSeqIdx;
                job.secondaryAnim.prevTimeMs    = sp.upperPrevTimeMs;
                job.secondaryAnim.blendWeight   = sp.upperBlendWeight;
                job.secondaryAnim.globalTimeMs  = ctx.animTimeMs;
                job.secondaryAnim.loopSequence  = false;
                std::memcpy(job.secondaryBoneMask, sp.upperBoneMask, sizeof(job.secondaryBoneMask));
                job.forceEvaluate = true;
            }

            if (hasBo) {
                job.overrides = boIt->second;
            }

            if (hasPhys) {
                job.physicsRig    = &model->physicsRig;
                job.forceEvaluate = true;
            }

            if (forceOutMats) {
                job.forceEvaluate = true;
            }

            // Resolve external (non-inline) .anim views asynchronously without blocking the render thread.
            if (m_cache) {
                bool currJustLoaded = false;
                job.anim.currAnim = m_cache->GetOrRequestAnim(model->modelKey, job.anim.seqIndex,
                                                              ctx.frameSerial, &currJustLoaded);
                if (currJustLoaded) {
                    job.forceEvaluate = true;
                }
                if (job.anim.blendWeight > 0.0f) {
                    bool prevJustLoaded = false;
                    job.anim.prevAnim = m_cache->GetOrRequestAnim(model->modelKey, job.anim.prevSeqIndex,
                                                                  ctx.frameSerial, &prevJustLoaded);
                    if (prevJustLoaded) {
                        job.forceEvaluate = true;
                    }
                }
                if (job.hasSecondaryAnim) {
                    bool upCurrLoaded = false;
                    job.secondaryAnim.currAnim = m_cache->GetOrRequestAnim(model->modelKey, job.secondaryAnim.seqIndex,
                                                                           ctx.frameSerial, &upCurrLoaded);
                    if (upCurrLoaded) {
                        job.forceEvaluate = true;
                    }
                    if (job.secondaryAnim.blendWeight > 0.0f) {
                        bool upPrevLoaded = false;
                        job.secondaryAnim.prevAnim = m_cache->GetOrRequestAnim(model->modelKey, job.secondaryAnim.prevSeqIndex,
                                                                               ctx.frameSerial, &upPrevLoaded);
                        if (upPrevLoaded) {
                            job.forceEvaluate = true;
                        }
                    }
                }
            }

            const uint32_t jobIdx = static_cast<uint32_t>(m_animJobs.size());
            m_animJobs.push_back(job);
            m_slotAnimJobIdx.emplace(slotId, jobIdx);
        };

        // Collect Follow children and standard animated jobs.
        for (uint32_t g = 0u; g < usedGroups; ++g) {
            const ModelGroup& group = m_groups[g];
            const GpuM2Model* model = group.model;
            if (!model || group.entries.empty()) {
                continue;
            }
            const vulkan::m2::M2SkeletonData* skelPtr   = model->hasSkeleton ? &model->skeleton : nullptr;
            const uint32_t                boneCount = animation::ActiveBoneCount(&model->cpuModel, skelPtr);
            if (boneCount == 0u) {
                continue;
            }

            for (const GroupEntry& ge : group.entries) {
                const uint32_t slotId = ge.slotId;
                const auto     spIt   = m_splitAnims.find(slotId);
                if (spIt != m_splitAnims.end() && spIt->second.followParent) {
                    const uint32_t pSlot = spIt->second.followParentSlot;
                    if (pSlot < m_slots.size() && m_slots[pSlot].active && m_cache) {
                        const GpuM2Model* parentModel = m_cache->Get(m_slots[pSlot].modelKey);
                        if (parentModel) {
                            const vulkan::m2::M2SkeletonData* pSkel  = parentModel->hasSkeleton ? &parentModel->skeleton : nullptr;
                            const uint32_t                pBones = animation::ActiveBoneCount(&parentModel->cpuModel, pSkel);
                            if (pBones > 0u) {
                                bool dup = false;
                                for (const FollowChildJob& existing : m_followJobs) {
                                    if (existing.slotId == slotId) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup) {
                                    m_followJobs.push_back({ slotId, pSlot, model, parentModel, 0u, boneCount });
                                    auto [pmIt, ins] = m_followParentMatIdx.emplace(pSlot, m_usedFollowParentMats);
                                    if (ins) {
                                        if (m_usedFollowParentMats == m_followParentMatPool.size()) {
                                            m_followParentMatPool.emplace_back();
                                        }
                                        m_followParentMatPool[m_usedFollowParentMats].resize(pBones);
                                        ++m_usedFollowParentMats;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }
                enqueueSlotJob(slotId, model, false);
            }
        }

        // Ensure every Follow parent is evaluated this pass even if the parent itself was frustum-culled.
        for (const FollowChildJob& fj : m_followJobs) {
            enqueueSlotJob(fj.parentSlotId, fj.parentModel, true);
        }

        if (m_animJobs.empty()) {
            return {};
        }

        // Pre-allocate physics slot entries before binding raw pointers so worker threads run lock-free.
        m_physicsStates.reserve(m_physicsStates.size() + m_animJobs.size());
        for (animation::AnimJob& job : m_animJobs) {
            if (job.physicsRig && job.physicsRig->valid) {
                (void)m_physicsStates[job.slotId];
            }
        }
        for (animation::AnimJob& job : m_animJobs) {
            if (job.physicsRig && job.physicsRig->valid) {
                job.physicsState = PreparePhysicsState(job.slotId, ctx.animTimeMs, job.physicsDtSec);
            }
            if (auto pmIt = m_followParentMatIdx.find(job.slotId); pmIt != m_followParentMatIdx.end()) {
                job.outModelMats  = &m_followParentMatPool[pmIt->second];
                job.forceEvaluate = true;
            }
        }

        animation::AnimBatchParams params{};
        std::memcpy(params.cameraPos, ctx.cameraPos, sizeof(params.cameraPos));
        params.cameraRight[0]   = ctx.view[0]; params.cameraRight[1]   = ctx.view[4]; params.cameraRight[2]   = ctx.view[8];
        params.cameraUp[0]      = ctx.view[1]; params.cameraUp[1]      = ctx.view[5]; params.cameraUp[2]      = ctx.view[9];
        params.cameraForward[0] = ctx.view[2]; params.cameraForward[1] = ctx.view[6]; params.cameraForward[2] = ctx.view[10];
        std::memcpy(params.wind.dir, ctx.windDir, sizeof(params.wind.dir));
        params.wind.strength       = ctx.windStrength;
        params.wind.timeSec        = static_cast<float>(ctx.animTimeMs) * 0.001f;
        params.frameIndex          = ctx.frameSerial;
        params.enableLodThrottling = ctx.enableAnimLod;

        animation::AnimBatchResult res = m_animSystem.EvaluateBatch(m_animJobs, params, ctx.scheduler);
        if (!m_followJobs.empty()) {
            EvaluateFollowChildren(ctx, res.totalBones, params.wind);
        }
        return res;
    }

} // namespace wxl::vulkan::render::m2
