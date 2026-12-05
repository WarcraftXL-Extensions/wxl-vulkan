// SPDX-License-Identifier: GPL-3.0-or-later
/// Per-instance delta queueing for the native M2 bridge: instance registration and transform upserts, submesh
/// visibility, animation, split-body and bone override, model tint and texture override records.

#include "gx/nativem2/NativeM2State.hpp"

#include <windows.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace cap = wxl::host::capture;

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        /// Emits a delta M2SV record only when the instance's 256-bit submesh visibility mask changes.
        void QueueDeltaSubmeshVis(InstanceEntry& inst, const SampledSubmeshVis& vis, BridgeState& st)
        {
            if (vis.allVisible)
            {
                if (inst.hasCustomSubmeshVis)
                {
                    cap::NativeM2SubmeshVisRecord rec{};
                    rec.slotId = inst.slotId;
                    rec.flags  = cap::kNativeM2SubmeshVisAllVisible;
                    for (uint64_t& w : rec.mask) w = ~0ull;
                    st.pendingSubmeshVis.push_back(rec);
                    inst.hasCustomSubmeshVis = false;
                    for (uint64_t& w : inst.submeshMask) w = ~0ull;
                }
                return;
            }
            if (!inst.hasCustomSubmeshVis ||
                std::memcmp(inst.submeshMask, vis.mask, sizeof(inst.submeshMask)) != 0)
            {
                cap::NativeM2SubmeshVisRecord rec{};
                rec.slotId = inst.slotId;
                rec.flags  = 0u;
                std::memcpy(rec.mask, vis.mask, sizeof(rec.mask));
                st.pendingSubmeshVis.push_back(rec);
                inst.hasCustomSubmeshVis = true;
                std::memcpy(inst.submeshMask, vis.mask, sizeof(inst.submeshMask));
            }
        }

        /// Emits a delta M2AN record when sequence, blend, or predicted steady-rate timing diverges.
        void QueueDeltaAnimState(InstanceEntry& inst,
                                 const SampledAnimState& anim,
                                 uint32_t sceneTimeMs,
                                 BridgeState& st)
        {
            cap::NativeM2AnimRecord rec{};
            rec.slotId       = inst.slotId;
            rec.seqIndex     = anim.seqIndex;
            rec.prevSeqIndex = anim.hasBlend ? anim.prevSeqIndex : 0u;
            rec.timeMs       = anim.timeMs;
            rec.prevTimeMs   = anim.hasBlend ? anim.prevTimeMs : 0u;
            rec.blendWeight  = anim.hasBlend ? anim.blendWeight : 0.0f;
            rec.flags        = static_cast<uint8_t>(cap::kNativeM2AnimUseCustomTime |
                                                    (anim.hasBlend ? cap::kNativeM2AnimHasBlend : 0u));

            if (FilterAnimRecord(inst.animTracker, sceneTimeMs, rec))
            {
                st.pendingAnim.push_back(rec);
            }
        }

        /// Emits delta M2SB and M2BO records when split-body, Follow-parent, or procedural bone overrides change.
        void QueueDeltaExtendedAnim(InstanceEntry& inst,
                                    const SampledAnimState* anim,
                                    bool isFollow,
                                    uint32_t followParentSlot,
                                    BridgeState& st)
        {
            const bool hasUpper = (anim != nullptr && anim->hasUpperTrack);
            if (!hasUpper && !isFollow)
            {
                if (inst.hasSplitAnim)
                {
                    cap::NativeM2SplitAnimRecord clr{};
                    clr.slotId = inst.slotId;
                    clr.flags  = cap::kNativeM2SplitClear;
                    st.pendingSplitAnim.push_back(clr);
                    inst.hasSplitAnim = false;
                    inst.lastSplit    = {};
                }
            }
            else
            {
                cap::NativeM2SplitAnimRecord rec{};
                rec.slotId           = inst.slotId;
                rec.followParentSlot = isFollow ? followParentSlot : 0u;
                if (hasUpper)
                {
                    rec.upperSeqIndex     = anim->upperSeqIndex;
                    rec.upperPrevSeqIndex = anim->upperHasBlend ? anim->upperPrevSeqIndex : 0u;
                    rec.upperTimeMs       = anim->upperTimeMs;
                    rec.upperPrevTimeMs   = anim->upperHasBlend ? anim->upperPrevTimeMs : 0u;
                    rec.upperBlendWeight  = anim->upperHasBlend ? anim->upperBlendWeight : 0.0f;
                    std::memcpy(rec.upperBoneMask, anim->upperBoneMask, sizeof(rec.upperBoneMask));
                }
                rec.flags = static_cast<uint8_t>(
                    (hasUpper ? cap::kNativeM2SplitHasUpper : 0u) |
                    ((hasUpper && anim->upperHasBlend) ? cap::kNativeM2SplitUpperHasBlend : 0u) |
                    (isFollow ? cap::kNativeM2SplitFollowParent : 0u));
                const bool unchanged = inst.hasSplitAnim &&
                                       inst.lastSplit.flags == rec.flags &&
                                       inst.lastSplit.followParentSlot == rec.followParentSlot &&
                                       inst.lastSplit.upperSeqIndex == rec.upperSeqIndex &&
                                       inst.lastSplit.upperPrevSeqIndex == rec.upperPrevSeqIndex &&
                                       inst.lastSplit.upperTimeMs == rec.upperTimeMs &&
                                       inst.lastSplit.upperPrevTimeMs == rec.upperPrevTimeMs &&
                                       std::fabs(inst.lastSplit.upperBlendWeight - rec.upperBlendWeight) < 1.0e-3f &&
                                       std::memcmp(inst.lastSplit.upperBoneMask, rec.upperBoneMask,
                                                   sizeof(rec.upperBoneMask)) == 0;
                if (!unchanged)
                {
                    inst.hasSplitAnim = true;
                    inst.lastSplit    = rec;
                    st.pendingSplitAnim.push_back(rec);
                }
            }

            const bool hasProc = (anim != nullptr && !anim->procBones.empty());
            if (!hasProc)
            {
                if (inst.hasProcBones)
                {
                    st.pendingBoneOverrides.push_back({ inst.slotId, {} });
                    inst.hasProcBones  = false;
                    inst.procBonesHash = 0u;
                }
            }
            else if (!inst.hasProcBones || inst.procBonesHash != anim->procBonesHash)
            {
                st.pendingBoneOverrides.push_back({ inst.slotId, anim->procBones });
                inst.hasProcBones  = true;
                inst.procBonesHash = anim->procBonesHash;
            }
        }
    } // namespace

    void QueueDeltaModelTint(InstanceEntry& inst, const PendingModelTint& tint, BridgeState& st)
    {
        if (!tint.hasCustom)
        {
            if (inst.hasModelTint)
            {
                cap::NativeM2ModelTintRecord clr{};
                clr.slotId     = inst.slotId;
                clr.flags      = cap::kNativeM2TintClear;
                clr.diffuse[0] = clr.diffuse[1] = clr.diffuse[2] = 1.0f;
                st.pendingModelTints.push_back(clr);
                inst.hasModelTint   = false;
                inst.lastDiffuse[0] = inst.lastDiffuse[1] = inst.lastDiffuse[2] = 1.0f;
                inst.lastEmissive[0] = inst.lastEmissive[1] = inst.lastEmissive[2] = 0.0f;
            }
            return;
        }
        const bool unchanged = inst.hasModelTint &&
                               std::fabs(inst.lastDiffuse[0] - tint.diffuse[0]) < 1.0e-3f &&
                               std::fabs(inst.lastDiffuse[1] - tint.diffuse[1]) < 1.0e-3f &&
                               std::fabs(inst.lastDiffuse[2] - tint.diffuse[2]) < 1.0e-3f &&
                               std::fabs(inst.lastEmissive[0] - tint.emissive[0]) < 1.0e-3f &&
                               std::fabs(inst.lastEmissive[1] - tint.emissive[1]) < 1.0e-3f &&
                               std::fabs(inst.lastEmissive[2] - tint.emissive[2]) < 1.0e-3f;
        if (!unchanged)
        {
            cap::NativeM2ModelTintRecord rec{};
            rec.slotId = inst.slotId;
            rec.flags  = 0u;
            std::memcpy(rec.diffuse, tint.diffuse, sizeof(rec.diffuse));
            std::memcpy(rec.emissive, tint.emissive, sizeof(rec.emissive));
            st.pendingModelTints.push_back(rec);
            inst.hasModelTint = true;
            std::memcpy(inst.lastDiffuse, tint.diffuse, sizeof(inst.lastDiffuse));
            std::memcpy(inst.lastEmissive, tint.emissive, sizeof(inst.lastEmissive));
        }
    }

    void EmitNativeModelInstance(const void* model,
                                 uint64_t modelKey,
                                 LightingPassState& lp,
                                 uint32_t bucketIdx,
                                 uint8_t batchDiffuseScale,
                                 uint8_t fadeAlpha,
                                 const float (&worldC44)[16],
                                 const SampledSubmeshVis& submeshVis,
                                 const PendingModelTint& modelTint,
                                 const SampledAnimState* animState,
                                 const SampledTexOverrides* texOverrides,
                                 bool isFollow,
                                 uint32_t followParentSlot,
                                 BridgeState& st)
    {
        cap::NativeM2InstanceRecord rec{};
        rec.lodLevel     = 0u;
        rec.flags        = cap::kNativeM2InstActive | cap::kNativeM2InstHasDiffuseScale | cap::kNativeM2InstHasFadeAlpha;
        rec.diffuseScale = batchDiffuseScale;
        rec.fadeAlpha    = fadeAlpha;
        rec.modelKey     = modelKey;
        cap::PackNativeM2Matrix(worldC44, rec);

        auto           inIt    = st.instances.find(model);
        InstanceEntry* instPtr = nullptr;
        if (inIt == st.instances.end())
        {
            const uint32_t slotId = st.nextSlotId++;
            rec.slotId            = slotId;
            InstanceEntry fresh{};
            fresh.slotId       = slotId;
            fresh.lastSeenPass = st.passSerial;
            StoreTransformSnapshot(fresh.lastTransform, rec);
            instPtr = &st.instances.emplace(model, fresh).first->second;
            st.pendingUpserts.push_back(rec);
        }
        else
        {
            instPtr               = &inIt->second;
            instPtr->lastSeenPass = st.passSerial;
            if (!IsTransformWithinEpsilon(instPtr->lastTransform, rec))
            {
                rec.slotId = instPtr->slotId;
                StoreTransformSnapshot(instPtr->lastTransform, rec);
                st.pendingUpserts.push_back(rec);
            }
        }

        QueueDeltaSubmeshVis(*instPtr, submeshVis, st);
        QueueDeltaModelTint(*instPtr, modelTint, st);
        if (animState)
        {
            const uint32_t sceneTimeMs = st.hasPassAnimTime ? st.passAnimTimeMs : GetTickCount();
            QueueDeltaAnimState(*instPtr, *animState, sceneTimeMs, st);
        }
        QueueDeltaExtendedAnim(*instPtr, animState, isFollow, followParentSlot, st);
        if (texOverrides)
        {
            QueueDeltaTexOverrides(instPtr->slotId, instPtr->hasTexOverrides, instPtr->texOverridesHash,
                                   *texOverrides, st.pendingTexOverrides);
        }
        MarkBucketVisibleSlot(lp, bucketIdx, instPtr->slotId);
        if (Globals().activePass == 1)
        {
            Globals().hasPass1Pending.store(true, std::memory_order_relaxed);
        }
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
