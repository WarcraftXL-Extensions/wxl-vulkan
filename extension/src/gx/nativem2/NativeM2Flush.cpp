/// Delta queueing, ring flushing, reset, and periodic telemetry for the native M2 bridge.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2State.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace cap = wxl::host::capture;
namespace gxc = wxl::vulkan::extension::gx::capture;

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

    BridgeState& State()
    {
        static auto* s = new BridgeState();
        return *s;
    }

    BridgeGlobals& Globals()
    {
        static BridgeGlobals g;
        return g;
    }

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

    void FlushPassInternal(bool isIndoor, bool isTransparent, bool endPass)
    {
        BridgeGlobals& g = Globals();
        if (ThreadIdFast() != g.mainThread) return;
        BridgeState&       st = State();
        LightingPassState& lp = isTransparent ? st.lightingPass1 : st.lightingPass0;
        if (endPass)
        {
            g.activePass       = -1;
            st.prevWasBypassed = false;
        }
        if (isTransparent)
        {
            g.hasPass1Pending.store(false, std::memory_order_relaxed);
        }
        RecordPrevLightingPeaks(lp);

        if (st.pendingClear)
        {
            size_t bytes = 0;
            if (gxc::NativeM2Clear(&bytes))
            {
                st.pendingClear = false;
                st.ringBytes += bytes;
            }
        }

        const bool anyVisible = AnyBucketHasVisibleBits(lp);
        if (!anyVisible && st.pendingModels.empty() && st.pendingUpserts.empty() &&
            st.pendingSubmeshVis.empty() && st.pendingAnim.empty() && st.pendingSplitAnim.empty() &&
            st.pendingBoneOverrides.empty() && st.pendingTexOverrides.empty() && st.pendingModelTints.empty())
        {
            BeginLightingPass(lp);
            return;
        }

        if (!st.pendingModels.empty())
        {
            std::vector<std::string_view> texViews;
            for (const PendingModel& pm : st.pendingModels)
            {
                texViews.clear();
                texViews.reserve(pm.texturePaths.size());
                for (const std::string& tp : pm.texturePaths)
                {
                    texViews.push_back(tp);
                }
                size_t bytes = 0;
                if (gxc::NativeM2Model(pm.modelKey, pm.m2Path, nullptr, 0u,
                                       texViews.empty() ? nullptr : texViews.data(),
                                       static_cast<uint16_t>(texViews.size()), &bytes))
                {
                    st.ringBytes += bytes;
                }
            }
            st.pendingModels.clear();
        }

        auto flushChunked = [&](auto& vec, uint32_t maxPerChunk, auto&& emitFn, uint32_t& counter) {
            if (vec.empty()) return;
            size_t at = 0;
            while (at < vec.size())
            {
                const uint32_t batchCount = static_cast<uint32_t>(
                    (std::min<size_t>)(vec.size() - at, maxPerChunk));
                size_t bytes = 0;
                if (emitFn(vec.data() + at, batchCount, &bytes))
                {
                    st.ringBytes += bytes;
                    counter += batchCount;
                }
                at += batchCount;
            }
            vec.clear();
        };

        flushChunked(st.pendingUpserts, cap::kNativeM2MaxInstancesPerChunk, gxc::NativeM2Instances, st.upsertsEmitted);
        flushChunked(st.pendingSubmeshVis, cap::kNativeM2MaxSubmeshVisPerChunk, gxc::NativeM2SubmeshVis, st.submeshVisEmitted);
        flushChunked(st.pendingAnim, cap::kNativeM2MaxAnimPerChunk, gxc::NativeM2Anim, st.animSyncEmitted);
        flushChunked(st.pendingSplitAnim, cap::kNativeM2MaxSplitAnimPerChunk, gxc::NativeM2SplitAnim, st.splitAnimEmitted);

        if (!st.pendingBoneOverrides.empty())
        {
            for (const PendingBoneOverrideBatch& batch : st.pendingBoneOverrides)
            {
                size_t bytes = 0;
                if (gxc::NativeM2BoneOverrides(batch.slotId,
                                               batch.entries.empty() ? nullptr : batch.entries.data(),
                                               static_cast<uint16_t>(batch.entries.size()), &bytes))
                {
                    st.ringBytes += bytes;
                    ++st.boneOvEmitted;
                }
            }
            st.pendingBoneOverrides.clear();
        }

        if (!st.pendingTexOverrides.empty())
        {
            st.texOvEmitted += FlushPendingTexOverrides(st.pendingTexOverrides, st.ringBytes);
        }

        flushChunked(st.pendingModelTints, cap::kNativeM2MaxModelTintPerChunk, gxc::NativeM2ModelTint, st.modelTintsEmitted);

        if (anyVisible)
        {
            const int      debugTint  = g.debugTint.load(std::memory_order_relaxed);
            const uint32_t debugFlags = (debugTint == 2) ? cap::kNativeM2DrawDebugTintMode
                                      : (debugTint == 1) ? cap::kNativeM2DrawDebugTintViolet
                                                         : 0u;
            const uint32_t passFlags  = isTransparent ? cap::kNativeM2DrawTransparent : 0u;
            const uint32_t animTimeMs = st.hasPassAnimTime ? st.passAnimTimeMs : GetTickCount();

            for (uint32_t b = 0u; b < lp.bucketCount; ++b)
            {
                LightingBucket& bucket = lp.buckets[b];
                if (!bucket.used || !bucket.hasVisibleBits)
                {
                    continue;
                }
                size_t wordCount = bucket.visibleBits.size();
                while (wordCount > 0u && bucket.visibleBits[wordCount - 1u] == 0ull)
                {
                    --wordCount;
                }
                if (wordCount > 0u)
                {
                    cap::NativeM2DrawHeader hdr = bucket.hasLighting ? bucket.lighting : cap::NativeM2DrawHeader{};
                    if (bucket.isIndoor || isIndoor)
                    {
                        hdr.flags |= cap::kNativeM2DrawIndoor;
                    }
                    hdr.flags     |= cap::kNativeM2DrawHasAnimTime | debugFlags | passFlags;
                    hdr.animTimeMs = animTimeMs;
                    hdr.wordCount  = static_cast<uint32_t>(wordCount);
                    size_t bytes   = 0;
                    if (gxc::NativeM2Draw(hdr, bucket.visibleBits.data(), &bytes))
                    {
                        st.ringBytes += bytes;
                        ++(isTransparent ? st.transpFlushes : st.drawFlushes);
                    }
                }
            }
        }
        BeginLightingPass(lp);
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail

namespace wxl::vulkan::extension::gx::nativem2
{
    void FlushPass1BeforeDx9Draw()
    {
        detail::BridgeGlobals& g = detail::Globals();
        if (!g.hasPass1Pending.load(std::memory_order_relaxed) ||
            g.activePass != 1 ||
            detail::ThreadIdFast() != g.mainThread)
        {
            return;
        }
        g.hasPass1Pending.store(false, std::memory_order_relaxed);
        detail::FlushPassInternal(detail::State().pass1IsIndoor, true, false);
    }

    void Reset()
    {
        detail::BridgeGlobals& g = detail::Globals();
        if (detail::ThreadIdFast() != g.mainThread) return;
        g.hasPass1Pending.store(false, std::memory_order_relaxed);
        detail::BridgeState& st = detail::State();
        st.sharedCache.clear();
        st.registeredModels.clear();
        st.instances.clear();
        st.pendingModels.clear();
        st.pendingUpserts.clear();
        st.pendingSubmeshVis.clear();
        st.pendingAnim.clear();
        st.pendingSplitAnim.clear();
        st.pendingBoneOverrides.clear();
        st.pendingTexOverrides.clear();
        st.pendingModelTints.clear();
        detail::ClearLightingPass(st.lightingPass0, true);
        detail::ClearLightingPass(st.lightingPass1, true);
        st.pass1IsIndoor   = false;
        st.nextSlotId      = 0u;
        st.passSerial      = 0u;
        st.prevWasBypassed = false;

        size_t bytes = 0;
        if (gxc::NativeM2Clear(&bytes))
        {
            st.pendingClear = false;
            st.ringBytes += bytes;
        }
        else
        {
            st.pendingClear = true;
        }
    }

    std::string Roll(const char* when)
    {
        detail::BridgeState& st = detail::State();
        if (st.bypassedCalls == 0u && st.drawBatchBypassed == 0u && st.transpBypassed == 0u &&
            st.drawFlushes == 0u && st.transpFlushes == 0u && st.modelsQueued == 0u)
        {
            return {};
        }
        const uint32_t totalFlushes = st.drawFlushes + st.transpFlushes;
        const double   bytesPerDraw = totalFlushes ? (static_cast<double>(st.ringBytes) / totalFlushes) : 0.0;
        std::string line = std::format(
            "gx native m2 ({}): models {}, instances {}, Doodad bypassed {} ({} insts, {} fb), DrawBatch bypassed {} (transp {}, {} fb), "
            "rej[blend={} attach={} splitProc={} submeshVis={} replTex={} extAnim={} bones={}], "
            "flushes {} (transp {}), upserts {}, vis {}, anim {}, split {}, boneOv {}, texOv {}, tint {}, prev settled {}, ring {:.1f} B/draw ({:.1f} KiB)",
            when ? when : "periodic",
            st.registeredModels.size(), st.instances.size(),
            st.bypassedCalls, st.bypassedInsts, st.fallbackCalls,
            st.drawBatchBypassed, st.transpBypassed, st.drawBatchFallback,
            st.rejBlendOrMat, st.rejAttach, st.rejSplitOrProc, st.rejSubmeshVis,
            st.rejCounts[static_cast<uint8_t>(detail::RejectReason::ReplTex)],
            st.rejCounts[static_cast<uint8_t>(detail::RejectReason::ExtAnim)],
            st.rejCounts[static_cast<uint8_t>(detail::RejectReason::Bones)],
            st.drawFlushes, st.transpFlushes, st.upsertsEmitted, st.submeshVisEmitted, st.animSyncEmitted,
            st.splitAnimEmitted, st.boneOvEmitted, st.texOvEmitted, st.modelTintsEmitted,
            st.prevSettled, bytesPerDraw, static_cast<double>(st.ringBytes) / 1024.0);
        st.bypassedCalls     = 0u;
        st.bypassedInsts     = 0u;
        st.drawBatchBypassed = 0u;
        st.drawBatchFallback = 0u;
        st.transpBypassed    = 0u;
        st.transpFlushes     = 0u;
        st.prevSettled       = 0u;
        st.fallbackCalls     = 0u;
        st.drawFlushes       = 0u;
        st.ringBytes         = 0u;
        st.modelsQueued      = 0u;
        st.upsertsEmitted    = 0u;
        st.submeshVisEmitted = 0u;
        st.animSyncEmitted   = 0u;
        st.texOvEmitted      = 0u;
        st.splitAnimEmitted  = 0u;
        st.boneOvEmitted     = 0u;
        st.modelTintsEmitted = 0u;
        std::memset(st.rejCounts, 0, sizeof(st.rejCounts));
        st.rejSplitOrProc    = 0u;
        st.rejSubmeshVis     = 0u;
        st.rejAttach         = 0u;
        st.rejBlendOrMat     = 0u;
        return line;
    }

} // namespace wxl::vulkan::extension::gx::nativem2
