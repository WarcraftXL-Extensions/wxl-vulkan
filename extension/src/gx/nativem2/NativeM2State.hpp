/// Shared bridge state, per-instance delta records, and pass helpers for the native M2 bridge.

#pragma once

#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2DeltaFilter.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"
#include "gx/nativem2/NativeM2Textures.hpp"

#include <intrin.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Tracked host-side state for one active CM2Model instance slot.
    struct InstanceEntry
    {
        uint32_t                             slotId              = 0u;
        TransformSnapshot                    lastTransform       = {};
        uint32_t                             lastSeenPass        = 0u;
        bool                                 hasCustomSubmeshVis = false;
        uint64_t                             submeshMask[4]      = { ~0ull, ~0ull, ~0ull, ~0ull };
        SteadyAnimTracker                    animTracker         = {};
        bool                                 hasSplitAnim        = false;
        wxl::host::capture::NativeM2SplitAnimRecord lastSplit           = {};
        bool                                 hasProcBones        = false;
        uint64_t                             procBonesHash       = 0u;
        bool                                 hasTexOverrides     = false;
        uint64_t                             texOverridesHash    = 0u;
        bool                                 hasModelTint        = false;
        float                                lastDiffuse[3]      = { 1.0f, 1.0f, 1.0f };
        float                                lastEmissive[3]     = { 0.0f, 0.0f, 0.0f };
    };

    /// Sampled diffuse and emissive color tint for one CM2Model instance.
    struct PendingModelTint
    {
        bool  hasCustom   = false;
        float diffuse[3]  = { 1.0f, 1.0f, 1.0f };
        float emissive[3] = { 0.0f, 0.0f, 0.0f };
    };

    /// Queued procedural bone override batch for one slot.
    struct PendingBoneOverrideBatch
    {
        uint32_t                                             slotId = 0u;
        std::vector<wxl::host::capture::NativeM2BoneOverrideEntry>  entries;
    };

    /// Singleton state holding caches, delta queues, lighting buckets, and telemetry counters.
    struct BridgeState
    {
        std::unordered_map<const void*, SharedEntry>   sharedCache;
        std::unordered_set<uint64_t>                   registeredModels;
        std::unordered_map<const void*, InstanceEntry> instances;
        uint32_t                                       nextSlotId = 0u;

        std::vector<PendingModel>                           pendingModels;
        std::vector<wxl::host::capture::NativeM2InstanceRecord>    pendingUpserts;
        std::vector<wxl::host::capture::NativeM2SubmeshVisRecord>  pendingSubmeshVis;
        std::vector<wxl::host::capture::NativeM2AnimRecord>        pendingAnim;
        std::vector<wxl::host::capture::NativeM2SplitAnimRecord>   pendingSplitAnim;
        std::vector<PendingBoneOverrideBatch>               pendingBoneOverrides;
        std::vector<PendingTexOverride>                     pendingTexOverrides;
        std::vector<wxl::host::capture::NativeM2ModelTintRecord>   pendingModelTints;
        std::vector<uint32_t>                               fallbackIndices;
        std::vector<const void*>                            nativeModels;
        std::vector<uint8_t>                                nativeFadeAlphas;
        std::vector<SampledSubmeshVis>                      nativeSubmeshVis;
        std::vector<SampledTexOverrides>                    nativeTexOverrides;
        std::vector<PendingModelTint>                       nativeModelTints;
        bool                                                pendingClear = false;
        uint32_t                                            passSerial   = 0u;

        LightingPassState lightingPass0   = {};
        LightingPassState lightingPass1   = {};
        bool              pass1IsIndoor   = false;
        bool              hasPassAnimTime = false;
        uint32_t          passAnimTimeMs  = 0u;
        bool              prevWasBypassed = false;

        uint32_t bypassedCalls     = 0u;
        uint32_t bypassedInsts     = 0u;
        uint32_t drawBatchBypassed = 0u;
        uint32_t drawBatchFallback = 0u;
        uint32_t transpBypassed    = 0u;
        uint32_t transpFlushes     = 0u;
        uint32_t prevSettled       = 0u;
        uint32_t fallbackCalls     = 0u;
        uint32_t drawFlushes       = 0u;
        uint64_t ringBytes         = 0u;
        uint32_t modelsQueued      = 0u;
        uint32_t upsertsEmitted    = 0u;
        uint32_t submeshVisEmitted = 0u;
        uint32_t animSyncEmitted   = 0u;
        uint32_t texOvEmitted      = 0u;
        uint32_t splitAnimEmitted  = 0u;
        uint32_t boneOvEmitted     = 0u;
        uint32_t modelTintsEmitted = 0u;
        uint32_t rejCounts[8]      = {};
        uint32_t rejSplitOrProc    = 0u;
        uint32_t rejSubmeshVis     = 0u;
        uint32_t rejAttach         = 0u;
        uint32_t rejBlendOrMat     = 0u;
    };

    /// Global bridge control flags and main-thread state shared between detours and flush logic.
    struct BridgeGlobals
    {
        std::atomic<bool> enabled{ false };
        std::atomic<int>  debugTint{ 0 };
        std::atomic<bool> hasPass1Pending{ false };
        uint32_t          mainThread = 0u;
        bool              installed  = false;
        int               activePass = -1; ///< -1 = none, 0 = CM2Scene::Draw(0), 1 = CM2Scene::Draw(1)
    };

    /// Returns the process-wide bridge state singleton.
    BridgeState& State();

    /// Returns the process-wide bridge control globals.
    BridgeGlobals& Globals();

    /// Reads the current Win32 thread ID directly from the x86 TEB.
    inline uint32_t ThreadIdFast() noexcept { return __readfsdword(0x24); }

    /// Returns true if any lighting bucket in @p lp has visible slot bits recorded.
    inline bool AnyBucketHasVisibleBits(const LightingPassState& lp) noexcept
    {
        for (uint32_t i = 0u; i < lp.bucketCount; ++i)
        {
            if (lp.buckets[i].used && lp.buckets[i].hasVisibleBits)
            {
                return true;
            }
        }
        return false;
    }

    /// Marks @p slotId visible in @p bucketIdx while deduplicating across other buckets in @p lp.
    inline void MarkBucketVisibleSlot(LightingPassState& lp, uint32_t bucketIdx, uint32_t slotId)
    {
        const size_t   wordIdx = static_cast<size_t>(slotId >> 6u);
        const uint64_t bitMask = 1ull << (slotId & 63u);

        for (uint32_t b = 0u; b < lp.bucketCount; ++b)
        {
            if (b == bucketIdx) continue;
            const auto& vb = lp.buckets[b].visibleBits;
            if (wordIdx < vb.size() && (vb[wordIdx] & bitMask) != 0ull)
            {
                return;
            }
        }

        LightingBucket& bucket = lp.buckets[bucketIdx];
        if (wordIdx >= bucket.visibleBits.size())
        {
            bucket.visibleBits.resize(wordIdx + 1u, 0ull);
        }
        bucket.visibleBits[wordIdx] |= bitMask;
        bucket.hasVisibleBits = true;
    }

    /// Reads CM2Model diffuse and emissive colors into @p out; returns false if any component is non-finite.
    inline bool SampleModelTint(const void* model, PendingModelTint& out) noexcept
    {
        out = {};
        if (!model) return false;
        float mDif[3] = {}, mEmi[3] = {};
        std::memcpy(mDif, static_cast<const uint8_t*>(model) + kModelDiffuseColorOff, sizeof(mDif));
        std::memcpy(mEmi, static_cast<const uint8_t*>(model) + kModelEmissiveColorOff, sizeof(mEmi));
        for (int c = 0; c < 3; ++c)
        {
            if (!std::isfinite(mDif[c]) || !std::isfinite(mEmi[c]))
            {
                return false;
            }
        }
        out.hasCustom =
            std::fabs(mDif[0] - 1.0f) > 0.005f || std::fabs(mDif[1] - 1.0f) > 0.005f || std::fabs(mDif[2] - 1.0f) > 0.005f ||
            std::fabs(mEmi[0]) > 0.005f || std::fabs(mEmi[1]) > 0.005f || std::fabs(mEmi[2]) > 0.005f;
        std::memcpy(out.diffuse, mDif, sizeof(out.diffuse));
        std::memcpy(out.emissive, mEmi, sizeof(out.emissive));
        return true;
    }

    /// Captures CM2Scene::m_time once per draw pass from @p model's owning scene.
    inline void CaptureSceneAnimTime(const void* model, BridgeState& st) noexcept
    {
        if (!st.hasPassAnimTime && model)
        {
            const void* scene = ReadAt<const void*>(model, kModelSceneOff);
            if (scene)
            {
                st.passAnimTimeMs  = ReadAt<uint32_t>(scene, kSceneTimeOff);
                st.hasPassAnimTime = true;
            }
        }
    }

    /// Emits delta model tint state for @p inst into @p st.
    void QueueDeltaModelTint(InstanceEntry& inst, const PendingModelTint& tint, BridgeState& st);

    /// Registers or delta-updates one native M2 instance and marks its slot visible in @p bucketIdx.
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
                                 BridgeState& st);

    /// Flushes queued model/instance/state deltas and emits per-bucket NativeM2Draw chunks for pass 0 or pass 1.
    void FlushPassInternal(bool isIndoor, bool isTransparent, bool endPass);

} // namespace wxl::vulkan::extension::gx::nativem2::detail
