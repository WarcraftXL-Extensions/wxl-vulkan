/// Ring flushing, reset, and periodic telemetry for the native M2 bridge, and its state singletons. The per-instance
/// delta records the flush sends are queued by NativeM2InstanceDeltas.cpp.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2State.hpp"

#include <windows.h>

#include <algorithm>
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
