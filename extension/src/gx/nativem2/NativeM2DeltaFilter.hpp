/// Pure epsilon transform filter and steady-rate animation delta predictor for the native M2 bridge.

#pragma once

#include "wxl/host/capture/NativeM2Types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    inline constexpr float   kTransformRotEps       = 1.0e-4f; ///< rotation/scale noise tolerance per matrix element
    inline constexpr float   kTransformTransEps     = 5.0e-4f; ///< translation tolerance (0.5 mm in world units)
    inline constexpr int32_t kSteadyRateDeltaTolMs  = 4;       ///< per-frame 1x speed matching tolerance (ms)
    inline constexpr int32_t kSteadyRateMaxDriftMs  = 16;      ///< maximum prediction drift before forced resync (ms)
    inline constexpr uint8_t kSteadyRateConfirmHits = 2u;      ///< consecutive 1x frames required to enter steady mode

    /// Last emitted transform snapshot used for epsilon-based delta filtering on M2IN upserts.
    struct TransformSnapshot
    {
        uint64_t modelKey     = 0u;
        uint8_t  diffuseScale = 255u;
        uint8_t  fadeAlpha    = 255u;
        float    worldRow0[4] = {};
        float    worldRow1[4] = {};
        float    worldRow2[4] = {};
    };

    /// Copies modelKey, lighting/fade scalars, and 3x4 affine rows from @p rec into @p dst.
    inline void StoreTransformSnapshot(TransformSnapshot& dst, const wxl::host::capture::NativeM2InstanceRecord& rec) noexcept
    {
        dst.modelKey     = rec.modelKey;
        dst.diffuseScale = rec.diffuseScale;
        dst.fadeAlpha    = rec.fadeAlpha;
        for (int i = 0; i < 4; ++i)
        {
            dst.worldRow0[i] = rec.worldRow0[i];
            dst.worldRow1[i] = rec.worldRow1[i];
            dst.worldRow2[i] = rec.worldRow2[i];
        }
    }

    /// Returns true if @p rec matches @p prev within rotation/scale and translation epsilon tolerances.
    inline bool IsTransformWithinEpsilon(const TransformSnapshot& prev,
                                         const wxl::host::capture::NativeM2InstanceRecord& rec) noexcept
    {
        if (prev.modelKey != rec.modelKey ||
            prev.diffuseScale != rec.diffuseScale ||
            prev.fadeAlpha != rec.fadeAlpha)
        {
            return false;
        }
        auto rowClose = [](const float (&a)[4], const float (&b)[4]) noexcept -> bool {
            return (std::fabs(a[0] - b[0]) <= kTransformRotEps) &&
                   (std::fabs(a[1] - b[1]) <= kTransformRotEps) &&
                   (std::fabs(a[2] - b[2]) <= kTransformRotEps) &&
                   (std::fabs(a[3] - b[3]) <= kTransformTransEps);
        };
        return rowClose(prev.worldRow0, rec.worldRow0) &&
               rowClose(prev.worldRow1, rec.worldRow1) &&
               rowClose(prev.worldRow2, rec.worldRow2);
    }

    /// Per-instance delta predictor that throttles redundant M2AN chunks during steady 1x-rate animations.
    struct SteadyAnimTracker
    {
        bool                            hasSent       = false;
        wxl::host::capture::NativeM2AnimRecord lastSent      = {};
        uint32_t                        lastSentTime  = 0u;
        uint32_t                        lastSentScene = 0u;
        bool                            lastSteady    = false;

        bool     hasObs       = false;
        uint16_t prevObsSeq   = 0u;
        uint32_t prevObsTime  = 0u;
        uint32_t prevObsScene = 0u;
        uint8_t  steadyStreak = 0u;
    };

    /// Evaluates whether @p rec must be emitted onto the ring, setting kNativeM2AnimSteadyRate when applicable.
    /// Updates @p tracker in place and returns true if @p rec should be transmitted.
    inline bool FilterAnimRecord(SteadyAnimTracker& tracker,
                                 uint32_t sceneTimeMs,
                                 wxl::host::capture::NativeM2AnimRecord& rec) noexcept
    {
        namespace cap = wxl::host::capture;
        const bool hasBlend = (rec.flags & cap::kNativeM2AnimHasBlend) != 0u;

        if (hasBlend || !tracker.hasObs || tracker.prevObsSeq != rec.seqIndex)
        {
            tracker.steadyStreak = 0u;
        }
        else
        {
            const int32_t sceneDelta = static_cast<int32_t>(sceneTimeMs - tracker.prevObsScene);
            const int32_t animDelta  = static_cast<int32_t>(rec.timeMs - tracker.prevObsTime);
            if (sceneDelta > 0)
            {
                if (animDelta > 0 && std::abs(animDelta - sceneDelta) <= kSteadyRateDeltaTolMs)
                {
                    if (tracker.steadyStreak < kSteadyRateConfirmHits)
                    {
                        ++tracker.steadyStreak;
                    }
                }
                else
                {
                    tracker.steadyStreak = 0u;
                }
            }
            else if (sceneDelta == 0)
            {
                if (rec.timeMs != tracker.prevObsTime)
                {
                    tracker.steadyStreak = 0u;
                }
            }
            else
            {
                tracker.steadyStreak = 0u;
            }
        }

        tracker.hasObs       = true;
        tracker.prevObsSeq   = rec.seqIndex;
        tracker.prevObsTime  = rec.timeMs;
        tracker.prevObsScene = sceneTimeMs;

        const bool isSteadyNow = (!hasBlend && tracker.steadyStreak >= kSteadyRateConfirmHits);
        if (isSteadyNow)
        {
            rec.flags |= cap::kNativeM2AnimSteadyRate;
        }
        else
        {
            rec.flags &= static_cast<uint8_t>(~cap::kNativeM2AnimSteadyRate);
        }

        if (tracker.hasSent)
        {
            if (tracker.lastSteady)
            {
                if (isSteadyNow &&
                    tracker.lastSent.seqIndex == rec.seqIndex &&
                    tracker.lastSent.flags == rec.flags)
                {
                    const int32_t elapsed = static_cast<int32_t>(sceneTimeMs - tracker.lastSentScene);
                    if (elapsed >= 0)
                    {
                        const uint32_t predicted = tracker.lastSentTime + static_cast<uint32_t>(elapsed);
                        const int32_t  drift     = static_cast<int32_t>(rec.timeMs - predicted);
                        if (std::abs(drift) <= kSteadyRateMaxDriftMs)
                        {
                            return false;
                        }
                    }
                }
            }
            else if (tracker.lastSent.seqIndex == rec.seqIndex &&
                     tracker.lastSent.prevSeqIndex == rec.prevSeqIndex &&
                     tracker.lastSent.timeMs == rec.timeMs &&
                     tracker.lastSent.prevTimeMs == rec.prevTimeMs &&
                     tracker.lastSent.flags == rec.flags &&
                     std::fabs(tracker.lastSent.blendWeight - rec.blendWeight) < 1.0e-3f)
            {
                return false;
            }
        }

        tracker.hasSent       = true;
        tracker.lastSent      = rec;
        tracker.lastSentTime  = rec.timeMs;
        tracker.lastSentScene = sceneTimeMs;
        tracker.lastSteady    = isSteadyNow;
        return true;
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
