/// Multi-bucket CM2Lighting capture and previous-frame peak diffuse persistence for native M2 draws.
// Keeps up to 8 distinct lighting buckets per CM2Scene::Draw(0) pass so indoor or localized-ambient props
// never hijack the outdoor lighting pass or bounce outdoor bushes back to DX9 on camera turns.

#include "gx/nativem2/NativeM2Internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        namespace cap = wxl::host::capture;

        constexpr float kAmbientMatchEps     = 0.060f;
        constexpr float kPrevPeakMatchEps    = 0.065f;

        inline float RgbLuma(const float c[3]) noexcept
        {
            return c[0] * 0.2126f + c[1] * 0.7152f + c[2] * 0.0722f;
        }

        inline bool Finite3(const float v[3]) noexcept
        {
            return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        }

        inline float MaxAbsDiff3(const float a[3], const float b[3]) noexcept
        {
            return (std::max)({
                std::fabs(a[0] - b[0]),
                std::fabs(a[1] - b[1]),
                std::fabs(a[2] - b[2]),
            });
        }

        bool FindOrAllocUnlitBucket(LightingPassState& lp, uint32_t& outBucketIdx) noexcept
        {
            for (uint32_t i = 0u; i < lp.bucketCount; ++i)
            {
                if (lp.buckets[i].used && !lp.buckets[i].hasLighting)
                {
                    outBucketIdx = i;
                    return true;
                }
            }
            if (lp.bucketCount >= kMaxLightingBuckets)
            {
                return false;
            }
            const uint32_t idx = lp.bucketCount++;
            LightingBucket& b  = lp.buckets[idx];
            b.used                = true;
            b.hasLighting         = false;
            b.isIndoor            = false;
            b.lighting            = {};
            b.hasFramePeakDiffuse = false;
            b.hasVisibleBits      = false;
            std::fill(b.visibleBits.begin(), b.visibleBits.end(), 0ull);
            outBucketIdx = idx;
            return true;
        }

        void SeedBucketLighting(const void* curLighting,
                                const float lAmb[3],
                                const float lDif[3],
                                const float lDir[3],
                                bool lIndoor,
                                float curLuma,
                                const LightingPassState& lp,
                                LightingBucket& b) noexcept
        {
            b.used                = true;
            b.hasLighting         = true;
            b.isIndoor            = lIndoor;
            b.lighting            = {};
            b.hasFramePeakDiffuse = false;
            b.hasVisibleBits      = false;
            std::fill(b.visibleBits.begin(), b.visibleBits.end(), 0ull);

            const float len2 = lDir[0] * lDir[0] + lDir[1] * lDir[1] + lDir[2] * lDir[2];
            if (len2 > 1.0e-10f)
            {
                const float inv        = 1.0f / std::sqrt(len2);
                b.lighting.sunDir[0]   = lDir[0] * inv;
                b.lighting.sunDir[1]   = lDir[1] * inv;
                b.lighting.sunDir[2]   = lDir[2] * inv;
            }
            else
            {
                b.lighting.sunDir[2] = -1.0f;
            }

            std::memcpy(b.lighting.sunAmbient, lAmb, sizeof(b.lighting.sunAmbient));
            std::memcpy(b.lighting.sunDiffuse, lDif, sizeof(b.lighting.sunDiffuse));

            // Seed peak diffuse from any matching previous-frame bucket so shadowed-first batches keep accurate diffuseScale.
            float bestPrevLuma = curLuma;
            for (uint32_t p = 0u; p < lp.prevPeakCount; ++p)
            {
                const PrevLightingPeak& pk = lp.prevPeaks[p];
                if (!pk.valid || pk.isIndoor != lIndoor)
                {
                    continue;
                }
                if (MaxAbsDiff3(lAmb, pk.ambient) <= kPrevPeakMatchEps)
                {
                    const float pkLuma = RgbLuma(pk.diffuse);
                    if (pkLuma > bestPrevLuma + 1.0e-4f)
                    {
                        std::memcpy(b.lighting.sunDiffuse, pk.diffuse, sizeof(b.lighting.sunDiffuse));
                        bestPrevLuma = pkLuma;
                    }
                }
            }

            b.lighting.flags = cap::kNativeM2DrawHasLighting | cap::kNativeM2DrawViewSpaceSun;

            const float fStart   = ReadAt<float>(curLighting, kLightFogStartOff);
            const float fEnd     = ReadAt<float>(curLighting, kLightFogEndOff);
            const float fScale   = ReadAt<float>(curLighting, kLightFogScaleOff);
            const float fDensity = ReadAt<float>(curLighting, kLightFogDensityOff);
            float       fCol[3]  = {};
            std::memcpy(fCol, static_cast<const uint8_t*>(curLighting) + kLightFogColorOff, sizeof(fCol));
            if (std::isfinite(fStart) && std::isfinite(fEnd) && std::isfinite(fScale) &&
                std::isfinite(fDensity) && Finite3(fCol) && fScale > 0.0f && fEnd > fStart)
            {
                b.lighting.fogStart   = fStart;
                b.lighting.fogEnd     = fEnd;
                b.lighting.fogDensity = (fDensity > 1.0e-4f) ? fDensity : 1.0f;
                std::memcpy(b.lighting.fogColor, fCol, sizeof(b.lighting.fogColor));
                b.lighting.flags |= cap::kNativeM2DrawHasFog;
            }
        }
    } // namespace

    void BeginLightingPass(LightingPassState& lp)
    {
        for (uint32_t i = 0u; i < lp.bucketCount; ++i)
        {
            LightingBucket& b = lp.buckets[i];
            b.used                = false;
            b.hasLighting         = false;
            b.isIndoor            = false;
            b.lighting            = {};
            b.hasFramePeakDiffuse = false;
            b.hasVisibleBits      = false;
            std::fill(b.visibleBits.begin(), b.visibleBits.end(), 0ull);
        }
        lp.bucketCount = 0u;
    }

    bool CaptureBatchLighting(const void* self,
                              LightingPassState& lp,
                              uint32_t& outBucketIdx,
                              uint8_t& outDiffuseScale,
                              const void* explicitLighting)
    {
        outBucketIdx            = 0u;
        outDiffuseScale         = 255u;
        const void* curLighting = explicitLighting ? explicitLighting : ReadAt<const void*>(self, kRenderCurLightingOff);
        if (!curLighting)
        {
            return FindOrAllocUnlitBucket(lp, outBucketIdx);
        }

        const uint32_t lFlags = ReadAt<uint32_t>(curLighting, kLightFlagsOff);
        if ((lFlags & 2u) == 0u)
        {
            return FindOrAllocUnlitBucket(lp, outBucketIdx);
        }

        float lAmb[3] = {}, lDif[3] = {}, lDir[3] = {};
        std::memcpy(lAmb, static_cast<const uint8_t*>(curLighting) + kLightAmbientOff, sizeof(lAmb));
        std::memcpy(lDif, static_cast<const uint8_t*>(curLighting) + kLightDiffuseOff, sizeof(lDif));
        std::memcpy(lDir, static_cast<const uint8_t*>(curLighting) + kLightSunDirOff, sizeof(lDir));
        if (!Finite3(lAmb) || !Finite3(lDif) || !Finite3(lDir))
        {
            return FindOrAllocUnlitBucket(lp, outBucketIdx);
        }

        for (int c = 0; c < 3; ++c)
        {
            lAmb[c] = (std::max)(0.0f, lAmb[c]);
            lDif[c] = std::clamp(lDif[c], 0.0f, 1.0f);
        }

        const bool  lIndoor = (lFlags & 8u) != 0u;
        const float curLuma = RgbLuma(lDif);

        uint32_t matched          = kMaxLightingBuckets;
        float    bestMatchDist    = kAmbientMatchEps + 1.0f;
        uint32_t nearestSameInd   = kMaxLightingBuckets;
        float    nearestSameDist  = 1.0e9f;
        uint32_t nearestAny       = kMaxLightingBuckets;
        float    nearestAnyDist   = 1.0e9f;
        for (uint32_t i = 0u; i < lp.bucketCount; ++i)
        {
            const LightingBucket& b = lp.buckets[i];
            if (!b.used || !b.hasLighting)
            {
                continue;
            }
            const float d = MaxAbsDiff3(lAmb, b.lighting.sunAmbient);
            if (d < nearestAnyDist)
            {
                nearestAnyDist = d;
                nearestAny     = i;
            }
            if (b.isIndoor == lIndoor)
            {
                if (d < nearestSameDist)
                {
                    nearestSameDist = d;
                    nearestSameInd  = i;
                }
                if (d <= kAmbientMatchEps && d < bestMatchDist)
                {
                    bestMatchDist = d;
                    matched       = i;
                }
            }
        }

        bool overflowFallback = false;
        if (matched == kMaxLightingBuckets)
        {
            if (lp.bucketCount < kMaxLightingBuckets)
            {
                matched = lp.bucketCount++;
                SeedBucketLighting(curLighting, lAmb, lDif, lDir, lIndoor, curLuma, lp, lp.buckets[matched]);
            }
            else if (nearestSameInd < kMaxLightingBuckets)
            {
                matched          = nearestSameInd;
                overflowFallback = true;
            }
            else if (nearestAny < kMaxLightingBuckets)
            {
                matched          = nearestAny;
                overflowFallback = true;
            }
            else
            {
                outBucketIdx = 0u;
                return true;
            }
        }

        LightingBucket& b = lp.buckets[matched];
        if (!overflowFallback && (!b.hasFramePeakDiffuse || curLuma > RgbLuma(b.framePeakDiffuse) + 1.0e-4f))
        {
            std::memcpy(b.framePeakDiffuse, lDif, sizeof(b.framePeakDiffuse));
            b.hasFramePeakDiffuse = true;
        }

        const float passLuma = RgbLuma(b.lighting.sunDiffuse);
        if (!overflowFallback && curLuma > passLuma + 1.0e-4f)
        {
            std::memcpy(b.lighting.sunDiffuse, lDif, sizeof(b.lighting.sunDiffuse));
            outDiffuseScale = 255u;
        }
        else if (passLuma > 1.0e-4f)
        {
            const float    ratio = std::clamp(curLuma / passLuma, 0.0f, 1.0f);
            const uint32_t q     = static_cast<uint32_t>(ratio * 255.0f + 0.5f);
            outDiffuseScale      = (q >= 252u) ? 255u : static_cast<uint8_t>(q & ~3u);
        }

        outBucketIdx = matched;
        return true;
    }

    void RecordPrevLightingPeaks(LightingPassState& lp)
    {
        uint32_t written = 0u;
        for (uint32_t i = 0u; i < lp.bucketCount && written < kMaxLightingBuckets; ++i)
        {
            const LightingBucket& b = lp.buckets[i];
            if (!b.used || !b.hasLighting || !b.hasFramePeakDiffuse)
            {
                continue;
            }
            PrevLightingPeak& pk = lp.prevPeaks[written++];
            pk.valid    = true;
            pk.isIndoor = b.isIndoor;
            std::memcpy(pk.ambient, b.lighting.sunAmbient, sizeof(pk.ambient));
            std::memcpy(pk.diffuse, b.framePeakDiffuse, sizeof(pk.diffuse));
        }
        if (written > 0u)
        {
            for (uint32_t i = written; i < kMaxLightingBuckets; ++i)
            {
                lp.prevPeaks[i].valid = false;
            }
            lp.prevPeakCount = written;
        }
    }

    void ClearLightingPass(LightingPassState& lp, bool releaseMemory)
    {
        for (LightingBucket& b : lp.buckets)
        {
            b.used                = false;
            b.hasLighting         = false;
            b.isIndoor            = false;
            b.lighting            = {};
            b.hasFramePeakDiffuse = false;
            b.hasVisibleBits      = false;
            if (releaseMemory)
            {
                b.visibleBits.clear();
            }
            else
            {
                std::fill(b.visibleBits.begin(), b.visibleBits.end(), 0ull);
            }
        }
        lp.bucketCount = 0u;
        if (releaseMemory)
        {
            for (PrevLightingPeak& pk : lp.prevPeaks)
            {
                pk = {};
            }
            lp.prevPeakCount = 0u;
        }
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
