/// Universal distance-driven M2 LOD selector implementation.

#include "wxl/vulkan/render/m2/M2LodSelector.hpp"

#include <algorithm>
#include <cmath>

namespace wxl::vulkan::render::m2 {

    namespace {

        float SafePositive(float v, float fallback) noexcept {
            return (std::isfinite(v) && v > 1.0e-4f) ? v : fallback;
        }

        void ComputeThresholds(float worldRadius,
                               uint32_t transitions,
                               const M2LodConfig& cfg,
                               float (&outThresh)[3]) noexcept {
            const float sizeFactor = ComputeLodSizeFactor(worldRadius, cfg);
            const float bias       = SafePositive(cfg.distanceBias, 1.0f);
            const float scale      = sizeFactor * bias;

            for (uint32_t i = 0u; i < transitions; ++i) {
                const float base = SafePositive(cfg.baseDistances[i], 40.0f * static_cast<float>(i + 1u));
                float       t    = base * scale;
                if (i > 0u && t < outThresh[i - 1u] + 1.0f) {
                    t = outThresh[i - 1u] + 1.0f;
                }
                outThresh[i] = t;
            }
        }

    } // namespace

    float ComputeLodSizeFactor(float worldRadius, const M2LodConfig& cfg) noexcept {
        const float minF = SafePositive(cfg.minSizeFactor, 0.65f);
        const float maxF = (std::max)(minF, SafePositive(cfg.maxSizeFactor, 2.25f));
        if (!std::isfinite(worldRadius)) {
            return std::clamp(1.0f, minF, maxF);
        }
        if (worldRadius <= 0.0f) {
            return minF;
        }
        const float refRad = SafePositive(cfg.refRadius, 3.0f);
        const float raw    = std::sqrt(worldRadius / refRad);
        return std::clamp(raw, minF, maxF);
    }

    float ComputeLodThreshold(uint32_t level, float worldRadius, const M2LodConfig& cfg) noexcept {
        const uint32_t idx = (std::min)(level, 2u);
        float          t[3] = {};
        ComputeThresholds(worldRadius, idx + 1u, cfg, t);
        return t[idx];
    }

    float ComputeLodBandWidth(float threshold, const M2LodConfig& cfg) noexcept {
        const float ratio    = (std::isfinite(cfg.bandRatio) && cfg.bandRatio > 0.0f) ? cfg.bandRatio : 0.0f;
        const float minBand  = (std::isfinite(cfg.minBandWidth) && cfg.minBandWidth > 0.0f) ? cfg.minBandWidth : 0.0f;
        const float safeTh   = (std::isfinite(threshold) && threshold > 0.0f) ? threshold : 0.0f;
        return (std::max)(minBand, ratio * safeTh);
    }

    M2LodSelection SelectM2Lod(float distance,
                               float worldRadius,
                               uint32_t availableLods,
                               const M2LodConfig& cfg) noexcept {
        M2LodSelection sel;
        if (availableLods <= 1u) {
            return sel;
        }

        const uint32_t clampedLods = (std::min)(availableLods, kMaxM2Lods);
        const uint32_t maxLod      = clampedLods - 1u;
        const float    d           = (std::isfinite(distance) && distance > 0.0f) ? distance : 0.0f;

        float thresholds[3] = {};
        ComputeThresholds(worldRadius, maxLod, cfg, thresholds);

        float prevEnd = 0.0f;
        for (uint32_t k = 0u; k < maxLod; ++k) {
            const float thresh    = thresholds[k];
            const float bandWidth = cfg.enableCrossFade ? ComputeLodBandWidth(thresh, cfg) : 0.0f;
            const float bandStart = (std::max)(prevEnd, thresh - bandWidth);

            if (d < bandStart) {
                sel.primaryLod   = static_cast<uint8_t>(k);
                sel.secondaryLod = sel.primaryLod;
                sel.fadeFactor   = 0u;
                return sel;
            }
            if (d < thresh) {
                const float span = thresh - bandStart;
                if (cfg.enableCrossFade && span > 1.0e-4f) {
                    const float    t = std::clamp((d - bandStart) / span, 0.0f, 1.0f);
                    const uint32_t q = static_cast<uint32_t>(std::lround(t * 255.0f));
                    if (q == 0u) {
                        sel.primaryLod   = static_cast<uint8_t>(k);
                        sel.secondaryLod = sel.primaryLod;
                        sel.fadeFactor   = 0u;
                    } else if (q >= 255u) {
                        sel.primaryLod   = static_cast<uint8_t>(k + 1u);
                        sel.secondaryLod = sel.primaryLod;
                        sel.fadeFactor   = 0u;
                    } else {
                        sel.primaryLod   = static_cast<uint8_t>(k);
                        sel.secondaryLod = static_cast<uint8_t>(k + 1u);
                        sel.fadeFactor   = static_cast<uint8_t>(q);
                    }
                } else {
                    sel.primaryLod   = static_cast<uint8_t>(k);
                    sel.secondaryLod = sel.primaryLod;
                    sel.fadeFactor   = 0u;
                }
                return sel;
            }
            prevEnd = thresh;
        }

        sel.primaryLod   = static_cast<uint8_t>(maxLod);
        sel.secondaryLod = sel.primaryLod;
        sel.fadeFactor   = 0u;
        return sel;
    }

    void ComputeWorldCenterRadius(const float worldMin[3],
                                  const float worldMax[3],
                                  float outCenter[3],
                                  float& outRadius) noexcept {
        outCenter[0] = 0.5f * (worldMin[0] + worldMax[0]);
        outCenter[1] = 0.5f * (worldMin[1] + worldMax[1]);
        outCenter[2] = 0.5f * (worldMin[2] + worldMax[2]);

        const float ex = 0.5f * std::fabs(worldMax[0] - worldMin[0]);
        const float ey = 0.5f * std::fabs(worldMax[1] - worldMin[1]);
        const float ez = 0.5f * std::fabs(worldMax[2] - worldMin[2]);
        const float r  = std::sqrt(ex * ex + ey * ey + ez * ez);
        outRadius      = (std::isfinite(r) && r > 0.0f) ? r : 1.0f;
    }

} // namespace wxl::vulkan::render::m2
