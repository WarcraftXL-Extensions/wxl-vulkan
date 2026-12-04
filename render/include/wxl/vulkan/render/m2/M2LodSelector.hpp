/// Universal distance-driven M2 LOD selector with size scaling and smooth geometric cross-fade bands.
/// Pure CPU module shared across doodads, characters, and creatures.

#ifndef WXL_VULKAN_RENDER_M2_M2LODSELECTOR_HPP
#define WXL_VULKAN_RENDER_M2_M2LODSELECTOR_HPP

#include <cstdint>

namespace wxl::vulkan::render::m2 {

    inline constexpr uint32_t kMaxM2Lods = 4u;

    /// Configuration for universal M2 distance LOD selection.
    struct M2LodConfig {
        float baseDistances[3] = { 40.0f, 80.0f, 140.0f }; ///< Baseline switch thresholds (yd) for LOD 0->1, 1->2, 2->3
        float refRadius        = 3.0f;                     ///< Reference bounding radius (yd) where sizeFactor == 1.0
        float minSizeFactor    = 0.65f;                    ///< Lower clamp on size scaling (small bushes/clutter)
        float maxSizeFactor    = 2.25f;                    ///< Upper clamp on size scaling (large trees/structures)
        float bandRatio        = 0.15f;                    ///< Geometric transition band width as a fraction of threshold
        float minBandWidth     = 4.0f;                     ///< Minimum geometric transition band width (yd)
        float distanceBias     = 1.0f;                     ///< Global quality multiplier (>1 pushes LODs further out)
        bool  enableCrossFade  = true;                     ///< Enables smooth IGN blue-noise dissolve across bands
    };

    /// Pure distance-driven LOD selection result for one M2 instance.
    struct M2LodSelection {
        uint8_t primaryLod   = 0u; ///< Active/outgoing LOD index in [0, availableLods - 1]
        uint8_t secondaryLod = 0u; ///< Incoming LOD index (== primaryLod when solid, else primaryLod + 1)
        uint8_t fadeFactor   = 0u; ///< 0 = solid (no dissolve), 1..254 = dissolve threshold t = fadeFactor / 255.0

        bool IsCrossFading() const noexcept {
            return fadeFactor != 0u && secondaryLod != primaryLod;
        }
    };

    /// Computes object-size scaling factor clamped to [minSizeFactor, maxSizeFactor].
    float ComputeLodSizeFactor(float worldRadius, const M2LodConfig& cfg = {}) noexcept;

    /// Computes the effective switch threshold (yd) for transition @p level (0: 0->1, 1: 1->2, 2: 2->3).
    float ComputeLodThreshold(uint32_t level, float worldRadius, const M2LodConfig& cfg = {}) noexcept;

    /// Computes the geometric transition band width (yd) for @p threshold.
    float ComputeLodBandWidth(float threshold, const M2LodConfig& cfg = {}) noexcept;

    /// Selects LOD index (and optional IGN dissolve factor) purely from camera distance and world radius.
    M2LodSelection SelectM2Lod(float distance,
                               float worldRadius,
                               uint32_t availableLods,
                               const M2LodConfig& cfg = {}) noexcept;

    /// Computes world-space center and bounding sphere radius from a tight world AABB (min..max).
    void ComputeWorldCenterRadius(const float worldMin[3],
                                  const float worldMax[3],
                                  float outCenter[3],
                                  float& outRadius) noexcept;

} // namespace wxl::vulkan::render::m2

#endif
