/// Evaluators for animated M2Color, M2TextureWeight, and M2TextureTransform (UV) tracks.

#ifndef WXL_VULKAN_ANIMATION_M2MATERIALEVAL_HPP
#define WXL_VULKAN_ANIMATION_M2MATERIALEVAL_HPP

#include "wxl/vulkan/animation/M2TrackEval.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <cstdint>

namespace wxl::vulkan::animation {

    /// Evaluates an M2Color entry (RGB vector and fixed-point alpha) for @p state.
    /// Writes white (1, 1, 1) and alpha 1.0 when @p colorIdx is out of range.
    void EvaluateColorTrack(const m2::M2ModelData& model,
                            uint16_t colorIdx,
                            const AnimSampleState& state,
                            float (&outRgb)[3],
                            float& outAlpha) noexcept;

    /// Evaluates an M2Color entry using explicit sequence index, sequence time, and global clock.
    void EvaluateColorTrack(const m2::M2ModelData& model,
                            uint16_t colorIdx,
                            uint32_t seqIndex,
                            uint32_t timeMs,
                            uint32_t globalTimeMs,
                            float (&outRgb)[3],
                            float& outAlpha) noexcept;

    /// Evaluates an M2TextureWeight entry (fixed-point alpha in [0, 1]) for @p state.
    /// Returns 1.0 when @p transpIdx is out of range.
    float EvaluateTextureWeight(const m2::M2ModelData& model,
                                uint16_t transpIdx,
                                const AnimSampleState& state) noexcept;

    /// Evaluates an M2TextureWeight entry using explicit sequence index, sequence time, and global clock.
    float EvaluateTextureWeight(const m2::M2ModelData& model,
                                uint16_t transpIdx,
                                uint32_t seqIndex,
                                uint32_t timeMs,
                                uint32_t globalTimeMs) noexcept;

    /// Evaluates an M2TextureTransform entry into a 2x4 UV affine matrix pivoted at (0.5, 0.5).
    /// Applies T(-0.5) * S * R * T(+0.5) * T(trans) so:
    ///   u' = dot(outMatRow0, float4(u, v, 0, 1)), v' = dot(outMatRow1, float4(u, v, 0, 1)).
    /// Writes the identity UV transform when @p xformIdx is out of range.
    void EvaluateTextureTransform(const m2::M2ModelData& model,
                                  uint16_t xformIdx,
                                  const AnimSampleState& state,
                                  float (&outMatRow0)[4],
                                  float (&outMatRow1)[4]) noexcept;

    /// Evaluates an M2TextureTransform entry using explicit sequence index, sequence time, and global clock.
    void EvaluateTextureTransform(const m2::M2ModelData& model,
                                  uint16_t xformIdx,
                                  uint32_t seqIndex,
                                  uint32_t timeMs,
                                  uint32_t globalTimeMs,
                                  float (&outMatRow0)[4],
                                  float (&outMatRow1)[4]) noexcept;

} // namespace wxl::vulkan::animation

#endif
