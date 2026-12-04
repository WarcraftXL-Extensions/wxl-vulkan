/// M2 keyframe track evaluator supporting inline and external .anim payloads, global sequences,
/// alias resolution, step/linear/Hermite/Bezier/Squad interpolation, and smoothstep cross-fading.

#ifndef WXL_VULKAN_ANIMATION_M2TRACKEVAL_HPP
#define WXL_VULKAN_ANIMATION_M2TRACKEVAL_HPP

#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <cstdint>
#include <span>

namespace wxl::vulkan::animation {

    /// Non-owning view of an external .anim section (e.g. M2AnimData::BoneSection() or ModelSection()).
    struct ExternalAnimView {
        std::span<const uint8_t> data;
    };

    /// Sampling parameters for evaluating M2 tracks at a single point in time (with optional cross-fade).
    struct AnimSampleState {
        uint32_t                seqIndex      = 0u;      ///< Active sequence index
        uint32_t                timeMs        = 0u;      ///< Time within active sequence (ms)
        uint32_t                prevSeqIndex  = 0u;      ///< Previous sequence index during cross-fade
        uint32_t                prevTimeMs    = 0u;      ///< Time within previous sequence (ms)
        float                   blendWeight   = 0.0f;    ///< 0 = 100% current, 1 = 100% previous (smoothstepped)
        uint32_t                globalTimeMs  = 0u;      ///< Monotonic global clock for global sequences (ms)
        bool                    loopSequence  = true;    ///< Wrap sequence time by sequence duration in skeleton solver
        const ExternalAnimView* currAnim      = nullptr; ///< Optional external .anim section for active sequence
        const ExternalAnimView* prevAnim      = nullptr; ///< Optional external .anim section for previous sequence
    };

    /// Safely resolves M2SequenceFlags::IsAlias chains with cycle protection.
    /// Returns the resolved sequence index (or seqIndex unchanged if out of bounds or cyclic).
    uint32_t ResolveSequenceIndex(std::span<const m2::M2Sequence> sequences, uint32_t seqIndex) noexcept;

    Vec3 EvalTrackVec3(const m2::M2TrackHeader& header,
                       const m2::M2TrackPool& pool,
                       std::span<const uint32_t> globalSeqs,
                       const AnimSampleState& state,
                       Vec3 defaultVal) noexcept;

    Quat EvalTrackCompQuat(const m2::M2TrackHeader& header,
                           const m2::M2TrackPool& pool,
                           std::span<const uint32_t> globalSeqs,
                           const AnimSampleState& state,
                           Quat defaultVal) noexcept;

    Quat EvalTrackQuat(const m2::M2TrackHeader& header,
                       const m2::M2TrackPool& pool,
                       std::span<const uint32_t> globalSeqs,
                       const AnimSampleState& state,
                       Quat defaultVal) noexcept;

    /// Evaluates a fixed16 track (uint16_t / 32767.0f, clamped to [0, 1]).
    float EvalTrackFixed16(const m2::M2TrackHeader& header,
                           const m2::M2TrackPool& pool,
                           std::span<const uint32_t> globalSeqs,
                           const AnimSampleState& state,
                           float defaultVal) noexcept;

    uint8_t EvalTrackU8(const m2::M2TrackHeader& header,
                        const m2::M2TrackPool& pool,
                        std::span<const uint32_t> globalSeqs,
                        const AnimSampleState& state,
                        uint8_t defaultVal) noexcept;

} // namespace wxl::vulkan::animation

#endif
