/// Implementation of M2Color, M2TextureWeight, and M2TextureTransform track evaluators.

#include "wxl/vulkan/animation/M2MaterialEval.hpp"

#include <algorithm>
#include <cmath>

namespace wxl::vulkan::animation {

    namespace {

        /// Resolves sequence aliases and wraps timestamps when sequence looping is enabled.
        AnimSampleState ResolveMaterialSampleState(const m2::M2ModelData& model,
                                                   const AnimSampleState& in) noexcept {
            AnimSampleState out = in;
            if (model.sequences.empty()) {
                return out;
            }
            const std::span<const m2::M2Sequence> seqs(model.sequences);
            out.seqIndex = ResolveSequenceIndex(seqs, in.seqIndex);
            if (out.loopSequence && out.seqIndex < seqs.size()) {
                const uint32_t dur = seqs[out.seqIndex].duration;
                if (dur > 0u) {
                    out.timeMs %= dur;
                }
            }
            if (out.blendWeight > 0.0f) {
                out.prevSeqIndex = ResolveSequenceIndex(seqs, in.prevSeqIndex);
                if (out.loopSequence && out.prevSeqIndex < seqs.size()) {
                    const uint32_t dur = seqs[out.prevSeqIndex].duration;
                    if (dur > 0u) {
                        out.prevTimeMs %= dur;
                    }
                }
            }
            return out;
        }

        /// Sanitizes a floating-point component, falling back when non-finite.
        inline float FiniteOr(float v, float fallback) noexcept {
            return std::isfinite(v) ? v : fallback;
        }

        /// Writes an identity 2x4 UV affine transform into @p outRow0 and @p outRow1.
        inline void SetIdentityUv(float (&outRow0)[4], float (&outRow1)[4]) noexcept {
            outRow0[0] = 1.0f; outRow0[1] = 0.0f; outRow0[2] = 0.0f; outRow0[3] = 0.0f;
            outRow1[0] = 0.0f; outRow1[1] = 1.0f; outRow1[2] = 0.0f; outRow1[3] = 0.0f;
        }

    } // namespace

    void EvaluateColorTrack(const m2::M2ModelData& model,
                            uint16_t colorIdx,
                            const AnimSampleState& state,
                            float (&outRgb)[3],
                            float& outAlpha) noexcept {
        outRgb[0] = 1.0f;
        outRgb[1] = 1.0f;
        outRgb[2] = 1.0f;
        outAlpha  = 1.0f;
        if (colorIdx >= model.colors.size()) {
            return;
        }

        const AnimSampleState resolved = ResolveMaterialSampleState(model, state);
        const m2::M2Color& col     = model.colors[colorIdx];
        const Vec3 rgb = EvalTrackVec3(col.color, model.tracks, model.globalSequences, resolved, { 1.0f, 1.0f, 1.0f });
        outRgb[0]      = (std::max)(0.0f, FiniteOr(rgb.x, 1.0f));
        outRgb[1]      = (std::max)(0.0f, FiniteOr(rgb.y, 1.0f));
        outRgb[2]      = (std::max)(0.0f, FiniteOr(rgb.z, 1.0f));
        outAlpha       = std::clamp(FiniteOr(
            EvalTrackFixed16(col.alpha, model.tracks, model.globalSequences, resolved, 1.0f), 1.0f), 0.0f, 1.0f);
    }

    void EvaluateColorTrack(const m2::M2ModelData& model,
                            uint16_t colorIdx,
                            uint32_t seqIndex,
                            uint32_t timeMs,
                            uint32_t globalTimeMs,
                            float (&outRgb)[3],
                            float& outAlpha) noexcept {
        AnimSampleState st{};
        st.seqIndex     = seqIndex;
        st.timeMs       = timeMs;
        st.globalTimeMs = globalTimeMs;
        st.loopSequence = true;
        EvaluateColorTrack(model, colorIdx, st, outRgb, outAlpha);
    }

    float EvaluateTextureWeight(const m2::M2ModelData& model,
                                uint16_t transpIdx,
                                const AnimSampleState& state) noexcept {
        if (transpIdx >= model.texWeights.size()) {
            return 1.0f;
        }
        const AnimSampleState resolved = ResolveMaterialSampleState(model, state);
        const float           w        = EvalTrackFixed16(
            model.texWeights[transpIdx].weight, model.tracks, model.globalSequences, resolved, 1.0f);
        return std::clamp(FiniteOr(w, 1.0f), 0.0f, 1.0f);
    }

    float EvaluateTextureWeight(const m2::M2ModelData& model,
                                uint16_t transpIdx,
                                uint32_t seqIndex,
                                uint32_t timeMs,
                                uint32_t globalTimeMs) noexcept {
        AnimSampleState st{};
        st.seqIndex     = seqIndex;
        st.timeMs       = timeMs;
        st.globalTimeMs = globalTimeMs;
        st.loopSequence = true;
        return EvaluateTextureWeight(model, transpIdx, st);
    }

    void EvaluateTextureTransform(const m2::M2ModelData& model,
                                  uint16_t xformIdx,
                                  const AnimSampleState& state,
                                  float (&outMatRow0)[4],
                                  float (&outMatRow1)[4]) noexcept {
        SetIdentityUv(outMatRow0, outMatRow1);
        if (xformIdx >= model.texTransforms.size()) {
            return;
        }

        const AnimSampleState resolved = ResolveMaterialSampleState(model, state);
        const m2::M2TextureTransform& xf = model.texTransforms[xformIdx];

        const Vec3 rawT = EvalTrackVec3(xf.translation, model.tracks, model.globalSequences, resolved, { 0.0f, 0.0f, 0.0f });
        const Quat rawR = EvalTrackQuat(xf.rotation, model.tracks, model.globalSequences, resolved, Quat::Identity());
        const Vec3 rawS = EvalTrackVec3(xf.scale, model.tracks, model.globalSequences, resolved, { 1.0f, 1.0f, 1.0f });

        const Vec3 trans{ FiniteOr(rawT.x, 0.0f), FiniteOr(rawT.y, 0.0f), FiniteOr(rawT.z, 0.0f) };
        const Vec3 scale{ FiniteOr(rawS.x, 1.0f), FiniteOr(rawS.y, 1.0f), FiniteOr(rawS.z, 1.0f) };

        // Row-vector UV transform pivoted at (0.5, 0.5): T(-0.5) * S * R * T(+0.5) * T(trans).
        const Mat4 mat = ComposeBoneLocal({ 0.5f, 0.5f, 0.0f }, trans, rawR, scale);
        outMatRow0[0] = mat.m[0]; outMatRow0[1] = mat.m[4]; outMatRow0[2] = mat.m[8];  outMatRow0[3] = mat.m[12];
        outMatRow1[0] = mat.m[1]; outMatRow1[1] = mat.m[5]; outMatRow1[2] = mat.m[9];  outMatRow1[3] = mat.m[13];
    }

    void EvaluateTextureTransform(const m2::M2ModelData& model,
                                  uint16_t xformIdx,
                                  uint32_t seqIndex,
                                  uint32_t timeMs,
                                  uint32_t globalTimeMs,
                                  float (&outMatRow0)[4],
                                  float (&outMatRow1)[4]) noexcept {
        AnimSampleState st{};
        st.seqIndex     = seqIndex;
        st.timeMs       = timeMs;
        st.globalTimeMs = globalTimeMs;
        st.loopSequence = true;
        EvaluateTextureTransform(model, xformIdx, st, outMatRow0, outMatRow1);
    }

} // namespace wxl::vulkan::animation
