/// M2 keyframe track evaluator implementation.

#include "wxl/vulkan/animation/M2TrackEval.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::animation {

    namespace {

        template <typename RawT>
        bool CheckExtSpan(const ExternalAnimView* anim, uint32_t byteOffset, uint32_t count) noexcept {
            if (!anim || anim->data.empty() || count == 0u) {
                return false;
            }
            if (byteOffset > anim->data.size()) {
                return false;
            }
            return static_cast<size_t>(count) <= (anim->data.size() - static_cast<size_t>(byteOffset)) / sizeof(RawT);
        }

        template <typename RawT>
        RawT ReadExt(const ExternalAnimView& anim, uint32_t baseOffset, uint32_t index) noexcept {
            RawT v{};
            std::memcpy(&v, anim.data.data() + static_cast<size_t>(baseOffset) + static_cast<size_t>(index) * sizeof(RawT),
                        sizeof(RawT));
            return v;
        }

        /// Finds keyframe bracket [k0, k1] and interpolation factor alpha in [0, 1] for timeMs.
        /// Timestamps are provided via a getter lambda to support both inline vector and unaligned external spans.
        template <typename GetTimeFn>
        void FindBracket(uint32_t count, uint32_t timeMs, GetTimeFn&& getTime,
                         uint32_t& outK0, uint32_t& outK1, float& outAlpha) noexcept {
            if (count <= 1u || timeMs <= getTime(0u)) {
                outK0    = 0u;
                outK1    = 0u;
                outAlpha = 0.0f;
                return;
            }
            const uint32_t last = count - 1u;
            if (timeMs >= getTime(last)) {
                outK0    = last;
                outK1    = last;
                outAlpha = 0.0f;
                return;
            }

            // Binary search for first index k1 with getTime(k1) > timeMs (std::upper_bound equivalent).
            uint32_t lo = 0u;
            uint32_t hi = count;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (getTime(mid) <= timeMs) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            outK1 = (lo < count) ? lo : last;
            outK0 = (outK1 > 0u) ? (outK1 - 1u) : 0u;

            const uint32_t t0 = getTime(outK0);
            const uint32_t t1 = getTime(outK1);
            outAlpha          = (t1 > t0) ? (static_cast<float>(timeMs - t0) / static_cast<float>(t1 - t0)) : 0.0f;
        }

        const m2::M2TrackSeqRange* SelectRange(const m2::M2TrackHeader& header,
                                                   const m2::M2TrackPool& pool,
                                                   uint32_t seqIndex,
                                                   bool isGlobal) noexcept {
            if (header.seqRangeCount == 0u ||
                header.seqRangeOffset >= pool.seqRanges.size() ||
                header.seqRangeCount > pool.seqRanges.size() - header.seqRangeOffset) {
                return nullptr;
            }
            const uint32_t idx = isGlobal ? 0u : ((seqIndex < header.seqRangeCount) ? seqIndex : 0u);
            const m2::M2TrackSeqRange& primary = pool.seqRanges[header.seqRangeOffset + idx];
            if (primary.timeCount > 0u && primary.valueCount > 0u) {
                return &primary;
            }
            return nullptr;
        }

        /// Evaluates a cubic Hermite spline segment with endpoints (p0, p1) and tangents (m0, m1).
        inline float EvalHermiteScalar(float p0, float m0, float p1, float m1, float t) noexcept {
            const float t2 = t * t;
            const float t3 = t2 * t;
            return (2.0f * t3 - 3.0f * t2 + 1.0f) * p0 +
                   (t3 - 2.0f * t2 + t) * m0 +
                   (-2.0f * t3 + 3.0f * t2) * p1 +
                   (t3 - t2) * m1;
        }

        /// Evaluates a cubic Bezier spline segment with endpoints (p0, p1) and control points (c0, c1).
        inline float EvalBezierScalar(float p0, float c0, float c1, float p1, float t) noexcept {
            const float u  = 1.0f - t;
            const float u2 = u * u;
            const float t2 = t * t;
            return (u2 * u) * p0 + (3.0f * u2 * t) * c0 + (3.0f * u * t2) * c1 + (t2 * t) * p1;
        }

        /// Evaluates a cubic Hermite spline segment for 3D vectors.
        inline Vec3 EvalHermiteVec3(Vec3 p0, Vec3 m0, Vec3 p1, Vec3 m1, float t) noexcept {
            return {
                EvalHermiteScalar(p0.x, m0.x, p1.x, m1.x, t),
                EvalHermiteScalar(p0.y, m0.y, p1.y, m1.y, t),
                EvalHermiteScalar(p0.z, m0.z, p1.z, m1.z, t),
            };
        }

        /// Evaluates a cubic Bezier spline segment for 3D vectors.
        inline Vec3 EvalBezierVec3(Vec3 p0, Vec3 c0, Vec3 c1, Vec3 p1, float t) noexcept {
            return {
                EvalBezierScalar(p0.x, c0.x, c1.x, p1.x, t),
                EvalBezierScalar(p0.y, c0.y, c1.y, p1.y, t),
                EvalBezierScalar(p0.z, c0.z, c1.z, p1.z, t),
            };
        }

        /// Aligns quaternion @p q to the same hemisphere as @p ref so spline interpolation takes the short arc.
        inline Quat AlignHemisphere(Quat ref, Quat q) noexcept {
            const float d = ref.x * q.x + ref.y * q.y + ref.z * q.z + ref.w * q.w;
            return (d < 0.0f) ? Quat{ -q.x, -q.y, -q.z, -q.w } : q;
        }

        /// Evaluates Shoemake Squad quaternion spline interpolation using M2SplineKey tangents.
        inline Quat EvalSquadQuat(Quat q0, Quat outTan0, Quat q1, Quat inTan1, float t) noexcept {
            const Quat a1   = AlignHemisphere(q0, q1);
            const Quat t0   = AlignHemisphere(q0, outTan0);
            const Quat t1   = AlignHemisphere(a1, inTan1);
            const Quat s01  = Slerp(q0, a1, t);
            const Quat st01 = Slerp(t0, t1, t);
            return Slerp(s01, st01, 2.0f * t * (1.0f - t));
        }

        template <typename RawT, typename OutT, typename ConvertFn, typename InterpFn, typename SplineFn>
        OutT SampleRange(const m2::M2TrackHeader& header,
                         const m2::M2TrackPool& pool,
                         const std::vector<RawT>& valuePool,
                         uint32_t seqIndex,
                         uint32_t timeMs,
                         bool isGlobal,
                         const ExternalAnimView* extAnim,
                         OutT defaultVal,
                         ConvertFn&& convert,
                         InterpFn&& interp,
                         SplineFn&& spline) noexcept {
            const m2::M2TrackSeqRange* range = SelectRange(header, pool, seqIndex, isGlobal);
            if (!range) {
                return defaultVal;
            }
            const uint32_t count = (std::min)(range->timeCount, range->valueCount);
            if (count == 0u) {
                return defaultVal;
            }

            const bool     isSpline   = (header.interpolationType >= 2u);
            const uint32_t elemStride = isSpline ? 3u : 1u;
            if (count > UINT32_MAX / elemStride) {
                return defaultVal;
            }
            const uint32_t totalRawVals = count * elemStride;

            if (range->isExternal != 0u) {
                if (!CheckExtSpan<uint32_t>(extAnim, range->rawTimeFileOffset, count) ||
                    !CheckExtSpan<RawT>(extAnim, range->rawValueFileOffset, totalRawVals)) {
                    return defaultVal;
                }
                const uint32_t tBase = range->rawTimeFileOffset;
                const uint32_t vBase = range->rawValueFileOffset;
                uint32_t       k0 = 0u, k1 = 0u;
                float          alpha = 0.0f;
                FindBracket(
                    count, timeMs,
                    [&](uint32_t i) noexcept { return ReadExt<uint32_t>(*extAnim, tBase, i); },
                    k0, k1, alpha);
                const OutT v0 = convert(ReadExt<RawT>(*extAnim, vBase, k0 * elemStride));
                if (header.interpolationType == 0u || k0 == k1 || alpha <= 0.0f) {
                    return v0;
                }
                const OutT v1 = convert(ReadExt<RawT>(*extAnim, vBase, k1 * elemStride));
                if (isSpline) {
                    const OutT outTan0 = convert(ReadExt<RawT>(*extAnim, vBase, k0 * elemStride + 2u));
                    const OutT inTan1  = convert(ReadExt<RawT>(*extAnim, vBase, k1 * elemStride + 1u));
                    return spline(v0, outTan0, v1, inTan1, alpha, header.interpolationType);
                }
                return interp(v0, v1, alpha);
            }

            // Inline pool path (bounds-checked against flat vectors).
            if (range->timeOffset >= pool.timestamps.size() ||
                count > pool.timestamps.size() - range->timeOffset ||
                range->valueOffset >= valuePool.size() ||
                totalRawVals > valuePool.size() - range->valueOffset) {
                return defaultVal;
            }

            const uint32_t* times = pool.timestamps.data() + range->timeOffset;
            const RawT*     vals  = valuePool.data() + range->valueOffset;
            uint32_t        k0 = 0u, k1 = 0u;
            float           alpha = 0.0f;

            if (count == 1u || timeMs <= times[0]) {
                return convert(vals[0]);
            }
            if (timeMs >= times[count - 1u]) {
                return convert(vals[(count - 1u) * elemStride]);
            }
            const uint32_t* it = std::upper_bound(times, times + count, timeMs);
            k1                 = static_cast<uint32_t>(it - times);
            if (k1 >= count) {
                k1 = count - 1u;
            }
            k0                = (k1 > 0u) ? (k1 - 1u) : 0u;
            const uint32_t t0 = times[k0];
            const uint32_t t1 = times[k1];
            alpha             = (t1 > t0) ? (static_cast<float>(timeMs - t0) / static_cast<float>(t1 - t0)) : 0.0f;

            const OutT v0 = convert(vals[k0 * elemStride]);
            if (header.interpolationType == 0u || k0 == k1 || alpha <= 0.0f) {
                return v0;
            }
            const OutT v1 = convert(vals[k1 * elemStride]);
            if (isSpline) {
                const OutT outTan0 = convert(vals[k0 * elemStride + 2u]);
                const OutT inTan1  = convert(vals[k1 * elemStride + 1u]);
                return spline(v0, outTan0, v1, inTan1, alpha, header.interpolationType);
            }
            return interp(v0, v1, alpha);
        }

        template <typename RawT, typename OutT, typename ConvertFn, typename InterpFn, typename SplineFn, typename BlendFn>
        OutT EvalTrackImpl(const m2::M2TrackHeader& header,
                           const m2::M2TrackPool& pool,
                           const std::vector<RawT>& valuePool,
                           std::span<const uint32_t> globalSeqs,
                           const AnimSampleState& state,
                           OutT defaultVal,
                           ConvertFn&& convert,
                           InterpFn&& interp,
                           SplineFn&& spline,
                           BlendFn&& blend) noexcept {
            if (header.seqRangeCount == 0u) {
                return defaultVal;
            }
            if (header.globalSequence >= 0) {
                const uint32_t gIdx = static_cast<uint32_t>(header.globalSequence);
                const uint32_t dur  = (gIdx < globalSeqs.size()) ? globalSeqs[gIdx] : 0u;
                const uint32_t t    = (dur > 0u) ? (state.globalTimeMs % dur) : 0u;
                return SampleRange(header, pool, valuePool, 0u, t, true, nullptr, defaultVal, convert, interp, spline);
            }

            const OutT curr = SampleRange(header, pool, valuePool, state.seqIndex, state.timeMs, false,
                                          state.currAnim, defaultVal, convert, interp, spline);
            if (state.blendWeight <= 0.0f) {
                return curr;
            }
            const float w = SmoothStep01(state.blendWeight);
            if (w <= 0.0f) {
                return curr;
            }
            const OutT prev = SampleRange(header, pool, valuePool, state.prevSeqIndex, state.prevTimeMs, false,
                                          state.prevAnim, defaultVal, convert, interp, spline);
            return blend(curr, prev, w);
        }

    } // namespace

    uint32_t ResolveSequenceIndex(std::span<const m2::M2Sequence> sequences, uint32_t seqIndex) noexcept {
        const uint32_t count = static_cast<uint32_t>(sequences.size());
        if (seqIndex >= count) {
            return seqIndex;
        }
        uint32_t cur = seqIndex;
        for (uint32_t step = 0u; step < count; ++step) {
            if (cur >= count) {
                return seqIndex;
            }
            if ((sequences[cur].flags & m2::M2SequenceFlags::IsAlias) == 0u) {
                return cur;
            }
            const uint32_t next = sequences[cur].aliasNext;
            if (next == cur || next >= count) {
                return cur;
            }
            cur = next;
        }
        return seqIndex;
    }

    Vec3 EvalTrackVec3(const m2::M2TrackHeader& header,
                       const m2::M2TrackPool& pool,
                       std::span<const uint32_t> globalSeqs,
                       const AnimSampleState& state,
                       Vec3 defaultVal) noexcept {
        return EvalTrackImpl(
            header, pool, pool.vec3Values, globalSeqs, state, defaultVal,
            [](const m2::M2Vec3& v) noexcept { return Vec3{ v.x, v.y, v.z }; },
            [](Vec3 a, Vec3 b, float t) noexcept { return Lerp(a, b, t); },
            [](Vec3 p0, Vec3 outTan0, Vec3 p1, Vec3 inTan1, float t, uint16_t type) noexcept {
                return (type == 3u) ? EvalBezierVec3(p0, outTan0, inTan1, p1, t)
                                    : EvalHermiteVec3(p0, outTan0, p1, inTan1, t);
            },
            [](Vec3 a, Vec3 b, float w) noexcept { return Lerp(a, b, w); });
    }

    Quat EvalTrackCompQuat(const m2::M2TrackHeader& header,
                           const m2::M2TrackPool& pool,
                           std::span<const uint32_t> globalSeqs,
                           const AnimSampleState& state,
                           Quat defaultVal) noexcept {
        return EvalTrackImpl(
            header, pool, pool.compQuatValues, globalSeqs, state, defaultVal,
            [](const m2::M2CompQuat& cq) noexcept { return UnpackCompQuat(cq); },
            [](Quat a, Quat b, float t) noexcept { return Nlerp(a, b, t, true); },
            [](Quat q0, Quat outTan0, Quat q1, Quat inTan1, float t, uint16_t) noexcept {
                return EvalSquadQuat(q0, outTan0, q1, inTan1, t);
            },
            [](Quat a, Quat b, float w) noexcept { return Slerp(a, b, w); });
    }

    Quat EvalTrackQuat(const m2::M2TrackHeader& header,
                       const m2::M2TrackPool& pool,
                       std::span<const uint32_t> globalSeqs,
                       const AnimSampleState& state,
                       Quat defaultVal) noexcept {
        return EvalTrackImpl(
            header, pool, pool.quatValues, globalSeqs, state, defaultVal,
            [](const m2::M2Quat& q) noexcept { return Normalize({ q.x, q.y, q.z, q.w }); },
            [](Quat a, Quat b, float t) noexcept { return Nlerp(a, b, t, true); },
            [](Quat q0, Quat outTan0, Quat q1, Quat inTan1, float t, uint16_t) noexcept {
                return EvalSquadQuat(q0, outTan0, q1, inTan1, t);
            },
            [](Quat a, Quat b, float w) noexcept { return Slerp(a, b, w); });
    }

    float EvalTrackFixed16(const m2::M2TrackHeader& header,
                           const m2::M2TrackPool& pool,
                           std::span<const uint32_t> globalSeqs,
                           const AnimSampleState& state,
                           float defaultVal) noexcept {
        const float rawVal = EvalTrackImpl(
            header, pool, pool.fixed16Values, globalSeqs, state, defaultVal,
            [](uint16_t raw) noexcept {
                return static_cast<float>(static_cast<int16_t>(raw)) * (1.0f / 32767.0f);
            },
            [](float a, float b, float t) noexcept { return Lerp(a, b, t); },
            [](float p0, float outTan0, float p1, float inTan1, float t, uint16_t type) noexcept {
                return (type == 3u) ? EvalBezierScalar(p0, outTan0, inTan1, p1, t)
                                    : EvalHermiteScalar(p0, outTan0, p1, inTan1, t);
            },
            [](float a, float b, float w) noexcept { return Lerp(a, b, w); });
        return std::clamp(rawVal, 0.0f, 1.0f);
    }

    uint8_t EvalTrackU8(const m2::M2TrackHeader& header,
                        const m2::M2TrackPool& pool,
                        std::span<const uint32_t> globalSeqs,
                        const AnimSampleState& state,
                        uint8_t defaultVal) noexcept {
        return EvalTrackImpl(
            header, pool, pool.u8Values, globalSeqs, state, defaultVal,
            [](uint8_t raw) noexcept { return raw; },
            [](uint8_t a, uint8_t b, float t) noexcept { return (t < 0.5f) ? a : b; },
            [](uint8_t a, uint8_t, uint8_t b, uint8_t, float t, uint16_t) noexcept { return (t < 0.5f) ? a : b; },
            [](uint8_t a, uint8_t b, float w) noexcept { return (w < 0.5f) ? a : b; });
    }

} // namespace wxl::vulkan::animation
