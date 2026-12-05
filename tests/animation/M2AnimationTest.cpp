// Unit tests for wxl-vulkan-animation: M2Math, M2TrackEval, M2SkeletonSolver, and M2PhysicsSolver.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/animation/M2MaterialEval.hpp"
#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/animation/M2PhysicsSolver.hpp"
#include "wxl/vulkan/animation/M2SkeletonSolver.hpp"
#include "wxl/vulkan/animation/M2TrackEval.hpp"

#include <cmath>
#include <cstring>
#include <vector>

using namespace wxl::vulkan::animation;
using namespace wxl::vulkan::m2;

namespace {

    constexpr float kPi = 3.14159265358979323846f;

    void CheckVec3Near(Vec3 a, Vec3 b, float eps = 1.0e-4f) {
        CHECK(a.x == doctest::Approx(b.x).epsilon(eps));
        CHECK(a.y == doctest::Approx(b.y).epsilon(eps));
        CHECK(a.z == doctest::Approx(b.z).epsilon(eps));
    }

    M2TrackHeader AddVec3Track(M2TrackPool& pool,
                               uint16_t interp,
                               int16_t globalSeq,
                               const std::vector<std::pair<std::vector<uint32_t>, std::vector<M2Vec3>>>& seqKeys) {
        M2TrackHeader hdr{};
        hdr.interpolationType = interp;
        hdr.globalSequence    = globalSeq;
        hdr.seqRangeOffset    = static_cast<uint32_t>(pool.seqRanges.size());
        hdr.seqRangeCount     = static_cast<uint32_t>(seqKeys.size());
        for (const auto& [times, vals] : seqKeys) {
            M2TrackSeqRange r{};
            r.timeOffset  = static_cast<uint32_t>(pool.timestamps.size());
            r.timeCount   = static_cast<uint32_t>(times.size());
            r.valueOffset = static_cast<uint32_t>(pool.vec3Values.size());
            r.valueCount  = static_cast<uint32_t>(vals.size());
            pool.timestamps.insert(pool.timestamps.end(), times.begin(), times.end());
            pool.vec3Values.insert(pool.vec3Values.end(), vals.begin(), vals.end());
            pool.seqRanges.push_back(r);
        }
        return hdr;
    }

    M2TrackHeader AddCompQuatTrack(M2TrackPool& pool,
                                   uint16_t interp,
                                   int16_t globalSeq,
                                   const std::vector<std::pair<std::vector<uint32_t>, std::vector<M2CompQuat>>>& seqKeys) {
        M2TrackHeader hdr{};
        hdr.interpolationType = interp;
        hdr.globalSequence    = globalSeq;
        hdr.seqRangeOffset    = static_cast<uint32_t>(pool.seqRanges.size());
        hdr.seqRangeCount     = static_cast<uint32_t>(seqKeys.size());
        for (const auto& [times, vals] : seqKeys) {
            M2TrackSeqRange r{};
            r.timeOffset  = static_cast<uint32_t>(pool.timestamps.size());
            r.timeCount   = static_cast<uint32_t>(times.size());
            r.valueOffset = static_cast<uint32_t>(pool.compQuatValues.size());
            r.valueCount  = static_cast<uint32_t>(vals.size());
            pool.timestamps.insert(pool.timestamps.end(), times.begin(), times.end());
            pool.compQuatValues.insert(pool.compQuatValues.end(), vals.begin(), vals.end());
            pool.seqRanges.push_back(r);
        }
        return hdr;
    }

    M2CompQuat PackQuat(Quat q) {
        q = Normalize(q);
        return {
            PackCompQuatComponent(q.x),
            PackCompQuatComponent(q.y),
            PackCompQuatComponent(q.z),
            PackCompQuatComponent(q.w),
        };
    }

} // namespace

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "M2AnimationMathTrackTest.inl"
#include "M2AnimationSolverTest.inl"
#include "M2AnimationSplineMaterialTest.inl"
