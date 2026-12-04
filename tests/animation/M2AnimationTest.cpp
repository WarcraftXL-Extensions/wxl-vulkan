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

TEST_CASE("M2Math: UnpackCompQuat exact WoW bit mapping, QuatToMat4 parity, ComposeBoneLocal pivot invariance") {
    // Exact bit values verified against Wow.exe 0x00828680:
    //   0x0000 (0) -> -1.0f, 0xFFFF (-1) -> +1.0f, 0x8000 (-32768) -> ~0.0f, 0x7FFF (32767) -> ~0.0f
    CHECK(UnpackCompQuatComponent(0) == doctest::Approx(-1.0f).epsilon(1.0e-6f));
    CHECK(UnpackCompQuatComponent(-1) == doctest::Approx(1.0f).epsilon(1.0e-6f));
    CHECK(UnpackCompQuatComponent(static_cast<int16_t>(-32768)) == doctest::Approx(0.0f).epsilon(1.0e-4f));
    CHECK(UnpackCompQuatComponent(32767) == doctest::Approx(0.0f).epsilon(1.0e-4f));

    // Identity compressed quat (0, 0, 0, +1) -> unit identity
    const Quat qId = UnpackCompQuat({ static_cast<int16_t>(-32768), static_cast<int16_t>(-32768),
                                      static_cast<int16_t>(-32768), static_cast<int16_t>(-1) });
    CHECK(qId.w == doctest::Approx(1.0f).epsilon(1.0e-4f));
    CHECK(std::fabs(qId.x) < 1.0e-4f);

    // Zero-length compressed quat guards cleanly to Identity
    const Quat qZero = Normalize({ 0.0f, 0.0f, 0.0f, 0.0f });
    CHECK(qZero.w == doctest::Approx(1.0f));

    // QuatToMat4 row-vector convention must match RotateVec(q, v) identically across arbitrary axes
    const Quat qArb = QuatFromAxisAngle({ 1.0f, -2.0f, 3.0f }, 1.15f);
    const Mat4 mArb = QuatToMat4(qArb);
    const Vec3 vIn{ 2.5f, -1.25f, 4.0f };
    CheckVec3Near(TransformVec(mArb, vIn), RotateVec(qArb, vIn), 1.0e-5f);

    // Slerp short-arc handles antipodal sign flip
    const Quat qA   = QuatFromAxisAngle({ 0.0f, 0.0f, 1.0f }, 0.2f);
    const Quat qB   = QuatFromAxisAngle({ 0.0f, 0.0f, 1.0f }, 1.0f);
    const Quat qBNeg{ -qB.x, -qB.y, -qB.z, -qB.w };
    const Quat s1   = Slerp(qA, qB, 0.5f);
    const Quat s2   = Slerp(qA, qBNeg, 0.5f);
    CheckVec3Near(RotateVec(s1, { 1.0f, 0.0f, 0.0f }), RotateVec(s2, { 1.0f, 0.0f, 0.0f }), 1.0e-5f);

    // ComposeBoneLocal pivot invariance:
    //   1) Identity TRS -> exact Identity matrix regardless of pivot
    const Vec3 pivot{ 3.0f, -4.0f, 5.0f };
    const Mat4 mId = ComposeBoneLocal(pivot, { 0.0f, 0.0f, 0.0f }, Quat::Identity(), { 1.0f, 1.0f, 1.0f });
    CheckVec3Near(TransformPoint(mId, { 10.0f, 20.0f, 30.0f }), { 10.0f, 20.0f, 30.0f });

    //   2) Rotating & scaling around pivot leaves p == pivot at pivot + T
    const Vec3 T{ 1.0f, 2.0f, -3.0f };
    const Quat R90 = QuatFromAxisAngle({ 0.0f, 0.0f, 1.0f }, kPi * 0.5f);
    const Vec3 S{ 2.0f, 3.0f, 4.0f };
    const Mat4 mTrs = ComposeBoneLocal(pivot, T, R90, S);
    CheckVec3Near(TransformPoint(mTrs, pivot), pivot + T);

    //   3) Point at pivot + (1, 0, 0): scaled by S -> (2, 0, 0), rotated +90 deg Z -> (0, 2, 0), + pivot + T
    CheckVec3Near(TransformPoint(mTrs, pivot + Vec3{ 1.0f, 0.0f, 0.0f }), pivot + T + Vec3{ 0.0f, 2.0f, 0.0f });

    // PackBone3x4 + InvertRigidOrAffine round-trip
    const BoneMat3x4 packed = PackBone3x4(mTrs);
    const Mat4       inv    = InvertRigidOrAffine(mTrs);
    const Mat4       prod   = MulMat4(mTrs, inv);
    CheckVec3Near(TransformPoint(prod, { 7.0f, -2.0f, 9.0f }), { 7.0f, -2.0f, 9.0f }, 1.0e-4f);
    CHECK(packed.row0[3] == doctest::Approx(mTrs.m[12]));
    CHECK(packed.row1[3] == doctest::Approx(mTrs.m[13]));
    CHECK(packed.row2[3] == doctest::Approx(mTrs.m[14]));
}

TEST_CASE("M2TrackEval: Step/Linear, GlobalSequence wrap, Alias cycle guard, External .anim, Crossfade") {
    M2TrackPool pool;

    // Sequence 0: Linear Vec3 (0 ms -> (0,0,0), 1000 ms -> (10,20,30))
    // Sequence 1: Linear Vec3 (0 ms -> (100,0,0), 1000 ms -> (100,0,0))
    const M2TrackHeader linTrack = AddVec3Track(
        pool, 1u, -1,
        {
            { { 0u, 1000u }, { { 0.0f, 0.0f, 0.0f }, { 10.0f, 20.0f, 30.0f } } },
            { { 0u, 1000u }, { { 100.0f, 0.0f, 0.0f }, { 100.0f, 0.0f, 0.0f } } },
        });

    AnimSampleState st{};
    st.seqIndex = 0u;
    st.timeMs   = 250u;
    CheckVec3Near(EvalTrackVec3(linTrack, pool, {}, st, {}), { 2.5f, 5.0f, 7.5f });

    // Clamping past end
    st.timeMs = 5000u;
    CheckVec3Near(EvalTrackVec3(linTrack, pool, {}, st, {}), { 10.0f, 20.0f, 30.0f });

    // Step interpolation (type 0) holds key 0 until key 1 timestamp
    M2TrackHeader stepTrack = linTrack;
    stepTrack.interpolationType = 0u;
    st.timeMs = 999u;
    CheckVec3Near(EvalTrackVec3(stepTrack, pool, {}, st, {}), { 0.0f, 0.0f, 0.0f });

    // Cross-fade with smoothstep: blendWeight = 0.5 -> w = 0.5
    st.seqIndex     = 0u;
    st.timeMs       = 0u; // (0,0,0)
    st.prevSeqIndex = 1u;
    st.prevTimeMs   = 0u; // (100,0,0)
    st.blendWeight  = 0.5f;
    CheckVec3Near(EvalTrackVec3(linTrack, pool, {}, st, {}), { 50.0f, 0.0f, 0.0f });

    // Global sequence wrap (dur = 400 ms, globalTimeMs = 600 ms -> t = 200 ms -> 50%)
    const uint32_t      globalSeqs[1] = { 400u };
    const M2TrackHeader gTrack        = AddVec3Track(
        pool, 1u, 0,
        {
            { { 0u, 400u }, { { 0.0f, 0.0f, 0.0f }, { 8.0f, 0.0f, 0.0f } } },
        });
    st             = {};
    st.globalTimeMs = 600u;
    CheckVec3Near(EvalTrackVec3(gTrack, pool, globalSeqs, st, {}), { 4.0f, 0.0f, 0.0f });

    // Fixed16 track evaluation
    M2TrackHeader f16{};
    f16.interpolationType = 1u;
    f16.globalSequence    = -1;
    f16.seqRangeOffset    = static_cast<uint32_t>(pool.seqRanges.size());
    f16.seqRangeCount     = 1u;
    M2TrackSeqRange fr{};
    fr.timeOffset  = static_cast<uint32_t>(pool.timestamps.size());
    fr.timeCount   = 2u;
    fr.valueOffset = static_cast<uint32_t>(pool.fixed16Values.size());
    fr.valueCount  = 2u;
    pool.timestamps.push_back(0u);
    pool.timestamps.push_back(100u);
    pool.fixed16Values.push_back(0u);
    pool.fixed16Values.push_back(32767u);
    pool.seqRanges.push_back(fr);
    st.timeMs = 50u;
    CHECK(EvalTrackFixed16(f16, pool, {}, st, 1.0f) == doctest::Approx(0.5f).epsilon(1.0e-3f));

    // External .anim track evaluation with bounds protection
    std::vector<uint8_t> extBuf(32u, 0u);
    const uint32_t       extTimes[2] = { 0u, 200u };
    const M2Vec3         extVals[2]  = { { 1.0f, 0.0f, 0.0f }, { 5.0f, 0.0f, 0.0f } };
    std::memcpy(extBuf.data() + 0u, extTimes, sizeof(extTimes));
    std::memcpy(extBuf.data() + 8u, extVals, sizeof(extVals));

    M2TrackHeader extHdr{};
    extHdr.interpolationType = 1u;
    extHdr.globalSequence    = -1;
    extHdr.seqRangeOffset    = static_cast<uint32_t>(pool.seqRanges.size());
    extHdr.seqRangeCount     = 1u;
    M2TrackSeqRange er{};
    er.timeCount          = 2u;
    er.valueCount         = 2u;
    er.rawTimeFileOffset  = 0u;
    er.rawValueFileOffset = 8u;
    er.isExternal         = 1u;
    pool.seqRanges.push_back(er);

    ExternalAnimView extView{ extBuf };
    st.timeMs   = 100u;
    st.currAnim = &extView;
    CheckVec3Near(EvalTrackVec3(extHdr, pool, {}, st, { -1.0f, 0.0f, 0.0f }), { 3.0f, 0.0f, 0.0f });

    // Null external anim safely returns defaultVal
    st.currAnim = nullptr;
    CheckVec3Near(EvalTrackVec3(extHdr, pool, {}, st, { -1.0f, 0.0f, 0.0f }), { -1.0f, 0.0f, 0.0f });

    // Alias resolution & cycle guard
    std::vector<M2Sequence> seqs(4);
    seqs[0].flags = M2SequenceFlags::InlineData;
    seqs[1].flags = M2SequenceFlags::IsAlias; seqs[1].aliasNext = 0u;
    seqs[2].flags = M2SequenceFlags::IsAlias; seqs[2].aliasNext = 3u; // cycle 2 <-> 3
    seqs[3].flags = M2SequenceFlags::IsAlias; seqs[3].aliasNext = 2u;
    CHECK(ResolveSequenceIndex(seqs, 1u) == 0u);
    CHECK(ResolveSequenceIndex(seqs, 2u) == 2u); // cycle broken safely
}

TEST_CASE("M2SkeletonSolver: hierarchy, IgnoreParent*, Billboards, FaceBones/Follow, Wind, out-of-order parent") {
    M2ModelData model;
    model.sequences.resize(1);
    model.sequences[0].duration = 1000u;
    model.sequences[0].flags    = M2SequenceFlags::InlineData;

    // 5 bones:
    //   0: root (translates +5 X, rotates +90 Z, scales 2x)
    //   1: normal child at pivot (1, 0, 0)
    //   2: IgnoreParentTranslate | IgnoreParentScale | IgnoreParentRotation child
    //   3: Spherical billboard bone at pivot (0, 0, 2)
    //   4: Procedural wind sway child bone
    model.bones.resize(5);
    model.bones[0].parentBone  = -1;
    model.bones[0].flags       = M2BoneFlag::Transformed;
    model.bones[0].translation = AddVec3Track(model.tracks, 1u, -1, { { { 0u }, { { 5.0f, 0.0f, 0.0f } } } });
    model.bones[0].rotation    = AddCompQuatTrack(
        model.tracks, 1u, -1,
        { { { 0u }, { PackQuat(QuatFromAxisAngle({ 0.0f, 0.0f, 1.0f }, kPi * 0.5f)) } } });
    model.bones[0].scale       = AddVec3Track(model.tracks, 1u, -1, { { { 0u }, { { 2.0f, 2.0f, 2.0f } } } });

    model.bones[1].parentBone = 0;
    model.bones[1].flags      = M2BoneFlag::Transformed;
    model.bones[1].pivot[0]   = 1.0f;

    model.bones[2].parentBone = 0;
    model.bones[2].flags      = M2BoneFlag::IgnoreParentTranslate | M2BoneFlag::IgnoreParentScale | M2BoneFlag::IgnoreParentRotation;
    model.bones[2].pivot[0]   = 1.0f;

    model.bones[3].parentBone = -1;
    model.bones[3].flags      = M2BoneFlag::SphericalBillboard;
    model.bones[3].pivot[2]   = 2.0f;

    model.bones[4].parentBone = 0;
    model.bones[4].flags      = M2BoneFlag::Transformed;
    model.bones[4].pivot[2]   = 3.0f;

    SkeletonEvalInput in;
    in.model            = &model;
    in.cameraPos[0]     = 0.0f;
    in.cameraPos[1]     = 10.0f;
    in.cameraPos[2]     = 2.0f;
    in.cameraUp[0]      = 0.0f;
    in.cameraUp[1]      = 0.0f;
    in.cameraUp[2]      = 1.0f;
    in.enableWindSway   = true;
    in.wind.dir[0]      = 1.0f;
    in.wind.strength    = 1.0f;
    in.wind.timeSec     = 0.7f;

    Mat4       mats[5];
    BoneMat3x4 gpu[5];
    REQUIRE(EvaluateSkeleton(in, mats, gpu) == 5u);

    // Bone 1 inherits root (scale 2, rot +90 Z, trans +5 X): (1,0,0) -> (2,0,0) -> (0,2,0) -> (5,2,0)
    CheckVec3Near(TransformPoint(mats[1], { 1.0f, 0.0f, 0.0f }), { 5.0f, 2.0f, 0.0f }, 1.0e-3f);

    // Bone 2 ignores parent T, R, S -> identity!
    CheckVec3Near(TransformPoint(mats[2], { 1.0f, 0.0f, 0.0f }), { 1.0f, 0.0f, 0.0f }, 1.0e-4f);

    // Bone 3 SphericalBillboard at (0,0,2) looking at camera (0,10,2): local +X must point along +Y!
    const Vec3 bbPivot = TransformPoint(mats[3], { 0.0f, 0.0f, 2.0f });
    const Vec3 bbAxisX = TransformVec(mats[3], { 1.0f, 0.0f, 0.0f });
    CheckVec3Near(bbPivot, { 0.0f, 0.0f, 2.0f }, 1.0e-4f);
    CheckVec3Near(bbAxisX, { 0.0f, 1.0f, 0.0f }, 1.0e-3f);

    // Bone 4 wind sway rotates bone 4 away from bone 1's pure parent matrix
    const Vec3 b1Dir = TransformVec(mats[1], { 0.0f, 0.0f, 1.0f });
    const Vec3 b4Dir = TransformVec(mats[4], { 0.0f, 0.0f, 1.0f });
    CHECK(Length(b4Dir - b1Dir) > 1.0e-3f);

    // FaceBones procedural override (replace=false) and Follow override (replace=true)
    in.enableWindSway = false;
    BoneOverride ovs[2];
    ovs[0].boneIndex = 1u;
    ovs[0].transform = QuatToMat4(QuatFromAxisAngle({ 0.0f, 0.0f, 1.0f }, kPi * 0.5f));
    ovs[0].replace   = false;
    ovs[1].boneIndex = 2u;
    ovs[1].transform = Mat4::Identity();
    ovs[1].transform.m[12] = 42.0f;
    ovs[1].replace   = true;
    in.overrides = ovs;
    REQUIRE(EvaluateSkeleton(in, mats, gpu) == 5u);
    CheckVec3Near(TransformPoint(mats[2], { 0.0f, 0.0f, 0.0f }), { 42.0f, 0.0f, 0.0f });
    // Bone 1 pivot (1,0,0) still maps to (5,2,0), while pivot+(1,0,0) gets extra +90 deg Z = 180 deg total
    CheckVec3Near(TransformPoint(mats[1], { 2.0f, 0.0f, 0.0f }), { 3.0f, 2.0f, 0.0f }, 1.0e-2f);

    // Out-of-order parent index (bone 0 has parentBone == 1)
    M2ModelData unordered;
    unordered.bones.resize(2);
    unordered.bones[0].parentBone = 1;
    unordered.bones[1].parentBone = -1;
    unordered.bones[1].translation = AddVec3Track(unordered.tracks, 1u, -1, { { { 0u }, { { 0.0f, 7.0f, 0.0f } } } });
    SkeletonEvalInput uIn;
    uIn.model = &unordered;
    Mat4       uMats[2];
    BoneMat3x4 uGpu[2];
    REQUIRE(EvaluateSkeleton(uIn, uMats, uGpu) == 2u);
    CheckVec3Near(TransformPoint(uMats[0], { 0.0f, 0.0f, 0.0f }), { 0.0f, 7.0f, 0.0f });
}

TEST_CASE("M2PhysicsSolver: PFDC chunk parser + XPBD pendulum stability & cone clamp") {
    // Build a synthetic PFDC chunk (SYHP + 4YDB + NIOJ + 2JHS).
    std::vector<uint8_t> pfdc;
    auto pushChunk = [&](const char tag[4], const void* payload, uint32_t sz) {
        const size_t at = pfdc.size();
        pfdc.resize(at + 8u + sz, 0u);
        std::memcpy(pfdc.data() + at, tag, 4u);
        std::memcpy(pfdc.data() + at + 4u, &sz, 4u);
        if (sz > 0u) std::memcpy(pfdc.data() + at + 8u, payload, sz);
    };

    const uint32_t ver = 1u;
    pushChunk("SYHP", &ver, 4u);

    uint8_t body[28] = {};
    const uint16_t bIdx = 1u;
    const float    mass = 2.0f;
    const float    drag = 0.10f;
    std::memcpy(body + 2u, &bIdx, 2u);
    std::memcpy(body + 16u, &mass, 4u);
    std::memcpy(body + 20u, &drag, 4u);
    pushChunk("4YDB", body, sizeof(body));

    uint16_t join[4] = { 0u, 0u, 0u, 0u };
    pushChunk("NIOJ", join, sizeof(join));

    uint8_t shj[28] = {};
    const float coneRad = 0.45f;
    std::memcpy(shj + 24u, &coneRad, 4u);
    pushChunk("2JHS", shj, sizeof(shj));

    std::vector<M2Bone> bones(2);
    bones[0].parentBone = -1;
    bones[0].pivot[2]   = 2.0f;
    bones[1].parentBone = 0;
    bones[1].flags      = M2BoneFlag::Physics | M2BoneFlag::Transformed;
    bones[1].pivot[2]   = 1.5f;

    const PhysicsRig rig = BuildPhysicsRig(bones, pfdc);
    REQUIRE(rig.valid);
    REQUIRE(rig.pfdcVersion == 1u);
    REQUIRE(rig.nodes.size() == 1u);
    CHECK(rig.nodes[0].maxConeRad == doctest::Approx(0.45f));

    PhysicsInstanceState state;
    WindParams           wind{};
    wind.dir[0]   = 1.0f;
    wind.strength = 3.0f; // strong wind to test cone clamp stability

    Mat4       mats[2] = { Mat4::Identity(), Mat4::Identity() };
    BoneMat3x4 gpu[2]  = { BoneMat3x4::Identity(), BoneMat3x4::Identity() };

    for (int step = 0; step < 120; ++step) {
        mats[0] = Mat4::Identity();
        mats[1] = Mat4::Identity();
        StepPhysics(rig, bones, state, 1.0f / 60.0f, wind, Mat4::Identity(), mats, gpu);

        // Verify finiteness and strict cone angle bound relative to restDir
        const Vec3 dir = Normalize(TransformVec(mats[1], rig.nodes[0].restDir));
        CHECK(std::isfinite(dir.x));
        CHECK(std::isfinite(dir.y));
        CHECK(std::isfinite(dir.z));
        const float cosAngle = std::clamp(Dot(dir, rig.nodes[0].restDir), -1.0f, 1.0f);
        CHECK(std::acos(cosAngle) <= coneRad + 1.0e-3f);
    }

    // Wind must have deflected the pendulum away from rest
    const Vec3 finalDir = Normalize(TransformVec(mats[1], rig.nodes[0].restDir));
    CHECK(std::fabs(finalDir.x) > 0.05f);
}

TEST_CASE("M2SkeletonSolver: split-body dual-track evaluation via secondaryBoneMask") {
    M2ModelData model;
    model.sequences.resize(2);
    model.sequences[0].duration = 1000u;
    model.sequences[0].flags    = M2SequenceFlags::InlineData;
    model.sequences[1].duration = 1000u;
    model.sequences[1].flags    = M2SequenceFlags::InlineData;

    // 3 bones:
    //   0: root (lower body, bit 0 = 0 -> seq 0 translates +1 X)
    //   1: lower limb child of 0 (bit 1 = 0 -> seq 0 translates +2 Y)
    //   2: upper torso child of 0 (bit 2 = 1 -> seq 1 translates +10 Z instead of seq 0's +1 Z)
    model.bones.resize(3);
    model.bones[0].parentBone  = -1;
    model.bones[0].flags       = M2BoneFlag::Transformed;
    model.bones[0].translation = AddVec3Track(
        model.tracks, 1u, -1,
        {
            { { 0u }, { { 1.0f, 0.0f, 0.0f } } },
            { { 0u }, { { 99.0f, 0.0f, 0.0f } } },
        });

    model.bones[1].parentBone  = 0;
    model.bones[1].flags       = M2BoneFlag::Transformed;
    model.bones[1].translation = AddVec3Track(
        model.tracks, 1u, -1,
        {
            { { 0u }, { { 0.0f, 2.0f, 0.0f } } },
            { { 0u }, { { 0.0f, 88.0f, 0.0f } } },
        });

    model.bones[2].parentBone  = 0;
    model.bones[2].flags       = M2BoneFlag::Transformed;
    model.bones[2].translation = AddVec3Track(
        model.tracks, 1u, -1,
        {
            { { 0u }, { { 0.0f, 0.0f, 1.0f } } },
            { { 0u }, { { 0.0f, 0.0f, 10.0f } } },
        });

    SkeletonEvalInput in;
    in.model                = &model;
    in.anim.seqIndex        = 0u;
    in.anim.timeMs          = 0u;
    in.hasSecondaryAnim     = true;
    in.secondaryAnim.seqIndex = 1u;
    in.secondaryAnim.timeMs   = 0u;
    in.secondaryBoneMask[0] = (1ull << 2u); // bone 2 uses secondary track

    Mat4       mats[3];
    BoneMat3x4 gpu[3];
    REQUIRE(EvaluateSkeleton(in, mats, gpu) == 3u);

    // Bone 0 uses primary seq 0 (+1, 0, 0)
    CheckVec3Near(TransformPoint(mats[0], { 0.0f, 0.0f, 0.0f }), { 1.0f, 0.0f, 0.0f });
    // Bone 1 uses primary seq 0 (+1, +2, 0)
    CheckVec3Near(TransformPoint(mats[1], { 0.0f, 0.0f, 0.0f }), { 1.0f, 2.0f, 0.0f });
    // Bone 2 inherits root (+1, 0, 0) and uses secondary seq 1 (+0, 0, +10) -> (+1, 0, +10)
    CheckVec3Near(TransformPoint(mats[2], { 0.0f, 0.0f, 0.0f }), { 1.0f, 0.0f, 10.0f });
}

TEST_CASE("M2PhysicsSolver: root inertia transfer, teleport reset, and child-bone propagation") {
    // 3-bone chain: bone 0 (root), bone 1 (physics pendulum), bone 2 (non-physics tassel attached to bone 1).
    std::vector<M2Bone> bones(3);
    bones[0].parentBone = -1;
    bones[0].pivot[2]   = 2.0f;
    bones[1].parentBone = 0;
    bones[1].flags      = M2BoneFlag::Physics | M2BoneFlag::Transformed;
    bones[1].pivot[2]   = 1.5f;
    bones[2].parentBone = 1;
    bones[2].flags      = M2BoneFlag::Transformed;
    bones[2].pivot[2]   = 1.0f;

    const PhysicsRig rig = BuildPhysicsRig(bones, {});
    REQUIRE(rig.valid);
    REQUIRE(rig.nodes.size() == 1u);

    PhysicsInstanceState state;
    WindParams           calm{}; // zero wind: only root motion drives deflection

    Mat4       mats[3] = { Mat4::Identity(), Mat4::Identity(), Mat4::Identity() };
    BoneMat3x4 gpu[3]  = { BoneMat3x4::Identity(), BoneMat3x4::Identity(), BoneMat3x4::Identity() };

    // Frame 0: initialize at world origin
    Mat4 world = Mat4::Identity();
    StepPhysics(rig, bones, state, 1.0f / 60.0f, calm, world, mats, gpu);
    CHECK(state.hasPrevWorld);

    // Accelerate root in +X (0.4 yd/frame for several frames): pendulum trails behind in -X!
    for (int f = 1; f <= 8; ++f) {
        world.m[12] = 0.4f * static_cast<float>(f);
        mats[0]     = Mat4::Identity();
        mats[1]     = Mat4::Identity();
        mats[2]     = Mat4::Identity();
        StepPhysics(rig, bones, state, 1.0f / 60.0f, calm, world, mats, gpu);
    }

    const Vec3 trailDir = Normalize(TransformVec(mats[1], rig.nodes[0].restDir));
    CHECK(trailDir.x < -0.02f); // lags behind +X motion

    // Child bone 2 must inherit bone 1's physics delta rotation identically
    const Vec3 childTip = TransformPoint(mats[2], { 0.0f, 0.0f, 1.0f });
    const Vec3 physTip  = TransformPoint(mats[1], { 0.0f, 0.0f, 1.0f });
    CheckVec3Near(childTip, physTip, 1.0e-4f);

    // Teleport > 10 yd: physics resets cleanly to rest pose with zero velocity spike
    world.m[12] = 500.0f;
    mats[0]     = Mat4::Identity();
    mats[1]     = Mat4::Identity();
    mats[2]     = Mat4::Identity();
    StepPhysics(rig, bones, state, 1.0f / 60.0f, calm, world, mats, gpu);
    const Vec3 afterTpDir = Normalize(TransformVec(mats[1], rig.nodes[0].restDir));
    CheckVec3Near(afterTpDir, rig.nodes[0].restDir, 1.0e-3f);
}

TEST_CASE("M2MaterialEval and Hermite spline interpolation: M2Color, M2TextureWeight, M2TextureTransform") {
    M2ModelData model;
    model.sequences.resize(1);
    model.sequences[0].duration = 2000u;
    model.sequences[0].flags    = M2SequenceFlags::InlineData;
    model.globalSequences       = { 2000u };

    // 1. Cubic Hermite (interpType == 2) Vec3 track:
    //    k0 = { val=(0,0,0), inTan=(0,0,0), outTan=(4,0,0) } at t=0
    //    k1 = { val=(1,2,0), inTan=(4,0,0), outTan=(0,0,0) } at t=1000
    //    At u=0.5: h00=0.5, h10=0.125, h01=0.5, h11=-0.125 ->
    //      x = 0.5*0 + 0.125*4 + 0.5*1 - 0.125*4 = 0.5
    //    Use asymmetric tangents outTan=(4,0,0), inTan=(0,0,0):
    //      x = 0.5*0 + 0.125*4 + 0.5*1 - 0.125*0 = 1.0 (clearly distinct from linear 0.5!)
    M2TrackHeader hermVec{};
    hermVec.interpolationType = 2u;
    hermVec.globalSequence    = -1;
    hermVec.seqRangeOffset    = static_cast<uint32_t>(model.tracks.seqRanges.size());
    hermVec.seqRangeCount     = 1u;
    {
        M2TrackSeqRange r{};
        r.timeOffset  = static_cast<uint32_t>(model.tracks.timestamps.size());
        r.timeCount   = 2u;
        r.valueOffset = static_cast<uint32_t>(model.tracks.vec3Values.size());
        r.valueCount  = 2u; // number of spline keys (3 Vec3 elements per key)
        model.tracks.timestamps.push_back(0u);
        model.tracks.timestamps.push_back(1000u);
        // Key 0: value, inTan, outTan
        model.tracks.vec3Values.push_back({ 0.0f, 0.0f, 0.0f });
        model.tracks.vec3Values.push_back({ 0.0f, 0.0f, 0.0f });
        model.tracks.vec3Values.push_back({ 4.0f, 0.0f, 0.0f });
        // Key 1: value, inTan, outTan
        model.tracks.vec3Values.push_back({ 1.0f, 0.5f, 0.25f });
        model.tracks.vec3Values.push_back({ 0.0f, 0.0f, 0.0f });
        model.tracks.vec3Values.push_back({ 0.0f, 0.0f, 0.0f });
        model.tracks.seqRanges.push_back(r);
    }

    // Hermite fixed16 alpha track: key 0 val=0, outTan=+32767 (1.0); key 1 val=32767 (1.0), inTan=0.
    // At u=0.5: 0.5*0 + 0.125*1.0 + 0.5*1.0 - 0.125*0 = 0.625.
    M2TrackHeader hermAlpha{};
    hermAlpha.interpolationType = 2u;
    hermAlpha.globalSequence    = -1;
    hermAlpha.seqRangeOffset    = static_cast<uint32_t>(model.tracks.seqRanges.size());
    hermAlpha.seqRangeCount     = 1u;
    {
        M2TrackSeqRange r{};
        r.timeOffset  = static_cast<uint32_t>(model.tracks.timestamps.size());
        r.timeCount   = 2u;
        r.valueOffset = static_cast<uint32_t>(model.tracks.fixed16Values.size());
        r.valueCount  = 2u;
        model.tracks.timestamps.push_back(0u);
        model.tracks.timestamps.push_back(1000u);
        model.tracks.fixed16Values.push_back(0u);
        model.tracks.fixed16Values.push_back(0u);
        model.tracks.fixed16Values.push_back(32767u);
        model.tracks.fixed16Values.push_back(32767u);
        model.tracks.fixed16Values.push_back(0u);
        model.tracks.fixed16Values.push_back(0u);
        model.tracks.seqRanges.push_back(r);
    }

    M2Color col{};
    col.color = hermVec;
    col.alpha = hermAlpha;
    model.colors.push_back(col);

    float rgb[3] = {};
    float alpha  = 0.0f;
    EvaluateColorTrack(model, 0u, 0u, 500u, 0u, rgb, alpha);
    CHECK(rgb[0] == doctest::Approx(1.0f).epsilon(1.0e-4f));
    CHECK(rgb[1] == doctest::Approx(0.25f).epsilon(1.0e-4f));
    CHECK(rgb[2] == doctest::Approx(0.125f).epsilon(1.0e-4f));
    CHECK(alpha == doctest::Approx(0.625f).epsilon(1.0e-3f));

    // Endpoints of Hermite track match exact key values.
    EvaluateColorTrack(model, 0u, 0u, 0u, 0u, rgb, alpha);
    CHECK(rgb[0] == doctest::Approx(0.0f).epsilon(1.0e-4f));
    CHECK(alpha == doctest::Approx(0.0f).epsilon(1.0e-4f));
    EvaluateColorTrack(model, 0u, 0u, 1000u, 0u, rgb, alpha);
    CHECK(rgb[0] == doctest::Approx(1.0f).epsilon(1.0e-4f));
    CHECK(alpha == doctest::Approx(1.0f).epsilon(1.0e-3f));

    // Out-of-range color index defaults to white opaque.
    EvaluateColorTrack(model, 99u, 0u, 500u, 0u, rgb, alpha);
    CHECK(rgb[0] == doctest::Approx(1.0f));
    CHECK(rgb[1] == doctest::Approx(1.0f));
    CHECK(rgb[2] == doctest::Approx(1.0f));
    CHECK(alpha == doctest::Approx(1.0f));

    // 2. M2TextureWeight on global sequence (0 ms -> 0.0, 2000 ms -> 1.0).
    M2TextureWeight tw{};
    tw.weight.interpolationType = 1u;
    tw.weight.globalSequence    = 0;
    tw.weight.seqRangeOffset    = static_cast<uint32_t>(model.tracks.seqRanges.size());
    tw.weight.seqRangeCount     = 1u;
    {
        M2TrackSeqRange r{};
        r.timeOffset  = static_cast<uint32_t>(model.tracks.timestamps.size());
        r.timeCount   = 2u;
        r.valueOffset = static_cast<uint32_t>(model.tracks.fixed16Values.size());
        r.valueCount  = 2u;
        model.tracks.timestamps.push_back(0u);
        model.tracks.timestamps.push_back(2000u);
        model.tracks.fixed16Values.push_back(0u);
        model.tracks.fixed16Values.push_back(32767u);
        model.tracks.seqRanges.push_back(r);
    }
    model.texWeights.push_back(tw);
    CHECK(EvaluateTextureWeight(model, 0u, 0u, 0u, 500u) == doctest::Approx(0.25f).epsilon(1.0e-3f));
    CHECK(EvaluateTextureWeight(model, 0u, 0u, 0u, 2500u) == doctest::Approx(0.25f).epsilon(1.0e-3f)); // wraps mod 2000
    CHECK(EvaluateTextureWeight(model, 42u, 0u, 0u, 500u) == doctest::Approx(1.0f));

    // 3. M2TextureTransform: translation (+0.5, +0.25) + 2x scale around (0.5, 0.5) pivot.
    M2TextureTransform xf{};
    xf.translation = AddVec3Track(
        model.tracks, 1u, -1,
        { { { 0u, 1000u }, { { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.25f, 0.0f } } } });
    xf.scale = AddVec3Track(
        model.tracks, 1u, -1,
        { { { 0u, 1000u }, { { 1.0f, 1.0f, 1.0f }, { 2.0f, 2.0f, 1.0f } } } });
    model.texTransforms.push_back(xf);

    float r0[4] = {}, r1[4] = {};
    EvaluateTextureTransform(model, 0u, 0u, 1000u, 0u, r0, r1);
    // At pivot (0.5, 0.5): scaled around pivot -> (0.5, 0.5), then + (0.5, 0.25) -> (1.0, 0.75).
    const float uPivot = r0[0] * 0.5f + r0[1] * 0.5f + r0[3];
    const float vPivot = r1[0] * 0.5f + r1[1] * 0.5f + r1[3];
    CHECK(uPivot == doctest::Approx(1.0f).epsilon(1.0e-4f));
    CHECK(vPivot == doctest::Approx(0.75f).epsilon(1.0e-4f));
    // At (0.0, 0.0): (0 - 0.5)*2 + 0.5 + (0.5, 0.25) = (0.0, -0.25).
    const float uCorner = r0[3];
    const float vCorner = r1[3];
    CHECK(uCorner == doctest::Approx(0.0f).epsilon(1.0e-4f));
    CHECK(vCorner == doctest::Approx(-0.25f).epsilon(1.0e-4f));

    // Out-of-range transform index produces exact identity UV matrix.
    EvaluateTextureTransform(model, 5u, 0u, 500u, 0u, r0, r1);
    CHECK(r0[0] == doctest::Approx(1.0f));
    CHECK(r0[1] == doctest::Approx(0.0f));
    CHECK(r0[3] == doctest::Approx(0.0f));
    CHECK(r1[0] == doctest::Approx(0.0f));
    CHECK(r1[1] == doctest::Approx(1.0f));
    CHECK(r1[3] == doctest::Approx(0.0f));
}
