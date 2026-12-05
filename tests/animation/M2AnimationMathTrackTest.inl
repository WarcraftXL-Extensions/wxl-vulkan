// Part of M2AnimationTest.cpp: the math helpers and the track evaluation.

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
