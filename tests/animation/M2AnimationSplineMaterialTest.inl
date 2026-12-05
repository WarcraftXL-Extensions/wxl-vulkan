// Part of M2AnimationTest.cpp: the material evaluation and the Hermite spline interpolation.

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
