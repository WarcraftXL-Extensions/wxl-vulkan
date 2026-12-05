// Part of GxCaptureTest.cpp: the NativeM2 delta filter (transform jitter, M2AN throttling).

TEST_CASE("NativeM2 delta filter: epsilon transform jitter suppression and steady-rate M2AN throttling")
{
    namespace nmd = wxl::vulkan::extension::gx::nativem2::detail;

    // 1. Epsilon transform delta filter.
    cap::NativeM2InstanceRecord base{};
    base.slotId       = 7u;
    base.modelKey     = 0x123456789ABCDEF0ull;
    base.diffuseScale = 240u;
    base.fadeAlpha    = 255u;
    base.worldRow0[0] = 1.0f; base.worldRow0[3] = 100.0f;
    base.worldRow1[1] = 1.0f; base.worldRow1[3] = -50.0f;
    base.worldRow2[2] = 1.0f; base.worldRow2[3] = 12.5f;

    nmd::TransformSnapshot snap{};
    nmd::StoreTransformSnapshot(snap, base);

    cap::NativeM2InstanceRecord jittered = base;
    jittered.worldRow0[0] += 5.0e-5f; // <= 1e-4 rotation noise
    jittered.worldRow1[2] -= 8.0e-5f;
    jittered.worldRow0[3] += 3.0e-4f; // <= 5e-4 translation noise (0.3 mm)
    jittered.worldRow2[3] -= 4.0e-4f;
    CHECK(nmd::IsTransformWithinEpsilon(snap, jittered));

    cap::NativeM2InstanceRecord moved = base;
    moved.worldRow0[3] += 6.0e-4f; // > 0.5 mm -> must upsert
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, moved));

    cap::NativeM2InstanceRecord rotated = base;
    rotated.worldRow0[1] += 2.0e-4f; // > 1e-4 -> must upsert
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, rotated));

    cap::NativeM2InstanceRecord faded = base;
    faded.fadeAlpha = 200u;
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, faded));

    cap::NativeM2InstanceRecord nanRec = base;
    nanRec.worldRow0[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, nanRec));

    // 2. Steady-rate M2AN delta predictor.
    nmd::SteadyAnimTracker tracker{};
    uint32_t               emittedCount = 0u;
    uint32_t               steadyEmits  = 0u;
    for (uint32_t f = 0u; f < 100u; ++f)
    {
        cap::NativeM2AnimRecord rec{};
        rec.slotId   = 7u;
        rec.seqIndex = 4u;
        rec.timeMs   = f * 16u;
        rec.flags    = cap::kNativeM2AnimUseCustomTime;
        if (nmd::FilterAnimRecord(tracker, 1000u + f * 16u, rec))
        {
            ++emittedCount;
            if ((rec.flags & cap::kNativeM2AnimSteadyRate) != 0u)
            {
                ++steadyEmits;
            }
        }
    }
    // Frames 0, 1 (confirm), and 2 (enter steady-rate) emit; frames 3..99 are throttled.
    CHECK(emittedCount == 3u);
    CHECK(steadyEmits == 1u);

    // Same-frame pass 1 (sceneDelta == 0) must not emit a duplicate M2AN.
    {
        cap::NativeM2AnimRecord pass1{};
        pass1.slotId   = 7u;
        pass1.seqIndex = 4u;
        pass1.timeMs   = 99u * 16u;
        pass1.flags    = cap::kNativeM2AnimUseCustomTime;
        CHECK_FALSE(nmd::FilterAnimRecord(tracker, 1000u + 99u * 16u, pass1));
    }

    // Immediate pause (death/chest clamp): scene advances by 16 ms while timeMs stops advancing.
    {
        cap::NativeM2AnimRecord paused{};
        paused.slotId   = 7u;
        paused.seqIndex = 4u;
        paused.timeMs   = 99u * 16u;
        paused.flags    = cap::kNativeM2AnimUseCustomTime;
        REQUIRE(nmd::FilterAnimRecord(tracker, 1000u + 100u * 16u, paused));
        CHECK((paused.flags & cap::kNativeM2AnimSteadyRate) == 0u);
    }

    // Subsequent paused frames must be skipped.
    {
        cap::NativeM2AnimRecord paused2{};
        paused2.slotId   = 7u;
        paused2.seqIndex = 4u;
        paused2.timeMs   = 99u * 16u;
        paused2.flags    = cap::kNativeM2AnimUseCustomTime;
        CHECK_FALSE(nmd::FilterAnimRecord(tracker, 1000u + 101u * 16u, paused2));
    }

    // Sequence loop wrap (timeMs jumps back to 6 ms) must emit immediately without steady flag.
    {
        cap::NativeM2AnimRecord wrapped{};
        wrapped.slotId   = 7u;
        wrapped.seqIndex = 4u;
        wrapped.timeMs   = 6u;
        wrapped.flags    = cap::kNativeM2AnimUseCustomTime;
        REQUIRE(nmd::FilterAnimRecord(tracker, 1000u + 102u * 16u, wrapped));
        CHECK((wrapped.flags & cap::kNativeM2AnimSteadyRate) == 0u);
    }
}
