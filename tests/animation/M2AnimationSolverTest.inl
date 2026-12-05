// Part of M2AnimationTest.cpp: the skeleton and physics solvers.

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
