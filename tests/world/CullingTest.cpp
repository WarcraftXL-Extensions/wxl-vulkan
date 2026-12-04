// Unit & performance tests for SIMD frustum & shadow cascade culling:
// * Frustum::FromViewProjection correctness (row-major, D3D [0,1] depth, all 6 planes, edges, behind camera, ortho)
// * Bit-exact parity across Scalar, SSE2, AVX2, and AVX-512 (guarded by CpuFeatures) over edge sizes and 50,000 AABBs
// * Visibility flag / layer mask filtering & attached child inheriting root visibility via BoundsSoA
// * 50,000 AABB performance benchmark verifying < 0.3 ms (single-threaded and through the host scheduler table).
// The parallel parity tests are in CullingParallelTest.cpp.

#include <doctest/doctest.h>

#include "CullingTestSupport.hpp"
#include "wxl/host/cpu/Features.hpp"
#include "wxl/host/kernels/Kernels.hpp"
#include "wxl/host/runtime/Scheduler.hpp"
#include "wxl/vulkan/world/Culling.hpp"
#include "wxl/vulkan/world/WorldRegistry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace wxl::vulkan::world;
using namespace wxl::vulkan::world::testing;

TEST_CASE("Frustum::FromViewProjection accurately culls boxes against all 6 D3D [0,1] planes") {
    EnsureBestKernelsSelected();

    // 90 deg FOV, aspect 1.0, near=1, far=100, looking down +Z from origin:
    // At depth z in [1, 100], visible x in [-z, +z], visible y in [-z, +z].
    constexpr float kPiOver2 = 1.57079632679f;
    float proj[16];
    MakePerspectiveLH(kPiOver2, 1.0f, 1.0f, 100.0f, proj);
    const Frustum frustum = Frustum::FromViewProjection(proj, true);

    BoundsSoA bounds;
    auto addBox = [&](uint32_t id, float x0, float y0, float z0, float x1, float y1, float z1) {
        WorldBounds wb{ { x0, y0, z0 }, { x1, y1, z1 } };
        bounds.Push(EntityHandle{ id }, VisibilityBits::Visible, wb);
    };

    // 1: Well inside
    addBox(1,  -1.0f,  -1.0f,  10.0f,   1.0f,   1.0f,  12.0f);
    // 2: Outside left (at z=10, left plane is x=-10)
    addBox(2, -15.0f,  -1.0f,   9.0f, -11.0f,   1.0f,  10.0f);
    // 3: Outside right
    addBox(3,  11.0f,  -1.0f,   9.0f,  15.0f,   1.0f,  10.0f);
    // 4: Outside bottom
    addBox(4,  -1.0f, -15.0f,   9.0f,   1.0f, -11.0f,  10.0f);
    // 5: Outside top
    addBox(5,  -1.0f,  11.0f,   9.0f,   1.0f,  15.0f,  10.0f);
    // 6: Outside near (in front of near plane z=1)
    addBox(6,  -0.2f,  -0.2f,   0.1f,   0.2f,   0.2f,   0.9f);
    // 7: Outside far (beyond z=100)
    addBox(7,  -1.0f,  -1.0f, 100.5f,   1.0f,   1.0f, 105.0f);
    // 8: Behind camera (negative z)
    addBox(8,  -1.0f,  -1.0f, -20.0f,   1.0f,   1.0f, -10.0f);
    // 9: Intersecting left edge (x=-12..-9 at z=10 -> overlaps x=-10)
    addBox(9, -12.0f,  -1.0f,   9.5f,  -9.0f,   1.0f,  10.5f);
    // 10: Intersecting near plane (z=0.5..1.5)
    addBox(10, -0.5f,  -0.5f,   0.5f,   0.5f,   0.5f,   1.5f);
    // 11: Intersecting far plane (z=99..102)
    addBox(11, -1.0f,  -1.0f,  99.0f,   1.0f,   1.0f, 102.0f);

    CullResult res;
    CullVisible(bounds, frustum, VisibilityBits::Visible, VisibilityBits::Culled, res);

    REQUIRE(res.testedCount == 11u);
    REQUIRE(res.visible.size() == 4u);
    CHECK(res.visible[0] == EntityHandle{ 1u });
    CHECK(res.visible[1] == EntityHandle{ 9u });
    CHECK(res.visible[2] == EntityHandle{ 10u });
    CHECK(res.visible[3] == EntityHandle{ 11u });

    // Also verify rotated camera (view * proj) and orthographic shadow frustum.
    const float eye[3] = { 50.0f, 10.0f, -20.0f };
    const float at[3]  = { 50.0f, 10.0f,  30.0f };
    const float up[3]  = {  0.0f,  1.0f,   0.0f };
    float view[16], viewProj[16];
    MakeLookAtLH(eye, at, up, view);
    Mul4x4(view, proj, viewProj);
    const Frustum camFrustum = Frustum::FromViewProjection(viewProj, true);

    BoundsSoA camBounds;
    camBounds.Push(EntityHandle{ 101u }, VisibilityBits::Visible, WorldBounds{ { 49.0f, 9.0f, 0.0f }, { 51.0f, 11.0f, 2.0f } });
    camBounds.Push(EntityHandle{ 102u }, VisibilityBits::Visible, WorldBounds{ { 49.0f, 9.0f, -30.0f }, { 51.0f, 11.0f, -25.0f } });
    CullVisible(camBounds, camFrustum, VisibilityBits::Visible, 0u, res);
    REQUIRE(res.visible.size() == 1u);
    CHECK(res.visible[0] == EntityHandle{ 101u });

    float ortho[16];
    MakeOrthoOffCenterLH(-25.0f, 25.0f, -25.0f, 25.0f, 0.0f, 100.0f, ortho);
    const Frustum orthoFrustum = Frustum::FromViewProjection(ortho, true);
    BoundsSoA orthoBounds;
    orthoBounds.Push(EntityHandle{ 201u }, VisibilityBits::Visible, WorldBounds{ { -20.0f, -20.0f, 10.0f }, { -18.0f, -18.0f, 12.0f } });
    orthoBounds.Push(EntityHandle{ 202u }, VisibilityBits::Visible, WorldBounds{ {  26.0f,   0.0f, 10.0f }, {  30.0f,   2.0f, 12.0f } });
    orthoBounds.Push(EntityHandle{ 203u }, VisibilityBits::Visible, WorldBounds{ {   0.0f,   0.0f, -5.0f }, {   2.0f,   2.0f, -1.0f } });
    CullVisible(orthoBounds, orthoFrustum, VisibilityBits::Visible, 0u, res);
    REQUIRE(res.visible.size() == 1u);
    CHECK(res.visible[0] == EntityHandle{ 201u });
}

TEST_CASE("SIMD frustum culling variants (Scalar / SSE2 / AVX2 / AVX-512) are bit-exact across edge sizes and 50,000 AABBs") {
    const wxl::host::cpu::Features features = wxl::host::cpu::Detect();
    const wxl::host::kernels::Level top     = wxl::host::kernels::Supported(features);

    float proj[16], view[16], vp[16];
    const float eye[3] = { 15.0f, -25.0f, 10.0f };
    const float at[3]  = { 80.0f,  40.0f, 120.0f };
    const float up[3]  = {  0.0f,   1.0f,   0.0f };
    MakeLookAtLH(eye, at, up, view);
    MakePerspectiveLH(1.1f, 16.0f / 9.0f, 0.5f, 350.0f, proj);
    Mul4x4(view, proj, vp);
    const Frustum frustum = Frustum::FromViewProjection(vp, true);

    constexpr size_t kMaxCount = 50000u;
    const BoundsSoA bounds = MakeRandomBounds(kMaxCount, 0xC011862u);

    const size_t testSizes[] = { 0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1000, kMaxCount };
    std::vector<uint32_t> scalarIdx(kMaxCount), simdIdx(kMaxCount);
    std::vector<uint8_t>  scalarMask(kMaxCount), simdMask(kMaxCount);

    const wxl::host::kernels::Level levels[] = {
        wxl::host::kernels::Level::Sse2,
        wxl::host::kernels::Level::Avx2,
        wxl::host::kernels::Level::Avx512,
    };

    for (const wxl::host::kernels::Level lvl : levels) {
        if (lvl > top) {
            MESSAGE("Skipping ISA level " << std::string(wxl::host::kernels::LevelName(lvl)) << " (unsupported by host CPU)");
            continue;
        }
        const wxl::host::kernels::Table table = wxl::host::kernels::TableFor(lvl);
        INFO("ISA level: ", std::string(wxl::host::kernels::LevelName(lvl)));

        for (const size_t n : testSizes) {
            const size_t refCount = wxl::host::kernels::CullFrustumIndicesScalar(
                frustum.nx, frustum.ny, frustum.nz, frustum.d,
                bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                n, scalarIdx.data());

            const size_t gotCount = table.cullFrustumIndices(
                frustum.nx, frustum.ny, frustum.nz, frustum.d,
                bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                n, simdIdx.data());

            REQUIRE(gotCount == refCount);
            if (refCount > 0) {
                CHECK(std::memcmp(simdIdx.data(), scalarIdx.data(), refCount * sizeof(uint32_t)) == 0);
            }

            wxl::host::kernels::CullFrustumMaskScalar(
                frustum.nx, frustum.ny, frustum.nz, frustum.d,
                bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                n, scalarMask.data());

            table.cullFrustumMask(
                frustum.nx, frustum.ny, frustum.nz, frustum.d,
                bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                n, simdMask.data());

            if (n > 0) {
                CHECK(std::memcmp(simdMask.data(), scalarMask.data(), n) == 0);
            }

            // Cross-check indices and mask consistency against each other.
            size_t maskPop = 0;
            for (size_t i = 0; i < n; ++i) {
                if (simdMask[i] != 0u) {
                    REQUIRE(maskPop < gotCount);
                    CHECK(simdIdx[maskPop] == static_cast<uint32_t>(i));
                    ++maskPop;
                }
            }
            CHECK(maskPop == gotCount);
        }

        // Also test unaligned sub-slice offset (offset = 3 floats -> 12 bytes, non-16/32/64B aligned).
        constexpr size_t kOffset = 3u;
        constexpr size_t kSliceN = 1003u;
        const size_t refSlice = wxl::host::kernels::CullFrustumIndicesScalar(
            frustum.nx, frustum.ny, frustum.nz, frustum.d,
            bounds.minX.data() + kOffset, bounds.minY.data() + kOffset, bounds.minZ.data() + kOffset,
            bounds.maxX.data() + kOffset, bounds.maxY.data() + kOffset, bounds.maxZ.data() + kOffset,
            kSliceN, scalarIdx.data());
        const size_t gotSlice = table.cullFrustumIndices(
            frustum.nx, frustum.ny, frustum.nz, frustum.d,
            bounds.minX.data() + kOffset, bounds.minY.data() + kOffset, bounds.minZ.data() + kOffset,
            bounds.maxX.data() + kOffset, bounds.maxY.data() + kOffset, bounds.maxZ.data() + kOffset,
            kSliceN, simdIdx.data());
        REQUIRE(gotSlice == refSlice);
        CHECK(std::memcmp(simdIdx.data(), scalarIdx.data(), refSlice * sizeof(uint32_t)) == 0);
    }
}

TEST_CASE("Visibility flags filtering and attached child inheritance via BoundsSoA") {
    EnsureBestKernelsSelected();

    WorldRegistry world;
    const EntityHandle visiblePlayer  = world.Create();
    const EntityHandle attachedWeapon = world.Create();
    const EntityHandle nonShadowDecal = world.Create();
    const EntityHandle culledProp     = world.Create();
    const EntityHandle hiddenEntity   = world.Create();

    const float qIdent[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    const float sOne[3]   = { 1.0f, 1.0f, 1.0f };
    const float pIn[3]    = { 0.0f, 0.0f, 20.0f };
    const float pZero[3]  = { 0.0f, 0.0f,  0.0f }; // local origin; would be behind near plane if tested as root!
    const float mn[3]     = { -1.0f, -1.0f, -1.0f };
    const float mx[3]     = {  1.0f,  1.0f,  1.0f };

    world.SetTransform(visiblePlayer, pIn, qIdent, sOne);
    world.SetLocalBounds(visiblePlayer, mn, mx);
    world.SetVisibility(visiblePlayer, VisibilityBits::Visible | VisibilityBits::ShadowCaster);

    // Weapon attached to player: local transform at (0,0,0), excluded from BoundsSoA so it inherits player visibility.
    world.SetTransform(attachedWeapon, pZero, qIdent, sOne);
    world.SetLocalBounds(attachedWeapon, mn, mx);
    REQUIRE(world.SetAttachment(attachedWeapon, visiblePlayer, 1u));

    world.SetTransform(nonShadowDecal, pIn, qIdent, sOne);
    world.SetLocalBounds(nonShadowDecal, mn, mx);
    world.SetVisibility(nonShadowDecal, VisibilityBits::Visible); // no ShadowCaster

    world.SetTransform(culledProp, pIn, qIdent, sOne);
    world.SetLocalBounds(culledProp, mn, mx);
    world.SetVisibility(culledProp, VisibilityBits::Visible | VisibilityBits::ShadowCaster | VisibilityBits::Culled);

    world.SetTransform(hiddenEntity, pIn, qIdent, sOne);
    world.SetLocalBounds(hiddenEntity, mn, mx);
    world.SetVisibility(hiddenEntity, 0u); // neither Visible nor ShadowCaster

    const WorldUpdateStats stats = world.UpdateWorldTransforms(true);
    CHECK(stats.boundsSynced == 4u); // attachedWeapon is NOT in BoundsSoA

    float proj[16];
    MakePerspectiveLH(1.57079632679f, 1.0f, 1.0f, 100.0f, proj);
    const Frustum frustum = Frustum::FromViewProjection(proj, true);

    // Main camera pass: require Visible, exclude Culled.
    CullResult mainRes;
    CullVisible(world.CullBounds(), frustum, VisibilityBits::Visible, VisibilityBits::Culled, mainRes);
    REQUIRE(mainRes.visible.size() == 2u);
    CHECK(ContainsEntity(mainRes.visible, visiblePlayer));
    CHECK(ContainsEntity(mainRes.visible, nonShadowDecal));
    CHECK(!ContainsEntity(mainRes.visible, attachedWeapon)); // inherits visibility from visiblePlayer
    CHECK(!ContainsEntity(mainRes.visible, culledProp));
    CHECK(!ContainsEntity(mainRes.visible, hiddenEntity));

    // Shadow pass: require Visible | ShadowCaster, exclude Culled.
    CullResult shadowRes;
    CullVisible(world.CullBounds(), frustum,
                VisibilityBits::Visible | VisibilityBits::ShadowCaster,
                VisibilityBits::Culled,
                shadowRes);
    REQUIRE(shadowRes.visible.size() == 1u);
    CHECK(shadowRes.visible[0] == visiblePlayer);
}

TEST_CASE("50,000 AABBs frustum culling benchmark (< 0.3 ms target)") {
    EnsureBestKernelsSelected();

    const wxl::host::cpu::Features features = wxl::host::cpu::Detect();
    const wxl::host::kernels::Level top     = wxl::host::kernels::Supported(features);

    constexpr size_t kCount = 50000u;
    const BoundsSoA bounds = MakeRandomBounds(kCount, 0x50000u);

    float view[16], proj[16], vp[16];
    const float eye[3] = { 0.0f, 30.0f, -80.0f };
    const float at[3]  = { 0.0f,  0.0f, 200.0f };
    const float up[3]  = { 0.0f,  1.0f,   0.0f };
    MakeLookAtLH(eye, at, up, view);
    MakePerspectiveLH(1.1f, 16.0f / 9.0f, 0.5f, 450.0f, proj);
    Mul4x4(view, proj, vp);
    const Frustum mainFrustum = Frustum::FromViewProjection(vp, true);

    constexpr int kWarmup = 10;
    constexpr int kIters  = 200;

    // 1. Raw kernel benchmark per supported ISA.
    std::vector<uint32_t> rawOut(kCount);
    auto benchRaw = [&](const char* name, wxl::host::kernels::CullFrustumIndicesFn fn) -> double {
        size_t vis = 0;
        for (int i = 0; i < kWarmup; ++i) {
            vis = fn(mainFrustum.nx, mainFrustum.ny, mainFrustum.nz, mainFrustum.d,
                     bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                     bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                     kCount, rawOut.data());
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t acc = 0;
        for (int i = 0; i < kIters; ++i) {
            acc += fn(mainFrustum.nx, mainFrustum.ny, mainFrustum.nz, mainFrustum.d,
                      bounds.minX.data(), bounds.minY.data(), bounds.minZ.data(),
                      bounds.maxX.data(), bounds.maxY.data(), bounds.maxZ.data(),
                      kCount, rawOut.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double msPerCall = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
        std::printf("  raw kernel %-6s (50k AABBs, %zu visible): %.4f ms\n", name, vis, msPerCall);
        CHECK(acc == vis * static_cast<size_t>(kIters));
        return msPerCall;
    };

    std::printf("wxl-vulkan-world-tests culling benchmark (active ISA=%s):\n",
                wxl::host::kernels::LevelName(wxl::host::kernels::Current().table.cullLevel));
    benchRaw("scalar", &wxl::host::kernels::CullFrustumIndicesScalar);
    benchRaw("sse2",   wxl::host::kernels::TableFor(wxl::host::kernels::Level::Sse2).cullFrustumIndices);
    if (top >= wxl::host::kernels::Level::Avx2) {
        benchRaw("avx2", wxl::host::kernels::TableFor(wxl::host::kernels::Level::Avx2).cullFrustumIndices);
    }
    if (top >= wxl::host::kernels::Level::Avx512) {
        benchRaw("avx512", wxl::host::kernels::TableFor(wxl::host::kernels::Level::Avx512).cullFrustumIndices);
    }

    // 2. High-level CullVisible single-threaded and multithreaded through the runtime scheduler's task-set table.
    CullResult stRes, mtRes;
    stRes.Reserve(kCount);
    mtRes.Reserve(kCount);

    for (int i = 0; i < kWarmup; ++i) {
        CullVisible(bounds, mainFrustum, VisibilityBits::Visible, VisibilityBits::Culled, stRes);
    }
    const auto st0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        CullVisible(bounds, mainFrustum, VisibilityBits::Visible, VisibilityBits::Culled, stRes);
    }
    const auto st1 = std::chrono::steady_clock::now();
    const double stMs = std::chrono::duration<double, std::milli>(st1 - st0).count() / static_cast<double>(kIters);

    wxl::host::runtime::ThreadPlan plan;
    const unsigned hardware = std::thread::hardware_concurrency();
    plan.workers            = hardware > 1u ? hardware - 1u : 1u;
    wxl::host::runtime::Scheduler scheduler;
    scheduler.Start(plan, wxl::host::runtime::IoPlan{}, 0u);
    const WXL_HostSchedulerApi* table = scheduler.Table();
    for (int i = 0; i < kWarmup; ++i) {
        CullVisible(bounds, mainFrustum, VisibilityBits::Visible, VisibilityBits::Culled, mtRes, table, 4096u);
    }
    const auto mt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        CullVisible(bounds, mainFrustum, VisibilityBits::Visible, VisibilityBits::Culled, mtRes, table, 4096u);
    }
    const auto mt1 = std::chrono::steady_clock::now();
    const double mtMs = std::chrono::duration<double, std::milli>(mt1 - mt0).count() / static_cast<double>(kIters);

    // 3. Multi-frustum CullBatch (main camera + 4 CSM shadow cascades).
    std::array<CullView, 5> views;
    views[0] = CullView{ mainFrustum, VisibilityBits::Visible, VisibilityBits::Culled };
    const float cascadeHalf[4] = { 25.0f, 75.0f, 180.0f, 400.0f };
    for (int c = 0; c < 4; ++c) {
        float ortho[16];
        const float h = cascadeHalf[c];
        MakeOrthoOffCenterLH(-h, h, -h, h, -100.0f, 450.0f, ortho);
        views[1 + c] = CullView{
            Frustum::FromViewProjection(ortho, true),
            VisibilityBits::Visible | VisibilityBits::ShadowCaster,
            VisibilityBits::Culled,
        };
    }
    std::array<CullResult, 5> batchSt, batchMt;
    for (auto& r : batchSt) r.Reserve(kCount);
    for (auto& r : batchMt) r.Reserve(kCount);

    for (int i = 0; i < kWarmup; ++i) CullBatch(bounds, views, batchSt, nullptr, 4096u);
    const auto bst0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) CullBatch(bounds, views, batchSt, nullptr, 4096u);
    const auto bst1 = std::chrono::steady_clock::now();
    const double batchStMs = std::chrono::duration<double, std::milli>(bst1 - bst0).count() / static_cast<double>(kIters);

    for (int i = 0; i < kWarmup; ++i) CullBatch(bounds, views, batchMt, table, 4096u);
    const auto bmt0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) CullBatch(bounds, views, batchMt, table, 4096u);
    const auto bmt1 = std::chrono::steady_clock::now();
    const double batchMtMs = std::chrono::duration<double, std::milli>(bmt1 - bmt0).count() / static_cast<double>(kIters);

    scheduler.Stop();

    std::printf("  CullVisible ST    (50k AABBs, %zu visible): %.4f ms\n", stRes.VisibleCount(), stMs);
    std::printf("  CullVisible MT    (50k AABBs, %zu visible): %.4f ms\n", mtRes.VisibleCount(), mtMs);
    std::printf("  CullBatch 5-view ST (50k AABBs): %.4f ms\n", batchStMs);
    std::printf("  CullBatch 5-view MT (50k AABBs): %.4f ms\n", batchMtMs);

    CHECK(HandlesEqual(stRes.visible, mtRes.visible));
    CHECK(stMs < 0.3);
    CHECK(mtMs < 0.3);
}
