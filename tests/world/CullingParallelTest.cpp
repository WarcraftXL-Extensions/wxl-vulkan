// Parallel culling through the host scheduler's task-set table (the runtime scheduler's Table()): CullVisible and
// CullBatch give the same lists with a table and with null.

#include <doctest/doctest.h>

#include "CullingTestSupport.hpp"
#include "wxl/host/runtime/Scheduler.hpp"
#include "wxl/vulkan/world/Culling.hpp"

#include <array>
#include <cstdint>
#include <vector>

using namespace wxl::vulkan::world;
using namespace wxl::vulkan::world::testing;

TEST_CASE("Parallel CullVisible and multi-frustum CullBatch (main + 4 CSM cascades) through the task-set table match single-threaded results") {
    EnsureBestKernelsSelected();

    constexpr size_t kCount = 50000u;
    const BoundsSoA bounds = MakeRandomBounds(kCount, 0xBEEF862u);

    float view[16], proj[16], vp[16];
    const float eye[3] = { 0.0f, 20.0f, -50.0f };
    const float at[3]  = { 0.0f,  0.0f, 150.0f };
    const float up[3]  = { 0.0f,  1.0f,   0.0f };
    MakeLookAtLH(eye, at, up, view);
    MakePerspectiveLH(1.1f, 16.0f / 9.0f, 0.5f, 400.0f, proj);
    Mul4x4(view, proj, vp);

    std::array<CullView, 5> views;
    views[0].frustum           = Frustum::FromViewProjection(vp, true);
    views[0].requiredLayerMask = VisibilityBits::Visible;
    views[0].excludeFlags      = VisibilityBits::Culled;

    // 4 CSM shadow cascades with increasing ortho extents.
    const float cascadeHalf[4] = { 25.0f, 75.0f, 180.0f, 400.0f };
    for (int c = 0; c < 4; ++c) {
        float ortho[16];
        const float h = cascadeHalf[c];
        MakeOrthoOffCenterLH(-h, h, -h, h, -100.0f, 450.0f, ortho);
        views[1 + c].frustum           = Frustum::FromViewProjection(ortho, true);
        views[1 + c].requiredLayerMask = VisibilityBits::Visible | VisibilityBits::ShadowCaster;
        views[1 + c].excludeFlags      = VisibilityBits::Culled;
    }

    wxl::host::runtime::ThreadPlan plan;
    plan.workers = 3u;
    wxl::host::runtime::Scheduler scheduler;
    scheduler.Start(plan, wxl::host::runtime::IoPlan{}, 0u);
    const WXL_HostSchedulerApi* table = scheduler.Table();

    // Single-threaded vs parallel CullVisible parity.
    CullResult stSingle, mtSingle;
    CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, stSingle);
    CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, mtSingle, table, 4096u);
    REQUIRE(mtSingle.visible.size() == stSingle.visible.size());
    CHECK(HandlesEqual(mtSingle.visible, stSingle.visible));
    CHECK(mtSingle.indices == stSingle.indices);

    // Single-threaded vs parallel CullBatch parity against individual CullVisible calls.
    std::array<CullResult, 5> refBatch, stBatch, mtBatch;
    for (size_t v = 0; v < views.size(); ++v) {
        CullVisible(bounds, views[v].frustum, views[v].requiredLayerMask, views[v].excludeFlags, refBatch[v]);
    }
    CullBatch(bounds, views, stBatch, nullptr, 4096u);
    CullBatch(bounds, views, mtBatch, table, 4096u);

    for (size_t v = 0; v < views.size(); ++v) {
        INFO("view index: ", v);
        REQUIRE(stBatch[v].visible.size() == refBatch[v].visible.size());
        CHECK(HandlesEqual(stBatch[v].visible, refBatch[v].visible));
        CHECK(stBatch[v].indices == refBatch[v].indices);

        REQUIRE(mtBatch[v].visible.size() == refBatch[v].visible.size());
        CHECK(HandlesEqual(mtBatch[v].visible, refBatch[v].visible));
        CHECK(mtBatch[v].indices == refBatch[v].indices);
    }
}

namespace {

    bool SameCull(const CullResult& a, const CullResult& b) {
        return a.testedCount == b.testedCount && a.indices == b.indices && HandlesEqual(a.visible, b.visible);
    }

} // namespace

TEST_CASE("CullVisible and CullBatch give the same lists with a task-set table, with a stopped table and with null") {
    EnsureBestKernelsSelected();

    float view[16], proj[16], vp[16];
    const float eye[3] = { 0.0f, 20.0f, -50.0f };
    const float at[3]  = { 0.0f,  0.0f, 150.0f };
    const float up[3]  = { 0.0f,  1.0f,   0.0f };
    MakeLookAtLH(eye, at, up, view);
    MakePerspectiveLH(1.1f, 16.0f / 9.0f, 0.5f, 400.0f, proj);
    Mul4x4(view, proj, vp);

    std::array<CullView, 3> views;
    views[0] = CullView{ Frustum::FromViewProjection(vp, true), VisibilityBits::Visible, VisibilityBits::Culled };
    for (int c = 0; c < 2; ++c) {
        float ortho[16];
        const float h = c == 0 ? 60.0f : 300.0f;
        MakeOrthoOffCenterLH(-h, h, -h, h, -100.0f, 450.0f, ortho);
        views[1 + c] = CullView{ Frustum::FromViewProjection(ortho, true),
                                 VisibilityBits::Visible | VisibilityBits::ShadowCaster, VisibilityBits::Culled };
    }

    wxl::host::runtime::ThreadPlan plan;
    plan.workers = 3u;
    wxl::host::runtime::Scheduler scheduler;
    scheduler.Start(plan, wxl::host::runtime::IoPlan{}, 0u);
    const WXL_HostSchedulerApi* table = scheduler.Table();
    REQUIRE(table != nullptr);
    REQUIRE(table->GetWorkerCount() == 3u);

    // Counts around the chunk and tile sizes (a partial last chunk, one chunk only), and a small and a large chunk size.
    for (const size_t count : { size_t{ 100 }, size_t{ 4097 }, size_t{ 10000 }, size_t{ 30001 } }) {
        const BoundsSoA bounds = MakeRandomBounds(count, 0xC0FFEEu + static_cast<uint32_t>(count));
        for (const uint32_t chunk : { 64u, 4096u }) {
            INFO("count ", count, " chunk ", chunk);

            CullResult viaNull, viaTable;
            CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, viaNull, nullptr, chunk);
            CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, viaTable, table, chunk);
            CHECK(SameCull(viaNull, viaTable));

            std::array<CullResult, 3> batchNull, batchTable;
            CullBatch(bounds, views, batchNull, nullptr, chunk);
            CullBatch(bounds, views, batchTable, table, chunk);
            for (size_t v = 0; v < views.size(); ++v) {
                INFO("view ", v);
                CHECK(SameCull(batchNull[v], batchTable[v]));
            }
        }
    }

    // After Stop the table has no workers: the same calls run on the calling thread, with the same lists.
    scheduler.Stop();
    CHECK(table->GetWorkerCount() == 0u);
    const BoundsSoA bounds = MakeRandomBounds(10000u, 0xFEEDu);
    CullResult      viaNull, viaStopped;
    CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, viaNull, nullptr, 64u);
    CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags, viaStopped, table, 64u);
    CHECK(SameCull(viaNull, viaStopped));
}
