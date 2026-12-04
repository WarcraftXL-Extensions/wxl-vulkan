// CPU unit tests and Vulkan 1.3 GPU validation tests for Clustered Forward+ 3D Light Grid:
//   1. Logarithmic depth slice math (ComputeSliceParams, DepthToSlice, SliceDepth) and struct layouts.
//   2. GPU cluster AABB construction & light culling with known point lights (center-near, top-left-mid,
//      bottom-right-far, multi-cluster, disabled, behind-camera, outside-frustum, and translated camera).
//   3. 1,024 point light GPU stress test under Vulkan 1.3 validation (0 errors, 0 warnings).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/LightGrid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::frame;

namespace {

    struct LogCounters {
        uint32_t errors = 0;
        uint32_t warnings = 0;
    };

    void LogPrint(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    struct PerspectiveSetup {
        LightGridView view;
        float xScale = 1.0f;
        float yScale = 1.0f;
    };

    /// Builds a row-major Direct3D [0, 1] LH perspective projection and its exact inverse
    /// matching NativeInterface.h (x right, y up, +z forward; mul(rowVec, mat)).
    PerspectiveSetup MakePerspectiveView(float fovYRadians, float nearZ, float farZ,
                                         uint32_t width, uint32_t height,
                                         float eyeX = 0.0f, float eyeY = 0.0f, float eyeZ = 0.0f) {
        PerspectiveSetup setup;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        const float yScale = 1.0f / std::tan(0.5f * fovYRadians);
        const float xScale = yScale / aspect;
        const float b = farZ / (farZ - nearZ);
        const float a = -nearZ * farZ / (farZ - nearZ);

        // View matrix: pure translation by -eye (camera looks along +Z, +X right, +Y up).
        setup.view.view[0] = 1.0f;
        setup.view.view[5] = 1.0f;
        setup.view.view[10] = 1.0f;
        setup.view.view[12] = -eyeX;
        setup.view.view[13] = -eyeY;
        setup.view.view[14] = -eyeZ;
        setup.view.view[15] = 1.0f;

        // Exact inverse of row-major LH D3D projection:
        //   P = [ xScale, 0, 0, 0 ; 0, yScale, 0, 0 ; 0, 0, b, 1 ; 0, 0, a, 0 ]
        //   P^-1 = [ 1/xScale, 0, 0, 0 ; 0, 1/yScale, 0, 0 ; 0, 0, 0, 1/a ; 0, 0, 1, -b/a ]
        std::memset(setup.view.invProjection, 0, sizeof(setup.view.invProjection));
        setup.view.invProjection[0] = 1.0f / xScale;
        setup.view.invProjection[5] = 1.0f / yScale;
        setup.view.invProjection[11] = 1.0f / a;
        setup.view.invProjection[14] = 1.0f;
        setup.view.invProjection[15] = -b / a;

        setup.view.nearZ = nearZ;
        setup.view.farZ = farZ;
        setup.view.screenWidth = width;
        setup.view.screenHeight = height;
        setup.xScale = xScale;
        setup.yScale = yScale;
        return setup;
    }

    /// Computes the exact view-space center of froxel (tileX, tileY, sliceZ).
    std::array<float, 3> FroxelCenterView(const PerspectiveSetup& setup, const LightGridConfig& cfg,
                                          uint32_t tileX, uint32_t tileY, uint32_t sliceZ) {
        const float u = (static_cast<float>(tileX) + 0.5f) / static_cast<float>(cfg.tilesX);
        const float v = (static_cast<float>(tileY) + 0.5f) / static_cast<float>(cfg.tilesY);
        const float xNdc = u * 2.0f - 1.0f;
        const float yNdc = 1.0f - v * 2.0f;
        const float z0 = SliceDepth(sliceZ, setup.view.nearZ, setup.view.farZ, cfg.slicesZ);
        const float z1 = SliceDepth(sliceZ + 1u, setup.view.nearZ, setup.view.farZ, cfg.slicesZ);
        const float depth = std::sqrt(z0 * z1);
        return {
            (xNdc / setup.xScale) * depth,
            (yNdc / setup.yScale) * depth,
            depth,
        };
    }

    GpuPointLight MakeLight(float x, float y, float z, float radius, float r = 1.0f, float g = 1.0f, float b = 1.0f) {
        GpuPointLight l;
        l.position[0] = x;
        l.position[1] = y;
        l.position[2] = z;
        l.radius = radius;
        l.color[0] = r;
        l.color[1] = g;
        l.color[2] = b;
        l.intensity = 1.0f;
        return l;
    }

} // namespace

TEST_CASE("LightGrid POD structs and logarithmic depth slice math") {
    static_assert(sizeof(GpuPointLight) == 48);
    static_assert(alignof(GpuPointLight) == 16);
    static_assert(sizeof(LightClusterHeader) == 8);
    static_assert(sizeof(LightClusterAabb) == 32);

    const LightGridConfig defaults;
    CHECK(defaults.tilesX == 16u);
    CHECK(defaults.tilesY == 9u);
    CHECK(defaults.slicesZ == 24u);
    CHECK(defaults.maxLightsPerCluster == 64u);
    CHECK(defaults.maxLights == 2048u);
    CHECK(defaults.ClusterCount() == 3456u);
    CHECK(defaults.IndexCapacity() == 221184u);
    CHECK(ClusterIndex(3u, 2u, 5u, defaults) == (3u + 2u * 16u + 5u * 16u * 9u));

    constexpr float kNear = 0.2f;
    constexpr float kFar = 1000.0f;
    constexpr uint32_t kSlices = 24u;
    const SliceParams sp = ComputeSliceParams(kNear, kFar, kSlices);
    CHECK(sp.scale > 0.0f);

    // Boundary clamping.
    CHECK(DepthToSlice(-10.0f, sp, kSlices) == 0u);
    CHECK(DepthToSlice(0.0f, sp, kSlices) == 0u);
    CHECK(DepthToSlice(kNear * 0.5f, sp, kSlices) == 0u);
    CHECK(DepthToSlice(kNear, sp, kSlices) == 0u);
    CHECK(DepthToSlice(kFar, sp, kSlices) == kSlices - 1u);
    CHECK(DepthToSlice(kFar * 10.0f, sp, kSlices) == kSlices - 1u);
    CHECK(DepthToSlice(std::numeric_limits<float>::infinity(), sp, kSlices) == kSlices - 1u);
    CHECK(DepthToSlice(std::numeric_limits<float>::quiet_NaN(), sp, kSlices) == 0u);

    // SliceDepth endpoints and exact geometric midpoint round-trip for every slice.
    CHECK(SliceDepth(0u, kNear, kFar, kSlices) == doctest::Approx(kNear));
    CHECK(SliceDepth(kSlices, kNear, kFar, kSlices) == doctest::Approx(kFar));
    for (uint32_t z = 0u; z < kSlices; ++z) {
        const float z0 = SliceDepth(z, kNear, kFar, kSlices);
        const float z1 = SliceDepth(z + 1u, kNear, kFar, kSlices);
        CHECK(z1 > z0);
        const float mid = std::sqrt(z0 * z1);
        CHECK(DepthToSlice(mid, sp, kSlices) == z);
    }

    // Monotonicity across 512 sampled depths from nearZ to farZ.
    uint32_t prevSlice = 0u;
    for (uint32_t i = 0u; i <= 512u; ++i) {
        const float t = static_cast<float>(i) / 512.0f;
        const float d = kNear * std::pow(kFar / kNear, t);
        const uint32_t s = DepthToSlice(d, sp, kSlices);
        CHECK(s >= prevSlice);
        CHECK(s < kSlices);
        prevSlice = s;
    }
    CHECK(prevSlice == kSlices - 1u);

    // Degenerate slice counts.
    CHECK(DepthToSlice(5.0f, ComputeSliceParams(kNear, kFar, 1u), 1u) == 0u);
    CHECK(DepthToSlice(5.0f, ComputeSliceParams(kNear, kFar, 0u), 0u) == 0u);
    CHECK(ComputeSliceParams(10.0f, 5.0f, 24u).scale == 0.0f);
}

TEST_CASE("LightGrid GPU culling places known lights in exact clusters and rejects out-of-frustum lights") {
    LogCounters counters;
    const Logger log(LogPrint, &counters);
    ProbeOptions options;
    options.validation = true;

    auto ctxRes = Context::Create(options, log);
    if (!ctxRes) {
        MESSAGE("no Vulkan GPU meeting floor: " << ctxRes.Failure().what);
        return;
    }

    Context& context = *ctxRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device& device = context.Device();
    rhi::Allocator& allocator = context.Allocator();

    auto framesRes = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(framesRes));
    core::Frames& frames = *framesRes.Value();

    const LightGridConfig cfg;
    auto gridRes = LightGrid::Create(device, allocator, cfg);
    REQUIRE_MESSAGE(static_cast<bool>(gridRes), (gridRes ? std::string() : gridRes.Failure().what));
    LightGrid& grid = *gridRes.Value();

    CHECK(grid.ClusterCount() == cfg.ClusterCount());
    CHECK(grid.IndexCapacity() == cfg.IndexCapacity());
    CHECK(grid.LightsAddress() != 0u);
    CHECK(grid.HeadersAddress() != 0u);
    CHECK(grid.IndicesAddress() != 0u);
    CHECK(grid.AabbsAddress() != 0u);

    // Allocate GpuToCpu readback buffers for headers, indices, AABBs, and atomic counter.
    auto makeReadback = [&](uint64_t size, const char* name) -> rhi::Buffer {
        rhi::BufferDesc d;
        d.size = size;
        d.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        d.use = rhi::MemoryUse::GpuToCpu;
        d.name = name;
        auto r = allocator.CreateBuffer(d);
        REQUIRE(static_cast<bool>(r));
        REQUIRE(r.Value().mapped != nullptr);
        return r.Value();
    };

    rhi::Buffer rbHeaders = makeReadback(static_cast<uint64_t>(cfg.ClusterCount()) * sizeof(LightClusterHeader), "rb-headers");
    rhi::Buffer rbIndices = makeReadback(static_cast<uint64_t>(cfg.IndexCapacity()) * sizeof(uint32_t), "rb-indices");
    rhi::Buffer rbAabbs = makeReadback(static_cast<uint64_t>(cfg.ClusterCount()) * sizeof(LightClusterAabb), "rb-aabbs");
    rhi::Buffer rbCounter = makeReadback(16u, "rb-counter");

    auto runAndReadback = [&](const LightGridView& view, uint64_t frameIndex) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        FrameGraph fg;
        auto addedRes = grid.AddPasses(fg, view);
        REQUIRE_MESSAGE(static_cast<bool>(addedRes), (addedRes ? std::string() : addedRes.Failure().what));
        CHECK(addedRes.Value() == 2u);

        fg.AddPass({
            "light-grid-readback",
            {},
            [&](const FrameContext& fc) {
                const VolkDeviceTable& vk = device.Vk();
                const VkBufferCopy copyHeaders = { 0, 0, rbHeaders.size };
                const VkBufferCopy copyIndices = { 0, 0, rbIndices.size };
                const VkBufferCopy copyAabbs = { 0, 0, rbAabbs.size };
                const VkBufferCopy copyCounter = { 0, 0, sizeof(uint32_t) };
                vk.vkCmdCopyBuffer(fc.commands, grid.HeadersBuffer().handle, rbHeaders.handle, 1, &copyHeaders);
                vk.vkCmdCopyBuffer(fc.commands, grid.IndicesBuffer().handle, rbIndices.handle, 1, &copyIndices);
                vk.vkCmdCopyBuffer(fc.commands, grid.AabbsBuffer().handle, rbAabbs.handle, 1, &copyAabbs);
                vk.vkCmdCopyBuffer(fc.commands, grid.AtomicCounterBuffer().handle, rbCounter.handle, 1, &copyCounter);
            },
        });

        const FrameStats stats = fg.Execute({ slot->commands, nullptr, view.screenWidth, view.screenHeight, frameIndex });
        CHECK(stats.passesExecuted == 3u);

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());

        allocator.Invalidate(rbHeaders);
        allocator.Invalidate(rbIndices);
        allocator.Invalidate(rbAabbs);
        allocator.Invalidate(rbCounter);
    };

    const auto* headers = static_cast<const LightClusterHeader*>(rbHeaders.mapped);
    const auto* indices = static_cast<const uint32_t*>(rbIndices.mapped);
    const auto* aabbs = static_cast<const LightClusterAabb*>(rbAabbs.mapped);
    const auto* counter = static_cast<const uint32_t*>(rbCounter.mapped);

    auto clusterHasLight = [&](uint32_t tx, uint32_t ty, uint32_t tz, uint32_t lightId) -> bool {
        const LightClusterHeader& h = headers[ClusterIndex(tx, ty, tz, cfg)];
        for (uint32_t i = 0u; i < h.count; ++i) {
            if (indices[h.offset + i] == lightId) {
                return true;
            }
        }
        return false;
    };

    auto countClustersWithLight = [&](uint32_t lightId) -> uint32_t {
        uint32_t total = 0u;
        for (uint32_t c = 0u; c < cfg.ClusterCount(); ++c) {
            const LightClusterHeader& h = headers[c];
            for (uint32_t i = 0u; i < h.count; ++i) {
                if (indices[h.offset + i] == lightId) {
                    ++total;
                    break;
                }
            }
        }
        return total;
    };

    // Frame 1: Known point lights in identity camera space (60 deg vertical FOV, 1920x1080, near=0.5, far=500).
    constexpr float kFovY = 60.0f * 3.1415926535f / 180.0f;
    const PerspectiveSetup persp = MakePerspectiveView(kFovY, 0.5f, 500.0f, 1920u, 1080u);

    const auto pCenterNear = FroxelCenterView(persp, cfg, 8u, 4u, 2u);
    const auto pTopLeftMid = FroxelCenterView(persp, cfg, 0u, 0u, 12u);
    const auto pBotRightFar = FroxelCenterView(persp, cfg, 15u, 8u, 22u);
    const float zMid8 = std::sqrt(SliceDepth(8u, 0.5f, 500.0f, cfg.slicesZ) *
                                  SliceDepth(9u, 0.5f, 500.0f, cfg.slicesZ));

    const std::vector<GpuPointLight> lights = {
        // 0: center-near, tiny radius strictly inside cluster (8, 4, 2)
        MakeLight(pCenterNear[0], pCenterNear[1], pCenterNear[2], 0.02f, 1.0f, 0.2f, 0.2f),
        // 1: top-left-mid, small radius inside cluster (0, 0, 12)
        MakeLight(pTopLeftMid[0], pTopLeftMid[1], pTopLeftMid[2], 0.20f, 0.2f, 1.0f, 0.2f),
        // 2: bottom-right-far, inside cluster (15, 8, 22)
        MakeLight(pBotRightFar[0], pBotRightFar[1], pBotRightFar[2], 1.0f, 0.2f, 0.2f, 1.0f),
        // 3: behind camera (-Z) -> must appear in 0 clusters
        MakeLight(0.0f, 0.0f, -20.0f, 5.0f, 1.0f, 1.0f, 0.0f),
        // 4: far outside right frustum plane -> must appear in 0 clusters
        MakeLight(500.0f, 0.0f, 10.0f, 2.0f, 1.0f, 0.0f, 1.0f),
        // 5: zero radius (disabled) right in front of camera -> must appear in 0 clusters
        MakeLight(0.0f, 0.0f, 5.0f, 0.0f, 0.5f, 0.5f, 0.5f),
        // 6: large central sphere spanning neighboring clusters around (7..8, 4, 8)
        MakeLight(0.0f, 0.0f, zMid8, 8.0f, 1.0f, 0.8f, 0.4f),
    };

    CHECK(grid.UploadLights(lights) == static_cast<uint32_t>(lights.size()));
    CHECK(grid.ActiveLightCount() == static_cast<uint32_t>(lights.size()));
    runAndReadback(persp.view, 1u);

    // Verify cluster AABB Z planes match SliceDepth.
    for (uint32_t z = 0u; z < cfg.slicesZ; ++z) {
        const LightClusterAabb& box = aabbs[ClusterIndex(8u, 4u, z, cfg)];
        CHECK(box.minView[2] == doctest::Approx(SliceDepth(z, 0.5f, 500.0f, cfg.slicesZ)).epsilon(1e-3));
        CHECK(box.maxView[2] == doctest::Approx(SliceDepth(z + 1u, 0.5f, 500.0f, cfg.slicesZ)).epsilon(1e-3));
        CHECK(box.minView[0] < box.maxView[0]);
        CHECK(box.minView[1] < box.maxView[1]);
    }

    // Verify exact placement for each visible light and 0 clusters for out-of-frustum / disabled lights.
    CHECK(clusterHasLight(8u, 4u, 2u, 0u));
    CHECK(countClustersWithLight(0u) == 1u);

    CHECK(clusterHasLight(0u, 0u, 12u, 1u));
    CHECK(countClustersWithLight(1u) >= 1u);

    CHECK(clusterHasLight(15u, 8u, 22u, 2u));
    CHECK(countClustersWithLight(2u) >= 1u);

    CHECK(countClustersWithLight(3u) == 0u); // behind camera
    CHECK(countClustersWithLight(4u) == 0u); // outside right frustum
    CHECK(countClustersWithLight(5u) == 0u); // disabled (radius <= 0)

    CHECK(clusterHasLight(7u, 4u, 8u, 6u));
    CHECK(clusterHasLight(8u, 4u, 8u, 6u));
    CHECK(countClustersWithLight(6u) > 2u);

    // Global invariants on clusterHeaders & lightIndices.
    uint32_t sumCounts = 0u;
    for (uint32_t c = 0u; c < cfg.ClusterCount(); ++c) {
        const LightClusterHeader& h = headers[c];
        CHECK(h.count <= cfg.maxLightsPerCluster);
        CHECK(h.offset + h.count <= cfg.IndexCapacity());
        sumCounts += h.count;

        std::unordered_set<uint32_t> seen;
        for (uint32_t i = 0u; i < h.count; ++i) {
            const uint32_t id = indices[h.offset + i];
            CHECK(id < lights.size());
            CHECK(seen.insert(id).second); // no duplicates within a cluster
        }
    }
    CHECK(sumCounts == *counter);
    CHECK(*counter > 0u);

    // Frame 2: Non-identity camera view matrix (camera translated to world position (100, -50, 25)).
    const PerspectiveSetup translated = MakePerspectiveView(kFovY, 0.5f, 500.0f, 1920u, 1080u, 100.0f, -50.0f, 25.0f);
    const auto pTargetView = FroxelCenterView(translated, cfg, 3u, 2u, 10u);
    const std::vector<GpuPointLight> worldLights = {
        MakeLight(100.0f + pTargetView[0], -50.0f + pTargetView[1], 25.0f + pTargetView[2], 0.1f),
    };
    CHECK(grid.UploadLights(worldLights) == 1u);
    runAndReadback(translated.view, 2u);

    CHECK(clusterHasLight(3u, 2u, 10u, 0u));
    // Verify exact agreement between GPU culling and CPU sphere-vs-AABB across all 3,456 clusters
    // (off-center froxel AABBs conservatively overlap immediate neighbor tiles in the same slice).
    uint32_t expectedFrame2Hits = 0u;
    for (uint32_t tz = 0u; tz < cfg.slicesZ; ++tz) {
        for (uint32_t ty = 0u; ty < cfg.tilesY; ++ty) {
            for (uint32_t tx = 0u; tx < cfg.tilesX; ++tx) {
                const uint32_t c = ClusterIndex(tx, ty, tz, cfg);
                const LightClusterAabb& box = aabbs[c];
                float dist2 = 0.0f;
                for (int axis = 0; axis < 3; ++axis) {
                    const float clamped = std::clamp(pTargetView[axis], box.minView[axis], box.maxView[axis]);
                    const float d = pTargetView[axis] - clamped;
                    dist2 += d * d;
                }
                const bool cpuHit = (dist2 <= 0.1f * 0.1f);
                const bool gpuHit = (headers[c].count > 0u);
                CHECK(gpuHit == cpuHit);
                if (gpuHit) {
                    CHECK(tz == 10u);
                    CHECK(tx >= 2u);
                    CHECK(tx <= 4u);
                    CHECK(ty >= 1u);
                    CHECK(ty <= 3u);
                    ++expectedFrame2Hits;
                }
            }
        }
    }
    CHECK(expectedFrame2Hits == *counter);
    CHECK(expectedFrame2Hits >= 1u);

    // Frame 3: Zero active lights clears headers and leaves atomicCounter at 0.
    CHECK(grid.UploadLights({}) == 0u);
    runAndReadback(persp.view, 3u);
    CHECK(*counter == 0u);
    for (uint32_t c = 0u; c < cfg.ClusterCount(); ++c) {
        CHECK(headers[c].count == 0u);
    }

    // Frame 4: Stress test with 1,024 point lights distributed across the frustum + outside.
    std::vector<GpuPointLight> stressLights;
    stressLights.reserve(1024u);
    uint32_t rng = 0xCAFEBABEu;
    auto nextFloat01 = [&rng]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
    };
    for (uint32_t i = 0u; i < 1024u; ++i) {
        const float u = nextFloat01();
        const float v = nextFloat01();
        const float zFrac = nextFloat01();
        const float radius = 1.0f + nextFloat01() * 14.0f;
        if ((i % 10u) == 0u) {
            // 10% placed behind the camera.
            stressLights.push_back(MakeLight((u - 0.5f) * 80.0f, (v - 0.5f) * 80.0f, -(20.0f + zFrac * 100.0f), radius));
        } else {
            const float depth = 0.5f * std::pow(500.0f / 0.5f, zFrac);
            const float xNdc = u * 2.0f - 1.0f;
            const float yNdc = 1.0f - v * 2.0f;
            const float vx = (xNdc / persp.xScale) * depth;
            const float vy = (yNdc / persp.yScale) * depth;
            stressLights.push_back(MakeLight(vx, vy, depth, radius));
        }
    }

    CHECK(grid.UploadLights(stressLights) == 1024u);
    runAndReadback(persp.view, 4u);

    uint32_t stressSum = 0u;
    uint32_t nonEmptyClusters = 0u;
    uint32_t behindHits = 0u;
    for (uint32_t c = 0u; c < cfg.ClusterCount(); ++c) {
        const LightClusterHeader& h = headers[c];
        CHECK(h.count <= cfg.maxLightsPerCluster);
        CHECK(h.offset + h.count <= cfg.IndexCapacity());
        stressSum += h.count;
        if (h.count > 0u) {
            ++nonEmptyClusters;
        }
        for (uint32_t i = 0u; i < h.count; ++i) {
            const uint32_t id = indices[h.offset + i];
            CHECK(id < 1024u);
            if ((id % 10u) == 0u) {
                ++behindHits;
            }
        }
    }
    CHECK(stressSum == *counter);
    CHECK(stressSum > 1000u);
    CHECK(nonEmptyClusters > 500u);
    CHECK(behindHits == 0u); // all 10% behind-camera lights rejected completely

    allocator.Destroy(rbCounter);
    allocator.Destroy(rbAabbs);
    allocator.Destroy(rbIndices);
    allocator.Destroy(rbHeaders);
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
