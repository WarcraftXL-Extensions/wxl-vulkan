// Vulkan 1.3 GPU validation test for wxl-vulkan-render-terrain:
//   1. Uploads a synthetic rolling-hills ADT tile (with a center-chunk hole and 4 distinct layers)
//      plus a GrassPool allocation.
//   2. Renders via FrameGraph -> TerrainRenderer::AddPass (MRT: hdrColor RGBA16F +
//      normalRoughness A2B10G10R10_UNORM + depthStencil with dynamic stencil = 1) ->
//      PostProcess::AddPasses (ACES tonemap -> BGRA8 SDR).
//   3. Verifies via CPU readback: lit & slope-varied terrain pixels in SDR; the center hole remains the background
//      sky color with stencil == 0 and an empty G-Buffer normal; terrain pixels have stencil == 1 (Terrain) and
//      valid unit normals in normalRoughness; SIMD frustum culling culls to 0 chunks / 0 indirect draws when the
//      camera looks away; 0 Vulkan validation errors and 0 warnings.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/LightGrid.hpp"
#include "wxl/vulkan/render/frame/PostProcess.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"
#include "wxl/vulkan/world/AdtTile.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::frame;
using namespace wxl::vulkan::render::terrain;
using namespace wxl::vulkan::world;

namespace {

    struct LogCounters {
        uint32_t errors = 0u;
        uint32_t warnings = 0u;
    };

    void LogPrint(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    void MakePerspectiveVulkanLH(float fovYRad, float aspect, float zn, float zf, float out[16]) noexcept {
        std::memset(out, 0, sizeof(float) * 16u);
        const float yScale = 1.0f / std::tan(0.5f * fovYRad);
        const float xScale = yScale / aspect;
        out[0]  = xScale;
        out[5]  = -yScale; // Vulkan clip-space Y-down
        out[10] = zf / (zf - zn);
        out[11] = 1.0f;
        out[14] = (-zn * zf) / (zf - zn);
    }

    void MakeLookAtLH(const float eye[3], const float at[3], const float up[3], float out[16]) noexcept {
        auto normalize = [](float v[3]) {
            const float inv = 1.0f / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            v[0] *= inv; v[1] *= inv; v[2] *= inv;
        };
        float zAxis[3] = { at[0] - eye[0], at[1] - eye[1], at[2] - eye[2] };
        normalize(zAxis);
        float xAxis[3] = {
            up[1] * zAxis[2] - up[2] * zAxis[1],
            up[2] * zAxis[0] - up[0] * zAxis[2],
            up[0] * zAxis[1] - up[1] * zAxis[0],
        };
        normalize(xAxis);
        float yAxis[3] = {
            zAxis[1] * xAxis[2] - zAxis[2] * xAxis[1],
            zAxis[2] * xAxis[0] - zAxis[0] * xAxis[2],
            zAxis[0] * xAxis[1] - zAxis[1] * xAxis[0],
        };
        out[0]  = xAxis[0]; out[1]  = yAxis[0]; out[2]  = zAxis[0]; out[3]  = 0.0f;
        out[4]  = xAxis[1]; out[5]  = yAxis[1]; out[6]  = zAxis[1]; out[7]  = 0.0f;
        out[8]  = xAxis[2]; out[9]  = yAxis[2]; out[10] = zAxis[2]; out[11] = 0.0f;
        out[12] = -(xAxis[0] * eye[0] + xAxis[1] * eye[1] + xAxis[2] * eye[2]);
        out[13] = -(yAxis[0] * eye[0] + yAxis[1] * eye[1] + yAxis[2] * eye[2]);
        out[14] = -(zAxis[0] * eye[0] + zAxis[1] * eye[1] + zAxis[2] * eye[2]);
        out[15] = 1.0f;
    }

    void Mul4x4(const float a[16], const float b[16], float out[16]) noexcept {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                out[r * 4 + c] = a[r * 4 + 0] * b[0 + c]
                               + a[r * 4 + 1] * b[4 + c]
                               + a[r * 4 + 2] * b[8 + c]
                               + a[r * 4 + 3] * b[12 + c];
            }
        }
    }

    struct PixelRgba {
        uint8_t r = 0u;
        uint8_t g = 0u;
        uint8_t b = 0u;
        uint8_t a = 0u;
    };

    struct DecodedNormalRoughness {
        float nx = 0.0f;
        float ny = 0.0f;
        float nz = 0.0f;
        float roughness = 0.0f;
        uint32_t raw = 0u;
    };

    DecodedNormalRoughness UnpackA2B10G10R10(uint32_t packed) noexcept {
        DecodedNormalRoughness d;
        d.raw = packed;
        const float r = static_cast<float>((packed >> 0u) & 0x3FFu) / 1023.0f;
        const float g = static_cast<float>((packed >> 10u) & 0x3FFu) / 1023.0f;
        const float b = static_cast<float>((packed >> 20u) & 0x3FFu) / 1023.0f;
        const float a = static_cast<float>((packed >> 30u) & 0x3u) / 3.0f;
        d.nx = r * 2.0f - 1.0f;
        d.ny = g * 2.0f - 1.0f;
        d.nz = b * 2.0f - 1.0f;
        d.roughness = a;
        return d;
    }

} // namespace

TEST_CASE("TerrainRenderer GPU structs match shader layout") {
    static_assert(sizeof(TerrainVertex) == 40);
    static_assert(sizeof(ChunkDrawMeta) == 112);
    static_assert(alignof(ChunkDrawMeta) == 16);
    static_assert(sizeof(GrassInstance) == 32);
    static_assert(alignof(GrassInstance) == 16);
    CHECK(kTerrainStencilCategory == 1u);
}

TEST_CASE("TerrainRenderer MRT pass + PostProcess ACES + stencil + hole + SIMD culling pass Vulkan 1.3 validation") {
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
    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    REQUIRE(static_cast<bool>(framesRes));
    REQUIRE(static_cast<bool>(bindlessRes));
    core::Frames& frames = *framesRes.Value();
    core::Bindless& bindless = *bindlessRes.Value();

    auto terrainRes = TerrainRenderer::Create(device, allocator, bindless, &frames);
    REQUIRE_MESSAGE(static_cast<bool>(terrainRes), (terrainRes ? std::string() : terrainRes.Failure().what));
    TerrainRenderer& terrain = *terrainRes.Value();

    auto postRes = PostProcess::Create(device, bindless);
    REQUIRE_MESSAGE(static_cast<bool>(postRes), (postRes ? std::string() : postRes.Failure().what));
    PostProcess& post = *postRes.Value();

    // Build synthetic rolling-hills ADT tile (32, 32) with a full hole in center chunk (8, 8).
    SyntheticAdtDesc synthDesc;
    synthDesc.baseHeight = 0.0f;
    synthDesc.hillAmplitude = 24.0f;
    synthDesc.hillFrequency = 0.035f;
    synthDesc.populateCenterHole = true;
    synthDesc.holeChunkX = 8u;
    synthDesc.holeChunkY = 8u;
    synthDesc.holeMask = 0xFFFFu;
    const auto adtTile = MakeSyntheticAdtTile(32, 32, synthDesc);

    TileLayerMaterial mats[4];
    mats[0] = { core::kNoSlot, { 0.16f, 0.52f, 0.12f }, 0.85f }; // Grass (green)
    mats[1] = { core::kNoSlot, { 0.56f, 0.34f, 0.14f }, 0.90f }; // Dirt (brown)
    mats[2] = { core::kNoSlot, { 0.45f, 0.44f, 0.46f }, 0.72f }; // Rock (gray)
    mats[3] = { core::kNoSlot, { 0.88f, 0.92f, 0.98f }, 0.55f }; // Snow (bright)

    TileUploadDesc uploadDesc;
    uploadDesc.materials = mats;
    uploadDesc.enableHeightBlend = true;
    uploadDesc.grassInstanceCapacity = 256u;

    auto tileRes = terrain.UploadTile(*adtTile, uploadDesc);
    REQUIRE_MESSAGE(static_cast<bool>(tileRes), (tileRes ? std::string() : tileRes.Failure().what));
    const TileHandle tileHandle = tileRes.Value();
    CHECK(terrain.LoadedTileCount() == 1u);

    const TerrainTileGpu* tileGpu = terrain.GetTile(tileHandle);
    REQUIRE(tileGpu != nullptr);
    CHECK(tileGpu->alphaBindlessSlot != core::kNoSlot);
    CHECK(tileGpu->grassHandle != kInvalidGrassTile);
    CHECK(tileGpu->bounds.Count() == kChunksPerTile);

    // Exercise GrassPool instance upload on the tile's grass allocation.
    std::array<GrassInstance, 4> grassBatch = {};
    for (uint32_t i = 0; i < 4u; ++i) {
        grassBatch[i].pos[0] = -250.0f + static_cast<float>(i) * 4.0f;
        grassBatch[i].pos[1] = -250.0f;
        grassBatch[i].pos[2] = 2.0f;
        grassBatch[i].scale = 1.0f;
        grassBatch[i].normal[2] = 1.0f;
        grassBatch[i].variantAndTint = 0xFFFFFFFFu;
    }
    auto grassUpload = terrain.Grass().UploadInstances(tileGpu->grassHandle, grassBatch);
    REQUIRE(static_cast<bool>(grassUpload));
    CHECK(grassUpload.Value() == 4u);

    constexpr uint32_t kWidth = 256u;
    constexpr uint32_t kHeight = 144u;

    TargetPool pool(device, allocator, bindless, &frames);
    auto hdrRes = pool.Ensure("scene-hdr", TargetDesc::HdrColor(kWidth, kHeight));
    TargetDesc nrmDesc = TargetDesc::NormalRoughness(kWidth, kHeight);
    nrmDesc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    auto nrmRes = pool.Ensure("gbuf-normal", nrmDesc);
    auto dsRes  = pool.Ensure("scene-depth-stencil", TargetDesc::DepthStencil(kWidth, kHeight));
    auto sdrRes = pool.Ensure("scene-sdr", TargetDesc::SdrColor(kWidth, kHeight));

    REQUIRE(static_cast<bool>(hdrRes));
    REQUIRE(static_cast<bool>(nrmRes));
    REQUIRE(static_cast<bool>(dsRes));
    REQUIRE(static_cast<bool>(sdrRes));

    const TargetHandle hHdr = hdrRes.Value();
    const TargetHandle hNrm = nrmRes.Value();
    const TargetHandle hDs  = dsRes.Value();
    const TargetHandle hSdr = sdrRes.Value();

    REQUIRE(FormatHasStencil(pool.Get(hDs)->desc.format));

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

    rhi::Buffer rbSdr     = makeReadback(static_cast<uint64_t>(kWidth) * kHeight * 4u, "terrain-rb-sdr");
    rhi::Buffer rbNormals = makeReadback(static_cast<uint64_t>(kWidth) * kHeight * 4u, "terrain-rb-nrm");
    rhi::Buffer rbStencil = makeReadback(static_cast<uint64_t>(kWidth) * kHeight,      "terrain-rb-stencil");

    auto sampleSdr = [&](uint32_t x, uint32_t y) -> PixelRgba {
        const auto* b = static_cast<const uint8_t*>(rbSdr.mapped);
        const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 4u;
        return { b[idx + 2u], b[idx + 1u], b[idx + 0u], b[idx + 3u] };
    };
    auto sampleNormal = [&](uint32_t x, uint32_t y) -> DecodedNormalRoughness {
        const auto* u = static_cast<const uint32_t*>(rbNormals.mapped);
        return UnpackA2B10G10R10(u[static_cast<size_t>(y) * kWidth + x]);
    };
    auto sampleStencil = [&](uint32_t x, uint32_t y) -> uint8_t {
        const auto* s = static_cast<const uint8_t*>(rbStencil.mapped);
        return s[static_cast<size_t>(y) * kWidth + x];
    };

    float proj[16] = {};
    MakePerspectiveVulkanLH(60.0f * 3.1415926535f / 180.0f,
                            static_cast<float>(kWidth) / static_cast<float>(kHeight),
                            1.0f, 2000.0f, proj);

    // Center of chunk (8, 8) in tile (32, 32):
    const float holeCenterX = -8.5f * kChunkSize;
    const float holeCenterY = -8.5f * kChunkSize;

    auto runFrame = [&](const float eye[3], const float at[3], const float up[3],
                        uint64_t frameIdx, uint32_t debugView = 0u) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        TerrainPassDesc tp;
        tp.hdrColor = hHdr;
        tp.normalRoughness = hNrm;
        tp.depthStencil = hDs;
        MakeLookAtLH(eye, at, up, tp.view);
        Mul4x4(tp.view, proj, tp.viewProj);
        tp.cameraPos[0] = eye[0];
        tp.cameraPos[1] = eye[1];
        tp.cameraPos[2] = eye[2];
        tp.nearZ = 1.0f;
        tp.farZ = 2000.0f;
        tp.sunDir[0] = 0.55f;
        tp.sunDir[1] = 0.35f;
        tp.sunDir[2] = 0.75f;
        tp.sunIntensity = 2.6f;
        tp.ambientIntensity = 0.35f;
        tp.clearColor = true;
        tp.clearHdrColor[0] = 0.04f;
        tp.clearHdrColor[1] = 0.10f;
        tp.clearHdrColor[2] = 0.32f;
        tp.clearHdrColor[3] = 1.0f;
        tp.clearDepthStencil = true;
        tp.clearDepth = 1.0f;
        tp.clearStencil = 0u;
        tp.stencilCategory = kTerrainStencilCategory;
        tp.fogStart = 800.0f;
        tp.fogEnd = 1800.0f;

        FrameGraph fg;
        auto tAdd = terrain.AddPass(fg, tp);
        REQUIRE_MESSAGE(static_cast<bool>(tAdd), (tAdd ? std::string() : tAdd.Failure().what));

        PostProcessParams pp;
        pp.exposure = 1.0f;
        pp.bloomStrength = 0.0f;
        pp.bloomMipCount = 0u;
        pp.tonemapOperator = TonemapOperator::Aces;
        pp.ditherStrength = 0.0f;
        pp.debugView = debugView;
        auto pAdd = post.AddPasses(fg, pool, hHdr, hSdr, pp, hNrm, kInvalidTarget, kInvalidTarget, hDs);
        REQUIRE_MESSAGE(static_cast<bool>(pAdd), (pAdd ? std::string() : pAdd.Failure().what));

        fg.AddPass({
            "terrain-readback",
            {
                { hSdr, ResourceUse::TransferSrc },
                { hNrm, ResourceUse::TransferSrc },
                { hDs,  ResourceUse::TransferSrc },
            },
            [&](const FrameContext& fc) {
                const VolkDeviceTable& vk = device.Vk();
                const Target* sdr = fc.targets->Get(hSdr);
                const Target* nrm = fc.targets->Get(hNrm);
                const Target* ds  = fc.targets->Get(hDs);

                VkBufferImageCopy colorCopy = {};
                colorCopy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
                colorCopy.imageExtent = { kWidth, kHeight, 1u };
                vk.vkCmdCopyImageToBuffer(fc.commands, sdr->image.handle,
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbSdr.handle, 1u, &colorCopy);
                vk.vkCmdCopyImageToBuffer(fc.commands, nrm->image.handle,
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbNormals.handle, 1u, &colorCopy);

                VkBufferImageCopy stencilCopy = {};
                stencilCopy.imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 0u, 1u };
                stencilCopy.imageExtent = { kWidth, kHeight, 1u };
                vk.vkCmdCopyImageToBuffer(fc.commands, ds->image.handle,
                                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbStencil.handle, 1u, &stencilCopy);
            },
        });

        const FrameStats fgStats = fg.Execute({ slot->commands, &pool, kWidth, kHeight, frameIdx });
        CHECK(fgStats.passesExecuted == 3u);
        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());

        allocator.Invalidate(rbSdr);
        allocator.Invalidate(rbNormals);
        allocator.Invalidate(rbStencil);
    };

    // Frame 1: Look straight down at the center hole surrounded by rolling hills.
    {
        const float eye[3] = { holeCenterX, holeCenterY, 220.0f };
        const float at[3]  = { holeCenterX, holeCenterY, 0.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };
        runFrame(eye, at, up, 1u);

        const TerrainFrameStats st = terrain.LastStats();
        CHECK(st.loadedTiles == 1u);
        CHECK(st.testedChunks == kChunksPerTile);
        CHECK(st.visibleChunks > 16u);
        CHECK(st.visibleChunks <= kChunksPerTile - 1u);
        if (device.Enabled().multiDrawIndirect) {
            CHECK(st.indirectDrawCalls == 1u);
        } else {
            CHECK(st.indirectDrawCalls == st.visibleChunks);
        }
        CHECK(st.drawnTriangles > 4000u);

        // Center pixel lies inside the holed chunk (8, 8): must be untouched background + stencil == 0.
        const uint32_t cx = kWidth / 2u;
        const uint32_t cy = kHeight / 2u;
        const PixelRgba holeSdr = sampleSdr(cx, cy);
        const DecodedNormalRoughness holeNrm = sampleNormal(cx, cy);
        const uint8_t holeStencil = sampleStencil(cx, cy);

        CHECK(holeStencil == 0u);
        CHECK(holeNrm.raw == 0u);
        CHECK(holeSdr.b > holeSdr.r); // blue sky clear color

        // Scan entire frame: count terrain pixels vs hole/sky pixels, verify unit normals and slope shading variation.
        uint32_t terrainPixels = 0u;
        uint32_t holePixels = 0u;
        uint32_t validUnitNormals = 0u;
        uint8_t minLum = 255u;
        uint8_t maxLum = 0u;

        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                const uint8_t s = sampleStencil(x, y);
                if (s == kTerrainStencilCategory) {
                    ++terrainPixels;
                    const DecodedNormalRoughness nr = sampleNormal(x, y);
                    const float len = std::sqrt(nr.nx * nr.nx + nr.ny * nr.ny + nr.nz * nr.nz);
                    if (std::abs(len - 1.0f) < 0.03f && nr.nz > 0.2f && nr.roughness >= 0.3f) {
                        ++validUnitNormals;
                    }
                    const PixelRgba p = sampleSdr(x, y);
                    const uint8_t lum = static_cast<uint8_t>((static_cast<uint32_t>(p.r) * 77u +
                                                              static_cast<uint32_t>(p.g) * 150u +
                                                              static_cast<uint32_t>(p.b) * 29u) >> 8u);
                    minLum = (std::min)(minLum, lum);
                    maxLum = (std::max)(maxLum, lum);
                } else {
                    CHECK(s == 0u);
                    ++holePixels;
                }
            }
        }

        CHECK(terrainPixels > (kWidth * kHeight) / 2u);
        CHECK(holePixels >= 100u); // center chunk hole clearly visible
        CHECK(validUnitNormals == terrainPixels);
        CHECK(maxLum > minLum + 20u); // rolling hills produce distinct sunlit vs shaded slopes
    }

    // Frame 2: Camera looking straight UP away from terrain -> SIMD culling drops all chunks to 0!
    {
        const float eye[3] = { holeCenterX, holeCenterY, 220.0f };
        const float at[3]  = { holeCenterX, holeCenterY, 600.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };
        runFrame(eye, at, up, 2u);

        const TerrainFrameStats st = terrain.LastStats();
        CHECK(st.loadedTiles == 1u);
        CHECK(st.testedChunks == kChunksPerTile);
        CHECK(st.visibleChunks == 0u);
        CHECK(st.indirectDrawCalls == 0u);
        CHECK(st.drawnTriangles == 0u);
        CHECK(sampleStencil(kWidth / 2u, kHeight / 2u) == 0u);
    }

    // Frame 3: PostProcess StencilCategory debug view visualizes Terrain (green) vs Sky/Hole (blue).
    {
        const float eye[3] = { holeCenterX, holeCenterY, 220.0f };
        const float at[3]  = { holeCenterX, holeCenterY, 0.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };
        runFrame(eye, at, up, 3u, static_cast<uint32_t>(PostDebugView::StencilCategory));

        const PixelRgba holeVis = sampleSdr(kWidth / 2u, kHeight / 2u);
        const PixelRgba terrainVis = sampleSdr(kWidth / 2u + 50u, kHeight / 2u);
        CHECK(holeVis.b > holeVis.g);       // Sky/Hole category 0 = blue
        CHECK(terrainVis.g > terrainVis.b); // Terrain category 1 = green
    }

    // Frame 4: Clustered Forward+ LightGrid point-light evaluation on terrain.
    {
        auto lgRes = LightGrid::Create(device, allocator, LightGridConfig{});
        REQUIRE_MESSAGE(static_cast<bool>(lgRes), (lgRes ? std::string() : lgRes.Failure().what));
        LightGrid& lightGrid = *lgRes.Value();

        const float eye[3] = { holeCenterX, holeCenterY, 220.0f };
        const float at[3]  = { holeCenterX, holeCenterY, 0.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };

        // Place a bright warm point light hovering right above the terrain just right of the center hole.
        GpuPointLight lamp;
        lamp.position[0] = holeCenterX;
        lamp.position[1] = holeCenterY - 45.0f;
        lamp.position[2] = 28.0f;
        lamp.radius = 65.0f;
        lamp.color[0] = 1.0f;
        lamp.color[1] = 0.25f;
        lamp.color[2] = 0.05f;
        lamp.intensity = 600.0f;
        CHECK(lightGrid.UploadLights(std::span<const GpuPointLight>(&lamp, 1u)) == 1u);

        auto renderWithLight = [&](const LightGrid* grid, uint64_t fIdx) {
            core::FrameSlot* slot = frames.Begin();
            REQUIRE(slot != nullptr);

            TerrainPassDesc tp;
            tp.hdrColor = hHdr;
            tp.normalRoughness = hNrm;
            tp.depthStencil = hDs;
            MakeLookAtLH(eye, at, up, tp.view);
            Mul4x4(tp.view, proj, tp.viewProj);
            tp.cameraPos[0] = eye[0];
            tp.cameraPos[1] = eye[1];
            tp.cameraPos[2] = eye[2];
            tp.nearZ = 1.0f;
            tp.farZ = 2000.0f;
            tp.sunIntensity = 0.05f; // dim night scene so point light dominates
            tp.ambientIntensity = 0.05f;
            tp.lightGrid = grid;

            FrameGraph fg;
            if (grid) {
                LightGridView lgv;
                std::memcpy(lgv.view, tp.view, sizeof(lgv.view));
                const float yScale = 1.0f / std::tan(0.5f * (60.0f * 3.1415926535f / 180.0f));
                const float xScale = yScale / (static_cast<float>(kWidth) / static_cast<float>(kHeight));
                const float b = 2000.0f / (2000.0f - 1.0f);
                const float a = -2000.0f / (2000.0f - 1.0f);
                std::memset(lgv.invProjection, 0, sizeof(lgv.invProjection));
                lgv.invProjection[0] = 1.0f / xScale;
                lgv.invProjection[5] = 1.0f / yScale;
                lgv.invProjection[11] = 1.0f / a;
                lgv.invProjection[14] = 1.0f;
                lgv.invProjection[15] = -b / a;
                lgv.nearZ = 1.0f;
                lgv.farZ = 2000.0f;
                lgv.screenWidth = kWidth;
                lgv.screenHeight = kHeight;
                REQUIRE(static_cast<bool>(lightGrid.AddPasses(fg, lgv)));
            }
            REQUIRE(static_cast<bool>(terrain.AddPass(fg, tp)));

            PostProcessParams pp;
            pp.bloomStrength = 0.0f;
            pp.bloomMipCount = 0u;
            pp.tonemapOperator = TonemapOperator::Aces;
            pp.ditherStrength = 0.0f;
            REQUIRE(static_cast<bool>(post.AddPasses(fg, pool, hHdr, hSdr, pp)));

            fg.AddPass({
                "readback-light-sdr",
                { { hSdr, ResourceUse::TransferSrc } },
                [&](const FrameContext& fc) {
                    const Target* sdr = fc.targets->Get(hSdr);
                    VkBufferImageCopy c = {};
                    c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
                    c.imageExtent = { kWidth, kHeight, 1u };
                    device.Vk().vkCmdCopyImageToBuffer(fc.commands, sdr->image.handle,
                                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbSdr.handle, 1u, &c);
                },
            });

            (void)fg.Execute({ slot->commands, &pool, kWidth, kHeight, fIdx });
            CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
            CHECK(frames.WaitIdle());
            allocator.Invalidate(rbSdr);
        };

        renderWithLight(nullptr, 4u);
        uint64_t darkRedSum = 0u;
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                darkRedSum += sampleSdr(x, y).r;
            }
        }

        renderWithLight(&lightGrid, 5u);
        uint64_t litRedSum = 0u;
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                litRedSum += sampleSdr(x, y).r;
            }
        }

        CHECK(litRedSum > darkRedSum + 50000u);
    }

    // Deferred tile removal & clean shutdown.
    terrain.RemoveTile(tileHandle);
    CHECK(terrain.LoadedTileCount() == 0u);
    CHECK(terrain.GetTile(tileHandle) == nullptr);

    CHECK(frames.WaitIdle());
    allocator.Destroy(rbStencil);
    allocator.Destroy(rbNormals);
    allocator.Destroy(rbSdr);
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
