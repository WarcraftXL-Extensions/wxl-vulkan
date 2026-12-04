// Pure CPU unit tests for universal M2LodSelector & debug tint protocol flags.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "m2/M2Combiner.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/m2/M2LodSelector.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace wxl::host::capture;
using namespace wxl::vulkan::render::m2;

TEST_CASE("M2LodSelector single-LOD and degenerate inputs always select solid LOD 0") {
    const M2LodConfig cfg{};

    for (float d : { -10.0f, 0.0f, 35.0f, 80.0f, 500.0f, std::numeric_limits<float>::quiet_NaN() }) {
        const M2LodSelection s0 = SelectM2Lod(d, 3.0f, 0u, cfg);
        CHECK(s0.primaryLod == 0u);
        CHECK(s0.secondaryLod == 0u);
        CHECK(s0.fadeFactor == 0u);
        CHECK(!s0.IsCrossFading());

        const M2LodSelection s1 = SelectM2Lod(d, 3.0f, 1u, cfg);
        CHECK(s1.primaryLod == 0u);
        CHECK(s1.secondaryLod == 0u);
        CHECK(s1.fadeFactor == 0u);
        CHECK(!s1.IsCrossFading());
    }
}

TEST_CASE("M2LodSelector size scaling clamps small clutter and boosts large structures") {
    const M2LodConfig cfg{};

    CHECK(ComputeLodSizeFactor(3.0f, cfg) == doctest::Approx(1.0f));
    CHECK(ComputeLodSizeFactor(0.1f, cfg) == doctest::Approx(cfg.minSizeFactor));
    CHECK(ComputeLodSizeFactor(0.0f, cfg) == doctest::Approx(cfg.minSizeFactor));
    CHECK(ComputeLodSizeFactor(100.0f, cfg) == doctest::Approx(cfg.maxSizeFactor));
    CHECK(ComputeLodSizeFactor(std::numeric_limits<float>::quiet_NaN(), cfg) == doctest::Approx(1.0f));

    const float smallT0 = ComputeLodThreshold(0u, 0.5f, cfg);
    const float refT0   = ComputeLodThreshold(0u, 3.0f, cfg);
    const float bigT0   = ComputeLodThreshold(0u, 25.0f, cfg);

    CHECK(smallT0 < refT0);
    CHECK(refT0 < bigT0);
    CHECK(refT0 == doctest::Approx(40.0f));
    CHECK(ComputeLodThreshold(1u, 3.0f, cfg) == doctest::Approx(80.0f));
    CHECK(ComputeLodThreshold(2u, 3.0f, cfg) == doctest::Approx(140.0f));
}

TEST_CASE("M2LodSelector transitions monotonically across LOD 0..3 with smooth IGN dissolve bands") {
    const M2LodConfig cfg{};
    constexpr float   kRefRadius = 3.0f;

    // Close -> solid LOD 0
    const M2LodSelection close = SelectM2Lod(10.0f, kRefRadius, 4u, cfg);
    CHECK(close.primaryLod == 0u);
    CHECK(close.secondaryLod == 0u);
    CHECK(close.fadeFactor == 0u);

    // Midpoint of LOD 0->1 band ([34, 40] -> 37 yd) -> fadeFactor ~ 128
    const M2LodSelection mid01 = SelectM2Lod(37.0f, kRefRadius, 4u, cfg);
    CHECK(mid01.primaryLod == 0u);
    CHECK(mid01.secondaryLod == 1u);
    CHECK(mid01.IsCrossFading());
    CHECK(mid01.fadeFactor >= 120u);
    CHECK(mid01.fadeFactor <= 135u);

    // Solid LOD 1 at 55 yd
    const M2LodSelection lod1 = SelectM2Lod(55.0f, kRefRadius, 4u, cfg);
    CHECK(lod1.primaryLod == 1u);
    CHECK(lod1.secondaryLod == 1u);
    CHECK(lod1.fadeFactor == 0u);

    // Midpoint of LOD 1->2 band ([68, 80] -> 74 yd)
    const M2LodSelection mid12 = SelectM2Lod(74.0f, kRefRadius, 4u, cfg);
    CHECK(mid12.primaryLod == 1u);
    CHECK(mid12.secondaryLod == 2u);
    CHECK(mid12.IsCrossFading());
    CHECK(mid12.fadeFactor >= 120u);
    CHECK(mid12.fadeFactor <= 135u);

    // Solid LOD 2 at 100 yd
    const M2LodSelection lod2 = SelectM2Lod(100.0f, kRefRadius, 4u, cfg);
    CHECK(lod2.primaryLod == 2u);
    CHECK(lod2.secondaryLod == 2u);
    CHECK(lod2.fadeFactor == 0u);

    // Solid LOD 3 at 160 yd
    const M2LodSelection lod3 = SelectM2Lod(160.0f, kRefRadius, 4u, cfg);
    CHECK(lod3.primaryLod == 3u);
    CHECK(lod3.secondaryLod == 3u);
    CHECK(lod3.fadeFactor == 0u);

    // Sweep [0, 200] in 0.5 yd steps and verify effective LOD progress (primary + fade/255) is strictly non-decreasing
    float prevProgress = -1.0f;
    for (int step = 0; step <= 400; ++step) {
        const float          d   = static_cast<float>(step) * 0.5f;
        const M2LodSelection sel = SelectM2Lod(d, kRefRadius, 4u, cfg);
        CHECK(sel.primaryLod <= 3u);
        CHECK(sel.secondaryLod <= 3u);
        if (sel.IsCrossFading()) {
            CHECK(sel.secondaryLod == sel.primaryLod + 1u);
            CHECK(sel.fadeFactor >= 1u);
            CHECK(sel.fadeFactor <= 254u);
        } else {
            CHECK(sel.secondaryLod == sel.primaryLod);
            CHECK(sel.fadeFactor == 0u);
        }
        const float progress = static_cast<float>(sel.primaryLod) + static_cast<float>(sel.fadeFactor) / 255.0f;
        CHECK(progress >= prevProgress - 1.0e-5f);
        prevProgress = progress;
    }
}

TEST_CASE("M2LodSelector enableCrossFade=false produces crisp hard switches") {
    M2LodConfig cfg{};
    cfg.enableCrossFade = false;

    for (float d : { 0.0f, 34.0f, 37.0f, 39.9f }) {
        const M2LodSelection s = SelectM2Lod(d, 3.0f, 3u, cfg);
        CHECK(s.primaryLod == 0u);
        CHECK(s.fadeFactor == 0u);
    }
    for (float d : { 40.0f, 60.0f, 79.9f }) {
        const M2LodSelection s = SelectM2Lod(d, 3.0f, 3u, cfg);
        CHECK(s.primaryLod == 1u);
        CHECK(s.fadeFactor == 0u);
    }
    const M2LodSelection farSel = SelectM2Lod(80.0f, 3.0f, 3u, cfg);
    CHECK(farSel.primaryLod == 2u);
    CHECK(farSel.fadeFactor == 0u);
}

TEST_CASE("ComputeWorldCenterRadius extracts tight AABB center and sphere radius") {
    const float wMin[3] = { 10.0f, -4.0f, 2.0f };
    const float wMax[3] = { 16.0f,  4.0f, 2.0f };
    float       center[3] = {};
    float       radius    = 0.0f;
    ComputeWorldCenterRadius(wMin, wMax, center, radius);

    CHECK(center[0] == doctest::Approx(13.0f));
    CHECK(center[1] == doctest::Approx(0.0f));
    CHECK(center[2] == doctest::Approx(2.0f));
    CHECK(radius == doctest::Approx(5.0f));
}

TEST_CASE("NativeM2DrawHeader preserves debug tint flags across binary round-trip") {
    static_assert(sizeof(NativeM2DrawHeader) == 80u);

    for (uint32_t tintFlag : { 0u, static_cast<uint32_t>(kNativeM2DrawDebugTintViolet),
                               static_cast<uint32_t>(kNativeM2DrawDebugTintMode) }) {
        Writer             w;
        NativeM2DrawHeader in{};
        in.flags      = kNativeM2DrawHasLighting | kNativeM2DrawHasAnimTime | tintFlag;
        in.wordCount  = 1u;
        in.animTimeMs = 12345u;
        const uint64_t bits[1] = { 0x5ull };
        WriteNativeM2Draw(w, in, bits);

        const auto& bytes = w.Bytes();
        REQUIRE(bytes.size() >= sizeof(ChunkHeader));
        ChunkHeader ch{};
        std::memcpy(&ch, bytes.data(), sizeof(ch));
        CHECK(ch.id == kChunkNativeM2Draw);

        NativeM2DrawHeader out{};
        const uint64_t*    outBits = nullptr;
        const char*        why     = nullptr;
        REQUIRE_MESSAGE(DecodeNativeM2Draw(bytes.data() + sizeof(ChunkHeader), ch.size, out, outBits, why),
                        (why ? why : ""));
        CHECK(out.flags == in.flags);
        CHECK(out.animTimeMs == 12345u);
        REQUIRE(outBits != nullptr);
        CHECK(outBits[0] == 0x5ull);
    }
}

TEST_CASE("M2Combiner excludes projected ground decals marked with M2Batch::flags & 0x20") {
    wxl::vulkan::m2::M2ModelData model{};
    model.version = 264u;
    model.materials.push_back({ 0u, 0u }); // opaque
    model.materials.push_back({ 0u, 2u }); // alpha-blend transparent

    wxl::vulkan::m2::M2Batch opaqueDecal{};
    opaqueDecal.flags         = 0x20u;
    opaqueDecal.materialIndex = 0u;
    opaqueDecal.textureCount  = 1u;

    wxl::vulkan::m2::M2Batch transpDecal{};
    transpDecal.flags         = 0x20u;
    transpDecal.materialIndex = 1u;
    transpDecal.textureCount  = 1u;

    wxl::vulkan::m2::M2Batch normalOpaque{};
    normalOpaque.flags         = 0x10u;
    normalOpaque.materialIndex = 0u;
    normalOpaque.textureCount  = 1u;

    wxl::vulkan::m2::M2Batch normalTransp{};
    normalTransp.flags         = 0x10u;
    normalTransp.materialIndex = 1u;
    normalTransp.textureCount  = 1u;

    uint16_t mf = 0u, bm = 0u;
    CHECK_FALSE(wxl::vulkan::render::m2::detail::ShouldDrawOpaqueBatch(model, opaqueDecal, mf, bm));
    CHECK_FALSE(wxl::vulkan::render::m2::detail::ShouldDrawTransparentBatch(model, transpDecal, mf, bm));
    CHECK(wxl::vulkan::render::m2::detail::ShouldDrawOpaqueBatch(model, normalOpaque, mf, bm));
    CHECK(wxl::vulkan::render::m2::detail::ShouldDrawTransparentBatch(model, normalTransp, mf, bm));

    uint16_t shaderId = 0x1234u;
    int16_t  tc[4]    = { 0, 0, 0, 0 };
    bool     skip     = false;
    wxl::vulkan::render::m2::detail::ResolveBatchCombiner(model, opaqueDecal, 0u, shaderId, tc, skip);
    CHECK(skip);
    CHECK(shaderId == 0u);

    skip = true;
    wxl::vulkan::render::m2::detail::ResolveBatchCombiner(model, normalOpaque, 0u, shaderId, tc, skip);
    CHECK_FALSE(skip);
}
