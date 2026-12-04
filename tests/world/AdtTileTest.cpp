// Unit tests for WoW 3.3.5a (WotLK) & split-ADT terrain parser, MCAL decoders,
// hole-aware mesh builder, and BoundsSoA SIMD frustum culling integration.

#include <doctest/doctest.h>

#include "wxl/vulkan/world/AdtTile.hpp"
#include "wxl/vulkan/world/Culling.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace wxl::vulkan::world;

namespace {

    void AppendBytes(std::vector<uint8_t>& buf, const void* data, size_t size) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + size);
    }

    template <class T>
    void AppendPod(std::vector<uint8_t>& buf, const T& value) {
        AppendBytes(buf, &value, sizeof(T));
    }

    void AppendChunk(std::vector<uint8_t>& buf, uint32_t magic, const std::vector<uint8_t>& payload) {
        const uint32_t size = static_cast<uint32_t>(payload.size());
        AppendPod(buf, magic);
        AppendPod(buf, size);
        if (!payload.empty()) {
            AppendBytes(buf, payload.data(), payload.size());
        }
    }

    /// Encodes a 4096-byte alpha map using WoW 3.3.5a MCAL RLE format (fill + copy packets).
    std::vector<uint8_t> EncodeAlphaRle(const uint8_t src[kAlphaMapBytes]) {
        std::vector<uint8_t> out;
        size_t i = 0;
        while (i < kAlphaMapBytes) {
            // Check for run of identical bytes >= 3.
            size_t run = 1;
            while (i + run < kAlphaMapBytes && run < 127u && src[i + run] == src[i]) {
                ++run;
            }
            if (run >= 3u) {
                out.push_back(static_cast<uint8_t>(0x80u | run));
                out.push_back(src[i]);
                i += run;
            } else {
                size_t litStart = i;
                size_t litLen = 0;
                while (i < kAlphaMapBytes && litLen < 127u) {
                    size_t nextRun = 1;
                    while (i + nextRun < kAlphaMapBytes && nextRun < 3u && src[i + nextRun] == src[i]) {
                        ++nextRun;
                    }
                    if (nextRun >= 3u && litLen > 0u) {
                        break;
                    }
                    ++i;
                    ++litLen;
                }
                out.push_back(static_cast<uint8_t>(litLen));
                AppendBytes(out, src + litStart, litLen);
            }
        }
        return out;
    }

    struct McnkHeaderBuilder {
        uint32_t flags = 0;
        uint32_t indexX = 0;
        uint32_t indexY = 0;
        uint32_t nLayers = 0;
        uint32_t nDoodadRefs = 0;
        uint32_t ofsHeight = 0;
        uint32_t ofsNormal = 0;
        uint32_t ofsLayer = 0;
        uint32_t ofsRefs = 0;
        uint32_t ofsAlpha = 0;
        uint32_t sizeAlpha = 0;
        uint32_t ofsShadow = 0;
        uint32_t sizeShadow = 0;
        uint32_t areaId = 0;
        uint32_t nMapObjRefs = 0;
        uint16_t holes = 0;
        uint16_t unknownButUsed = 0;
        uint8_t  predTex[16] = {};
        uint8_t  noEffectDoodad[8] = {};
        uint32_t ofsSndEmitters = 0;
        uint32_t nSndEmitters = 0;
        uint32_t ofsLiquid = 0;
        uint32_t sizeLiquid = 0;
        float    position[3] = { 0.0f, 0.0f, 0.0f };
        uint32_t ofsMCCV = 0;
        uint32_t ofsMCLV = 0;
        uint32_t unused = 0;
    };
    static_assert(sizeof(McnkHeaderBuilder) == 128);

    void MakePerspectiveLH(float fovYRad, float aspect, float zn, float zf, float out[16]) noexcept {
        std::memset(out, 0, sizeof(float) * 16u);
        const float yScale = 1.0f / std::tan(0.5f * fovYRad);
        const float xScale = yScale / aspect;
        out[0]  = xScale;
        out[5]  = yScale;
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

} // namespace

TEST_CASE("ParseAdt decodes WotLK IFF chunks, MCNR 13-byte pad, all 3 MCAL formats, MCSH, and holes") {
    std::vector<uint8_t> adt;

    // 1. MVER = 18
    {
        std::vector<uint8_t> mverPayload;
        AppendPod<uint32_t>(mverPayload, 18u);
        AppendChunk(adt, kMagicMVER, mverPayload);
    }

    // 2. MHDR (64 bytes, flags = 0x1)
    {
        std::vector<uint8_t> mhdrPayload(64u, 0u);
        const uint32_t flags = 0x1u;
        std::memcpy(mhdrPayload.data(), &flags, sizeof(flags));
        AppendChunk(adt, kMagicMHDR, mhdrPayload);
    }

    // 3. MTEX (4 texture paths)
    {
        std::vector<uint8_t> mtexPayload;
        const char* names[4] = {
            "Tileset\\Elwynn\\ElwynnGrassBase.blp",
            "Tileset\\Elwynn\\ElwynnDirtBase.blp",
            "Tileset\\Elwynn\\ElwynnRockBase.blp",
            "Tileset\\Elwynn\\ElwynnCobbleBase.blp",
        };
        for (const char* s : names) {
            AppendBytes(mtexPayload, s, std::strlen(s) + 1u);
        }
        AppendChunk(adt, kMagicMTEX, mtexPayload);
    }

    // 4. Build a rich MCNK at (cx=3, cy=5) with MCVT, MCNR (+13-byte WotLK padding!), MCLY (4 layers),
    //    MCAL combining 4-bit packed (layer 1), 8-bit uncompressed (layer 2), and RLE (layer 3), plus MCSH.
    float expectedHeights[kVerticesPerChunk] = {};
    int8_t expectedNormals[kVerticesPerChunk * 3u] = {};
    for (uint32_t i = 0; i < kVerticesPerChunk; ++i) {
        expectedHeights[i] = -5.0f + static_cast<float>(i) * 0.25f;
        expectedNormals[i * 3u + 0u] = static_cast<int8_t>((static_cast<int32_t>(i) % 21) - 10);
        expectedNormals[i * 3u + 1u] = static_cast<int8_t>(((static_cast<int32_t>(i) * 3) % 21) - 10);
        expectedNormals[i * 3u + 2u] = 125;
    }

    // Layer 1: 4-bit packed (2048 bytes -> 4096 expanded bytes).
    std::array<uint8_t, 2048> packed4Bit = {};
    std::array<uint8_t, kAlphaMapBytes> expectedAlpha1 = {};
    for (size_t i = 0; i < 2048u; ++i) {
        const uint8_t lo = static_cast<uint8_t>(i & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((i * 7u + 3u) & 0x0Fu);
        packed4Bit[i] = static_cast<uint8_t>((hi << 4u) | lo);
        expectedAlpha1[i * 2u + 0u] = static_cast<uint8_t>(lo * 17u);
        expectedAlpha1[i * 2u + 1u] = static_cast<uint8_t>(hi * 17u);
    }

    // Layer 2: 8-bit uncompressed (4096 bytes).
    std::array<uint8_t, kAlphaMapBytes> expectedAlpha2 = {};
    for (size_t i = 0; i < kAlphaMapBytes; ++i) {
        expectedAlpha2[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    }

    // Layer 3: RLE-compressed (mix of long constant runs and literal sequences).
    std::array<uint8_t, kAlphaMapBytes> expectedAlpha3 = {};
    for (size_t i = 0; i < kAlphaMapBytes; ++i) {
        if (i < 1000u) {
            expectedAlpha3[i] = 0u;
        } else if (i < 1200u) {
            expectedAlpha3[i] = static_cast<uint8_t>((i * 19u) & 0xFFu); // literals
        } else if (i < 3000u) {
            expectedAlpha3[i] = 200u;
        } else {
            expectedAlpha3[i] = static_cast<uint8_t>((i & 1u) ? 77u : 188u); // alternating literals
        }
    }
    const std::vector<uint8_t> encodedRle3 = EncodeAlphaRle(expectedAlpha3.data());

    std::vector<uint8_t> mcalPayload;
    const uint32_t ofsAlpha1 = 0u;
    AppendBytes(mcalPayload, packed4Bit.data(), packed4Bit.size());
    const uint32_t ofsAlpha2 = static_cast<uint32_t>(mcalPayload.size());
    AppendBytes(mcalPayload, expectedAlpha2.data(), expectedAlpha2.size());
    const uint32_t ofsAlpha3 = static_cast<uint32_t>(mcalPayload.size());
    AppendBytes(mcalPayload, encodedRle3.data(), encodedRle3.size());

    std::array<AdtLayer, 4> layers = {};
    layers[0] = { 0u, 0u, 0u, 100u };
    layers[1] = { 1u, AdtLayerFlags::UseAlphaMap, ofsAlpha1, 101u };
    layers[2] = { 2u, AdtLayerFlags::UseAlphaMap, ofsAlpha2, 102u };
    layers[3] = { 3u, AdtLayerFlags::UseAlphaMap | AdtLayerFlags::AlphaMapCompressed, ofsAlpha3, 103u };

    std::array<uint8_t, kShadowMapBytes> expectedShadow = {};
    for (size_t i = 0; i < kShadowMapBytes; ++i) {
        expectedShadow[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
    }

    {
        std::vector<uint8_t> mcnkSub;

        // MCVT
        std::vector<uint8_t> mcvtPayload(sizeof(expectedHeights));
        std::memcpy(mcvtPayload.data(), expectedHeights, sizeof(expectedHeights));
        const uint32_t ofsHeight = 8u + 128u + static_cast<uint32_t>(mcnkSub.size());
        AppendChunk(mcnkSub, kMagicMCVT, mcvtPayload);

        // MCNR with 435-byte declared size + 13 WotLK trailing pad bytes
        std::vector<uint8_t> mcnrPayload(sizeof(expectedNormals));
        std::memcpy(mcnrPayload.data(), expectedNormals, sizeof(expectedNormals));
        const uint32_t ofsNormal = 8u + 128u + static_cast<uint32_t>(mcnkSub.size());
        AppendChunk(mcnkSub, kMagicMCNR, mcnrPayload);
        const uint8_t mcnrPad[13] = { 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C };
        AppendBytes(mcnkSub, mcnrPad, sizeof(mcnrPad));

        // MCLY
        std::vector<uint8_t> mclyPayload(sizeof(layers));
        std::memcpy(mclyPayload.data(), layers.data(), sizeof(layers));
        const uint32_t ofsLayer = 8u + 128u + static_cast<uint32_t>(mcnkSub.size());
        AppendChunk(mcnkSub, kMagicMCLY, mclyPayload);

        // MCAL
        const uint32_t ofsAlpha = 8u + 128u + static_cast<uint32_t>(mcnkSub.size());
        AppendChunk(mcnkSub, kMagicMCAL, mcalPayload);

        // MCSH
        std::vector<uint8_t> mcshPayload(expectedShadow.begin(), expectedShadow.end());
        const uint32_t ofsShadow = 8u + 128u + static_cast<uint32_t>(mcnkSub.size());
        AppendChunk(mcnkSub, kMagicMCSH, mcshPayload);

        McnkHeaderBuilder hdr;
        hdr.flags = AdtChunkFlags::HasMcsh | AdtChunkFlags::DoNotFixAlpha;
        hdr.indexX = 3u;
        hdr.indexY = 5u;
        hdr.nLayers = 4u;
        hdr.ofsHeight = ofsHeight;
        hdr.ofsNormal = ofsNormal;
        hdr.ofsLayer = ofsLayer;
        hdr.ofsAlpha = ofsAlpha;
        hdr.sizeAlpha = static_cast<uint32_t>(mcalPayload.size() + 8u);
        hdr.ofsShadow = ofsShadow;
        hdr.sizeShadow = kShadowMapBytes;
        hdr.areaId = 42u;
        hdr.holes = 0x0001u; // single top-left 2x2 hole bit
        hdr.position[0] = 1200.0f;
        hdr.position[1] = -400.0f;
        hdr.position[2] = 50.0f;

        std::vector<uint8_t> mcnkPayload;
        AppendPod(mcnkPayload, hdr);
        AppendBytes(mcnkPayload, mcnkSub.data(), mcnkSub.size());
        AppendChunk(adt, kMagicMCNK, mcnkPayload);
    }

    auto parsedPtr = std::make_unique<AdtTileData>();
    AdtTileData& parsed = *parsedPtr;
    std::string error;
    REQUIRE_MESSAGE(ParseAdt(adt, 31, 48, parsed, &error), error);

    CHECK(parsed.tileX == 31);
    CHECK(parsed.tileY == 48);
    CHECK(parsed.version == 18u);
    CHECK(parsed.mhdrFlags == 0x1u);
    REQUIRE(parsed.textureNames.size() == 4u);
    CHECK(parsed.textureNames[0] == "Tileset\\Elwynn\\ElwynnGrassBase.blp");
    CHECK(parsed.textureNames[3] == "Tileset\\Elwynn\\ElwynnCobbleBase.blp");

    CHECK(parsed.ValidChunkCount() == 1u);
    const uint32_t idx = 5u * kAdtChunksPerSide + 3u;
    REQUIRE(parsed.IsChunkValid(idx));

    const AdtChunkData& ch = parsed.chunks[idx];
    CHECK(ch.cx == 3u);
    CHECK(ch.cy == 5u);
    CHECK(ch.areaId == 42u);
    CHECK(ch.holes == 0x0001u);
    CHECK(ch.basePos[0] == doctest::Approx(1200.0f));
    CHECK(ch.basePos[1] == doctest::Approx(-400.0f));
    CHECK(ch.basePos[2] == doctest::Approx(50.0f));
    CHECK(ch.layerCount == 4u);

    for (uint32_t i = 0; i < kVerticesPerChunk; ++i) {
        CHECK(ch.heights[i] == doctest::Approx(expectedHeights[i]));
        CHECK(ch.normals[i * 3u + 0u] == expectedNormals[i * 3u + 0u]);
        CHECK(ch.normals[i * 3u + 1u] == expectedNormals[i * 3u + 1u]);
        CHECK(ch.normals[i * 3u + 2u] == expectedNormals[i * 3u + 2u]);
    }

    // Verify all 3 MCAL decoders bit-for-bit!
    CHECK(std::memcmp(ch.alphaMaps[0], expectedAlpha1.data(), kAlphaMapBytes) == 0);
    CHECK(std::memcmp(ch.alphaMaps[1], expectedAlpha2.data(), kAlphaMapBytes) == 0);
    CHECK(std::memcmp(ch.alphaMaps[2], expectedAlpha3.data(), kAlphaMapBytes) == 0);

    CHECK(ch.hasShadowMap);
    CHECK(std::memcmp(ch.shadowMap, expectedShadow.data(), kShadowMapBytes) == 0);

    // Verify computed world AABB bounds.
    CHECK(ch.minBounds[0] == doctest::Approx(1200.0f - kChunkSize));
    CHECK(ch.maxBounds[0] == doctest::Approx(1200.0f));
    CHECK(ch.minBounds[1] == doctest::Approx(-400.0f - kChunkSize));
    CHECK(ch.maxBounds[1] == doctest::Approx(-400.0f));
    CHECK(ch.minBounds[2] == doctest::Approx(50.0f + expectedHeights[0]));
    CHECK(ch.maxBounds[2] == doctest::Approx(50.0f + expectedHeights[kVerticesPerChunk - 1u]));

    // Verify ParseAdtTex0 overlay (Cataclysm+ split ADT).
    std::vector<uint8_t> tex0;
    {
        std::vector<uint8_t> mtexNew;
        const char* p = "Tileset\\Split\\Override.blp";
        AppendBytes(mtexNew, p, std::strlen(p) + 1u);
        AppendChunk(tex0, kMagicMTEX, mtexNew);

        // Headerless MCNK #0 with 1 layer.
        std::vector<uint8_t> sub0;
        AdtLayer singleLayer = { 0u, 0u, 0u, 777u };
        std::vector<uint8_t> mcly0(sizeof(AdtLayer));
        std::memcpy(mcly0.data(), &singleLayer, sizeof(AdtLayer));
        AppendChunk(sub0, kMagicMCLY, mcly0);
        AppendChunk(tex0, kMagicMCNK, sub0);
    }
    REQUIRE(ParseAdtTex0(tex0, parsed, &error));
    REQUIRE(parsed.textureNames.size() == 1u);
    CHECK(parsed.textureNames[0] == "Tileset\\Split\\Override.blp");
    CHECK(parsed.chunks[0].layerCount == 1u);
    CHECK(parsed.chunks[0].layers[0].effectId == 777u);
}

TEST_CASE("BuildChunkMesh emits exact hole-aware triangle counts, unit normals, and +Z winding") {
    AdtChunkData chunk;
    chunk.basePos[0] = 100.0f;
    chunk.basePos[1] = 200.0f;
    chunk.basePos[2] = 10.0f;
    for (uint32_t i = 0; i < kVerticesPerChunk; ++i) {
        chunk.heights[i] = 0.0f;
        chunk.normals[i * 3u + 0u] = 0;
        chunk.normals[i * 3u + 1u] = 0;
        chunk.normals[i * 3u + 2u] = 127;
    }
    RecomputeChunkBounds(chunk);

    std::vector<TerrainVertex> verts;
    std::vector<uint32_t> indices;

    // 1. holes = 0 -> 256 triangles (768 indices)
    chunk.holes = 0u;
    BuildChunkMesh(chunk, verts, indices);
    REQUIRE(verts.size() == kVerticesPerChunk);
    CHECK(indices.size() == 256u * 3u);

    // Every vertex must lie within chunk AABB and have unit normal +Z.
    for (const TerrainVertex& v : verts) {
        CHECK(v.pos[0] >= chunk.minBounds[0] - 1e-4f);
        CHECK(v.pos[0] <= chunk.maxBounds[0] + 1e-4f);
        CHECK(v.pos[1] >= chunk.minBounds[1] - 1e-4f);
        CHECK(v.pos[1] <= chunk.maxBounds[1] + 1e-4f);
        CHECK(v.pos[2] >= chunk.minBounds[2] - 1e-4f);
        CHECK(v.pos[2] <= chunk.maxBounds[2] + 1e-4f);
        const float nLen = std::sqrt(v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2]);
        CHECK(nLen == doctest::Approx(1.0f).epsilon(1e-4));
        CHECK(v.normal[2] == doctest::Approx(1.0f).epsilon(1e-4));
    }

    // Every triangle must have positive +Z geometric cross product.
    for (size_t t = 0; t < indices.size(); t += 3u) {
        REQUIRE(indices[t + 0u] < kVerticesPerChunk);
        REQUIRE(indices[t + 1u] < kVerticesPerChunk);
        REQUIRE(indices[t + 2u] < kVerticesPerChunk);
        const TerrainVertex& a = verts[indices[t + 0u]];
        const TerrainVertex& b = verts[indices[t + 1u]];
        const TerrainVertex& c = verts[indices[t + 2u]];
        const float e1x = b.pos[0] - a.pos[0];
        const float e1y = b.pos[1] - a.pos[1];
        const float e2x = c.pos[0] - a.pos[0];
        const float e2y = c.pos[1] - a.pos[1];
        const float crossZ = e1x * e2y - e1y * e2x;
        CHECK(crossZ > 0.0f);
    }

    // 2. Single hole bit set -> skips 2x2 = 4 quads -> 240 triangles (720 indices)
    chunk.holes = 0x0001u;
    BuildChunkMesh(chunk, verts, indices);
    CHECK(verts.size() == kVerticesPerChunk);
    CHECK(indices.size() == 240u * 3u);

    // Test every individual bit position 0..15 produces exactly 240 triangles.
    for (uint32_t bit = 0; bit < 16u; ++bit) {
        chunk.holes = static_cast<uint16_t>(1u << bit);
        BuildChunkMesh(chunk, verts, indices);
        CHECK(indices.size() == 240u * 3u);
    }

    // 3. holes = 0xFFFF -> 0 triangles (0 indices)
    chunk.holes = 0xFFFFu;
    BuildChunkMesh(chunk, verts, indices);
    CHECK(verts.size() == kVerticesPerChunk);
    CHECK(indices.empty());
}

TEST_CASE("MakeSyntheticAdtTile populates valid AABBs and integrates with SIMD frustum culling") {
    SyntheticAdtDesc desc;
    desc.baseHeight = 0.0f;
    desc.hillAmplitude = 25.0f;
    desc.populateCenterHole = true;
    desc.holeChunkX = 8u;
    desc.holeChunkY = 8u;
    desc.holeMask = 0xFFFFu;

    const auto tilePtr = MakeSyntheticAdtTile(32, 32, desc);
    const AdtTileData& tile = *tilePtr;
    CHECK(tile.ValidChunkCount() == kChunksPerTile);
    CHECK(tile.textureNames.size() == 4u);
    CHECK(tile.chunks[8u * 16u + 8u].holes == 0xFFFFu);

    // Tile (32, 32) covers world X in [-533.33333, 0], Y in [-533.33333, 0].
    const float tileCenterX = -kTileSize * 0.5f;
    const float tileCenterY = -kTileSize * 0.5f;

    BoundsSoA bounds;
    BuildTileBoundsSoA(tile, bounds);
    REQUIRE(bounds.Count() == kChunksPerTile);

    float proj[16] = {};
    MakePerspectiveLH(60.0f * 3.1415926535f / 180.0f, 16.0f / 9.0f, 1.0f, 4000.0f, proj);

    // Camera high above looking straight down at tile center: all 255 non-holed chunks visible.
    {
        const float eye[3] = { tileCenterX, tileCenterY, 900.0f };
        const float at[3]  = { tileCenterX, tileCenterY, 0.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };
        float view[16] = {};
        float vp[16] = {};
        MakeLookAtLH(eye, at, up, view);
        Mul4x4(view, proj, vp);

        const Frustum frustum = Frustum::FromViewProjection(vp);
        CullResult res;
        CullVisible(bounds, frustum, VisibilityBits::Visible, VisibilityBits::Culled, res);
        CHECK(res.testedCount == kChunksPerTile);
        CHECK(res.VisibleCount() == kChunksPerTile - 1u); // center chunk excluded because holes == 0xFFFF
    }

    // Camera looking straight up away from the terrain: 0 chunks visible.
    {
        const float eye[3] = { tileCenterX, tileCenterY, 100.0f };
        const float at[3]  = { tileCenterX, tileCenterY, 500.0f };
        const float up[3]  = { 1.0f, 0.0f, 0.0f };
        float view[16] = {};
        float vp[16] = {};
        MakeLookAtLH(eye, at, up, view);
        Mul4x4(view, proj, vp);

        const Frustum frustum = Frustum::FromViewProjection(vp);
        CullResult res;
        CullVisible(bounds, frustum, VisibilityBits::Visible, VisibilityBits::Culled, res);
        CHECK(res.VisibleCount() == 0u);
    }

    // Close low-altitude camera looking at one corner: strict subset visible.
    {
        const float eye[3] = { -15.0f, -15.0f, 80.0f };
        const float at[3]  = { -60.0f, -60.0f, 0.0f };
        const float up[3]  = { 0.0f, 0.0f, 1.0f };
        float view[16] = {};
        float vp[16] = {};
        MakeLookAtLH(eye, at, up, view);
        Mul4x4(view, proj, vp);

        const Frustum frustum = Frustum::FromViewProjection(vp);
        CullResult res;
        CullVisible(bounds, frustum, VisibilityBits::Visible, VisibilityBits::Culled, res);
        CHECK(res.VisibleCount() > 0u);
        CHECK(res.VisibleCount() < 128u);
    }
}

TEST_CASE("ParseAdt rejects truncated or empty buffers cleanly") {
    auto out = std::make_unique<AdtTileData>();
    std::string err;

    CHECK_FALSE(ParseAdt({}, 0, 0, *out, &err));
    CHECK_FALSE(err.empty());

    const uint8_t bogus[12] = { 'R', 'E', 'V', 'M', 0xFF, 0x00, 0x00, 0x00, 18, 0, 0, 0 };
    err.clear();
    CHECK_FALSE(ParseAdt(bogus, 0, 0, *out, &err));
    CHECK_FALSE(err.empty());
}
