// SPDX-License-Identifier: GPL-3.0-or-later
// Part of AdtTileTest.cpp: the geometry made from ADT chunks: the hole-aware chunk mesh (triangle counts, normals,
// winding) and the synthetic tile's bounds under SIMD frustum culling, with the camera matrices it uses.

namespace {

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
