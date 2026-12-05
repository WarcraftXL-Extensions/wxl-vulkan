// Terrain chunk bounds, render mesh and SoA bounds builders for ADT tiles.

#include "wxl/vulkan/world/AdtTile.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace wxl::vulkan::world {

    void RecomputeChunkBounds(AdtChunkData& chunk) noexcept {
        float minH = (std::numeric_limits<float>::max)();
        float maxH = std::numeric_limits<float>::lowest();
        for (uint32_t i = 0; i < kVerticesPerChunk; ++i) {
            const float h = chunk.heights[i];
            minH = (std::min)(minH, h);
            maxH = (std::max)(maxH, h);
        }
        if (minH > maxH) {
            minH = 0.0f;
            maxH = 0.0f;
        }

        chunk.minBounds[0] = chunk.basePos[0] - kChunkSize;
        chunk.maxBounds[0] = chunk.basePos[0];
        chunk.minBounds[1] = chunk.basePos[1] - kChunkSize;
        chunk.maxBounds[1] = chunk.basePos[1];
        chunk.minBounds[2] = chunk.basePos[2] + minH;
        chunk.maxBounds[2] = chunk.basePos[2] + maxH;
    }

    void BuildChunkMesh(const AdtChunkData& chunk,
                        std::vector<TerrainVertex>& outVertices,
                        std::vector<uint32_t>& outIndices) {
        outVertices.clear();
        outIndices.clear();
        outVertices.resize(kVerticesPerChunk);

        auto writeVertex = [&](uint32_t v, float col, float row) {
            TerrainVertex& dst = outVertices[v];
            dst.pos[0] = chunk.basePos[0] - row * kUnitSize;
            dst.pos[1] = chunk.basePos[1] - col * kUnitSize;
            dst.pos[2] = chunk.basePos[2] + chunk.heights[v];

            float nx = static_cast<float>(chunk.normals[v * 3u + 0u]) / 127.0f;
            float ny = static_cast<float>(chunk.normals[v * 3u + 1u]) / 127.0f;
            float nz = static_cast<float>(chunk.normals[v * 3u + 2u]) / 127.0f;
            const float lenSq = nx * nx + ny * ny + nz * nz;
            if (lenSq > 1.0e-8f) {
                const float invLen = 1.0f / std::sqrt(lenSq);
                dst.normal[0] = nx * invLen;
                dst.normal[1] = ny * invLen;
                dst.normal[2] = nz * invLen;
            } else {
                dst.normal[0] = 0.0f;
                dst.normal[1] = 0.0f;
                dst.normal[2] = 1.0f;
            }

            dst.uv[0] = col;
            dst.uv[1] = row;
            dst.alphaUv[0] = col * (1.0f / 8.0f);
            dst.alphaUv[1] = row * (1.0f / 8.0f);
        };

        for (uint32_t row = 0; row < kOuterGridSize; ++row) {
            for (uint32_t col = 0; col < kOuterGridSize; ++col) {
                writeVertex(row * 17u + col, static_cast<float>(col), static_cast<float>(row));
            }
            if (row < kInnerGridSize) {
                for (uint32_t col = 0; col < kInnerGridSize; ++col) {
                    writeVertex(row * 17u + 9u + col,
                                static_cast<float>(col) + 0.5f,
                                static_cast<float>(row) + 0.5f);
                }
            }
        }

        if (chunk.holes == 0xFFFFu) {
            return;
        }

        outIndices.reserve(kMaxIndicesPerChunk);
        for (uint32_t qy = 0; qy < kQuadsPerSide; ++qy) {
            for (uint32_t qx = 0; qx < kQuadsPerSide; ++qx) {
                const uint32_t holeBit = (qy / 2u) * 4u + (qx / 2u);
                if ((chunk.holes & (1u << holeBit)) != 0u) {
                    continue;
                }

                const uint32_t tl = qy * 17u + qx;
                const uint32_t tr = tl + 1u;
                const uint32_t c  = qy * 17u + 9u + qx;
                const uint32_t bl = (qy + 1u) * 17u + qx;
                const uint32_t br = bl + 1u;

                // 4 triangles per quad radiating from inner center vertex, all oriented with +Z geometric normal.
                outIndices.push_back(c); outIndices.push_back(tr); outIndices.push_back(tl);
                outIndices.push_back(c); outIndices.push_back(br); outIndices.push_back(tr);
                outIndices.push_back(c); outIndices.push_back(bl); outIndices.push_back(br);
                outIndices.push_back(c); outIndices.push_back(tl); outIndices.push_back(bl);
            }
        }
    }

    void BuildTileBoundsSoA(const AdtTileData& tile, BoundsSoA& outBounds) {
        outBounds.Clear();
        outBounds.Reserve(kChunksPerTile);
        for (uint32_t i = 0; i < kChunksPerTile; ++i) {
            const AdtChunkData& chunk = tile.chunks[i];
            WorldBounds wb;
            wb.min[0] = chunk.minBounds[0];
            wb.min[1] = chunk.minBounds[1];
            wb.min[2] = chunk.minBounds[2];
            wb.max[0] = chunk.maxBounds[0];
            wb.max[1] = chunk.maxBounds[1];
            wb.max[2] = chunk.maxBounds[2];

            const bool drawable = tile.IsChunkValid(i) && (chunk.holes != 0xFFFFu);
            const uint32_t visFlags = drawable
                ? (VisibilityBits::Visible | VisibilityBits::Static | VisibilityBits::ShadowCaster)
                : VisibilityBits::Culled;
            outBounds.Push(EntityHandle{ i + 1u }, visFlags, wb);
        }
    }

} // namespace wxl::vulkan::world
