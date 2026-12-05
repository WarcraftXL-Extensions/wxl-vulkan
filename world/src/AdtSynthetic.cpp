// Procedural synthetic ADT tile generation driven by SyntheticAdtDesc.

#include "wxl/vulkan/world/AdtTile.hpp"
#include "AdtTileInternal.hpp"

#include <algorithm>
#include <cmath>

namespace wxl::vulkan::world {

    using namespace detail;

    namespace {

        int8_t QuantizeNormalComponent(float v) noexcept {
            const float clamped = std::clamp(v, -1.0f, 1.0f);
            return static_cast<int8_t>(std::lround(clamped * 127.0f));
        }

    } // namespace

    void FillSyntheticAdtTile(int32_t tileX, int32_t tileY, AdtTileData& tile, const SyntheticAdtDesc& desc) {
        ResetTile(tile, tileX, tileY);
        tile.version = 18u;
        tile.textureNames = {
            "Tileset\\Synthetic\\Grass.blp",
            "Tileset\\Synthetic\\Dirt.blp",
            "Tileset\\Synthetic\\Rock.blp",
            "Tileset\\Synthetic\\Snow.blp",
        };

        const float tileOriginX = kMapOriginOffset - static_cast<float>(tileY) * kTileSize;
        const float tileOriginY = kMapOriginOffset - static_cast<float>(tileX) * kTileSize;

        // Smooth rolling hills function H(x, y) and its analytic gradient (dH/dx, dH/dy).
        const float freq = desc.hillFrequency;
        const float amp = desc.hillAmplitude;
        auto evalHeight = [&](float wx, float wy) -> float {
            const float lx = wx - tileOriginX;
            const float ly = wy - tileOriginY;
            return desc.baseHeight
                 + amp * (0.60f * std::sin(lx * freq) * std::cos(ly * freq)
                        + 0.25f * std::sin((lx + ly) * freq * 1.7f)
                        + 0.15f * std::cos((lx - ly) * freq * 2.3f));
        };
        auto evalNormal = [&](float wx, float wy, float outN[3]) {
            const float lx = wx - tileOriginX;
            const float ly = wy - tileOriginY;
            const float dHdx = amp * (0.60f * freq * std::cos(lx * freq) * std::cos(ly * freq)
                                    + 0.25f * freq * 1.7f * std::cos((lx + ly) * freq * 1.7f)
                                    - 0.15f * freq * 2.3f * std::sin((lx - ly) * freq * 2.3f));
            const float dHdy = amp * (-0.60f * freq * std::sin(lx * freq) * std::sin(ly * freq)
                                    + 0.25f * freq * 1.7f * std::cos((lx + ly) * freq * 1.7f)
                                    + 0.15f * freq * 2.3f * std::sin((lx - ly) * freq * 2.3f));
            float nx = -dHdx;
            float ny = -dHdy;
            float nz = 1.0f;
            const float invLen = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            outN[0] = nx * invLen;
            outN[1] = ny * invLen;
            outN[2] = nz * invLen;
        };

        for (uint32_t cy = 0; cy < kAdtChunksPerSide; ++cy) {
            for (uint32_t cx = 0; cx < kAdtChunksPerSide; ++cx) {
                const uint32_t chunkIdx = cy * kAdtChunksPerSide + cx;
                AdtChunkData& chunk = tile.chunks[chunkIdx];
                ResetChunk(chunk);
                chunk.cx = static_cast<uint8_t>(cx);
                chunk.cy = static_cast<uint8_t>(cy);
                chunk.flags = AdtChunkFlags::DoNotFixAlpha;
                chunk.areaId = 1u;
                chunk.basePos[0] = tileOriginX - static_cast<float>(cy) * kChunkSize;
                chunk.basePos[1] = tileOriginY - static_cast<float>(cx) * kChunkSize;
                chunk.basePos[2] = desc.baseHeight;

                if (desc.populateCenterHole && cx == desc.holeChunkX && cy == desc.holeChunkY) {
                    chunk.holes = desc.holeMask;
                }

                // Populate 145 MCVT heights and MCNR normals in exact interleaved order.
                for (uint32_t row = 0; row < kOuterGridSize; ++row) {
                    for (uint32_t col = 0; col < kOuterGridSize; ++col) {
                        const uint32_t v = row * 17u + col;
                        const float wx = chunk.basePos[0] - static_cast<float>(row) * kUnitSize;
                        const float wy = chunk.basePos[1] - static_cast<float>(col) * kUnitSize;
                        chunk.heights[v] = evalHeight(wx, wy) - chunk.basePos[2];
                        float n[3];
                        evalNormal(wx, wy, n);
                        chunk.normals[v * 3u + 0u] = QuantizeNormalComponent(n[0]);
                        chunk.normals[v * 3u + 1u] = QuantizeNormalComponent(n[1]);
                        chunk.normals[v * 3u + 2u] = QuantizeNormalComponent(n[2]);
                    }
                    if (row < kInnerGridSize) {
                        for (uint32_t col = 0; col < kInnerGridSize; ++col) {
                            const uint32_t v = row * 17u + 9u + col;
                            const float wx = chunk.basePos[0] - (static_cast<float>(row) + 0.5f) * kUnitSize;
                            const float wy = chunk.basePos[1] - (static_cast<float>(col) + 0.5f) * kUnitSize;
                            chunk.heights[v] = evalHeight(wx, wy) - chunk.basePos[2];
                            float n[3];
                            evalNormal(wx, wy, n);
                            chunk.normals[v * 3u + 0u] = QuantizeNormalComponent(n[0]);
                            chunk.normals[v * 3u + 1u] = QuantizeNormalComponent(n[1]);
                            chunk.normals[v * 3u + 2u] = QuantizeNormalComponent(n[2]);
                        }
                    }
                }

                // 4 texture layers with smooth height/slope alpha splat maps.
                chunk.layerCount = 4u;
                for (uint32_t l = 0; l < 4u; ++l) {
                    chunk.layers[l].textureId = l;
                    chunk.layers[l].flags = (l == 0u) ? 0u : AdtLayerFlags::UseAlphaMap;
                    chunk.layers[l].alphaOffset = (l == 0u) ? 0u : (l - 1u) * kAlphaMapBytes;
                    chunk.layers[l].effectId = l;
                }

                const float safeAmp = (std::max)(std::abs(amp), 1.0f);
                for (uint32_t ay = 0; ay < kAlphaMapResolution; ++ay) {
                    const float fy = static_cast<float>(ay) / static_cast<float>(kAlphaMapResolution - 1u);
                    const float wx = chunk.basePos[0] - fy * kChunkSize;
                    for (uint32_t ax = 0; ax < kAlphaMapResolution; ++ax) {
                        const float fx = static_cast<float>(ax) / static_cast<float>(kAlphaMapResolution - 1u);
                        const float wy = chunk.basePos[1] - fx * kChunkSize;
                        const float relH = (evalHeight(wx, wy) - desc.baseHeight) / safeAmp; // ~[-1, +1]
                        float n[3];
                        evalNormal(wx, wy, n);
                        const float slope = 1.0f - std::clamp(n[2], 0.0f, 1.0f);

                        // Layer 1 (dirt): mid-low elevations + gentle variation
                        const float wDirt = std::clamp(0.45f - 0.55f * relH, 0.0f, 0.85f);
                        // Layer 2 (rock): steeper slopes
                        const float wRock = std::clamp(slope * 3.5f, 0.0f, 0.90f);
                        // Layer 3 (snow): high peaks
                        const float wSnow = std::clamp((relH - 0.35f) * 1.6f, 0.0f, 1.0f);

                        const float sum = wDirt + wRock + wSnow;
                        const float normScale = (sum > 1.0f) ? (1.0f / sum) : 1.0f;

                        const size_t px = static_cast<size_t>(ay) * kAlphaMapResolution + ax;
                        chunk.alphaMaps[0][px] = static_cast<uint8_t>(std::lround(wDirt * normScale * 255.0f));
                        chunk.alphaMaps[1][px] = static_cast<uint8_t>(std::lround(wRock * normScale * 255.0f));
                        chunk.alphaMaps[2][px] = static_cast<uint8_t>(std::lround(wSnow * normScale * 255.0f));
                    }
                }

                RecomputeChunkBounds(chunk);
                tile.SetChunkValid(chunkIdx);
            }
        }
    }

    std::unique_ptr<AdtTileData> MakeSyntheticAdtTile(int32_t tileX, int32_t tileY, const SyntheticAdtDesc& desc) {
        auto tile = std::make_unique<AdtTileData>();
        FillSyntheticAdtTile(tileX, tileY, *tile, desc);
        return tile;
    }

} // namespace wxl::vulkan::world
