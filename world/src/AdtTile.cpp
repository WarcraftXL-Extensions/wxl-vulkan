// WoW 3.3.5a (WotLK) & split-ADT terrain tile parser and mesh builder.

#include "wxl/vulkan/world/AdtTile.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace wxl::vulkan::world {

    namespace {

        struct McnkHeaderRaw {
            uint32_t flags;
            uint32_t indexX;
            uint32_t indexY;
            uint32_t nLayers;
            uint32_t nDoodadRefs;
            uint32_t ofsHeight;
            uint32_t ofsNormal;
            uint32_t ofsLayer;
            uint32_t ofsRefs;
            uint32_t ofsAlpha;
            uint32_t sizeAlpha;
            uint32_t ofsShadow;
            uint32_t sizeShadow;
            uint32_t areaId;
            uint32_t nMapObjRefs;
            uint16_t holes;
            uint16_t unknownButUsed;
            uint8_t  predTex[16];
            uint8_t  noEffectDoodad[8];
            uint32_t ofsSndEmitters;
            uint32_t nSndEmitters;
            uint32_t ofsLiquid;
            uint32_t sizeLiquid;
            float    position[3];
            uint32_t ofsMCCV;
            uint32_t ofsMCLV;
            uint32_t unused;
        };
        static_assert(sizeof(McnkHeaderRaw) == 128, "McnkHeaderRaw must be 128 bytes");

        template <class T>
        bool ReadPod(std::span<const uint8_t> data, size_t offset, T& out) noexcept {
            if (offset > data.size() || sizeof(T) > data.size() - offset) {
                return false;
            }
            std::memcpy(&out, data.data() + offset, sizeof(T));
            return true;
        }

        bool IsAsciiUpperTag(uint32_t magic) noexcept {
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint8_t c = static_cast<uint8_t>((magic >> (i * 8u)) & 0xFFu);
                const bool ok = (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
                if (!ok) {
                    return false;
                }
            }
            return true;
        }

        void ParseMtexPayload(std::span<const uint8_t> payload, std::vector<std::string>& outNames) {
            outNames.clear();
            size_t pos = 0;
            while (pos < payload.size()) {
                size_t end = pos;
                while (end < payload.size() && payload[end] != 0u) {
                    ++end;
                }
                if (end > pos) {
                    outNames.emplace_back(reinterpret_cast<const char*>(payload.data() + pos), end - pos);
                }
                pos = end + 1u;
            }
        }

        void DecodeChunkAlphaMaps(AdtChunkData& chunk, std::span<const uint8_t> mcalPayload, bool forceBigAlpha) noexcept {
            for (uint32_t a = 0; a < 3u; ++a) {
                std::memset(chunk.alphaMaps[a], 0, kAlphaMapBytes);
            }
            if (chunk.layerCount <= 1u || mcalPayload.empty()) {
                return;
            }

            const uint32_t cappedLayers = std::min<uint32_t>(chunk.layerCount, kMaxLayersPerChunk);
            for (uint32_t layerIdx = 1u; layerIdx < cappedLayers; ++layerIdx) {
                const AdtLayer& layer = chunk.layers[layerIdx];
                if ((layer.flags & AdtLayerFlags::UseAlphaMap) == 0u) {
                    continue;
                }
                if (layer.alphaOffset >= mcalPayload.size()) {
                    continue;
                }

                // Determine exact byte slice up to the next subsequent alpha offset (or end of MCAL).
                size_t endOffset = mcalPayload.size();
                for (uint32_t other = layerIdx + 1u; other < cappedLayers; ++other) {
                    const AdtLayer& nextLayer = chunk.layers[other];
                    if ((nextLayer.flags & AdtLayerFlags::UseAlphaMap) != 0u &&
                        nextLayer.alphaOffset > layer.alphaOffset &&
                        nextLayer.alphaOffset < endOffset) {
                        endOffset = nextLayer.alphaOffset;
                    }
                }

                const std::span<const uint8_t> slice =
                    mcalPayload.subspan(layer.alphaOffset, endOffset - layer.alphaOffset);
                (void)DecodeAdtAlphaMap(slice, layer.flags, chunk.alphaMaps[layerIdx - 1u], forceBigAlpha);
            }
        }

        void ParseMcnkSubchunks(std::span<const uint8_t> subStream,
                                AdtChunkData& chunk,
                                std::span<const uint8_t>& outMcalPayload) noexcept {
            size_t offset = 0;
            while (offset + 8u <= subStream.size()) {
                uint32_t subMagic = 0u;
                uint32_t subSize = 0u;
                ReadPod(subStream, offset, subMagic);
                ReadPod(subStream, offset + 4u, subSize);

                const size_t payloadOffset = offset + 8u;
                if (subSize > subStream.size() - payloadOffset) {
                    break;
                }

                const std::span<const uint8_t> payload = subStream.subspan(payloadOffset, subSize);

                if (subMagic == kMagicMCVT) {
                    if (payload.size() >= kVerticesPerChunk * sizeof(float)) {
                        std::memcpy(chunk.heights, payload.data(), kVerticesPerChunk * sizeof(float));
                    }
                } else if (subMagic == kMagicMCNR) {
                    if (payload.size() >= kVerticesPerChunk * 3u) {
                        std::memcpy(chunk.normals, payload.data(), kVerticesPerChunk * 3u);
                    }
                } else if (subMagic == kMagicMCLY) {
                    const uint32_t count = static_cast<uint32_t>(payload.size() / sizeof(AdtLayer));
                    const uint32_t capped = std::min<uint32_t>(count, kMaxLayersPerChunk);
                    chunk.layerCount = capped;
                    for (uint32_t i = 0; i < capped; ++i) {
                        ReadPod(payload, static_cast<size_t>(i) * sizeof(AdtLayer), chunk.layers[i]);
                    }
                } else if (subMagic == kMagicMCAL) {
                    outMcalPayload = payload;
                } else if (subMagic == kMagicMCSH) {
                    if (payload.size() >= kShadowMapBytes) {
                        std::memcpy(chunk.shadowMap, payload.data(), kShadowMapBytes);
                        chunk.hasShadowMap = true;
                    }
                }

                size_t nextOffset = payloadOffset + subSize;

                // WotLK 3.3.5a quirk: MCNR declares size 435 (145 * 3) but writes 13 extra padding bytes on disk.
                if (subMagic == kMagicMCNR && subSize == kVerticesPerChunk * 3u && nextOffset + 13u <= subStream.size()) {
                    uint32_t peekImmediate = 0u;
                    const bool immediateLooksValid =
                        (nextOffset + 8u <= subStream.size()) &&
                        ReadPod(subStream, nextOffset, peekImmediate) &&
                        IsAsciiUpperTag(peekImmediate);
                    if (!immediateLooksValid) {
                        nextOffset += 13u;
                    }
                }

                offset = nextOffset;
            }
        }

        void ParseMcnkOffsetSubchunk(std::span<const uint8_t> chunkWithHeader,
                                     uint32_t relOffset,
                                     uint32_t expectedMagic,
                                     std::span<const uint8_t>& outPayload) noexcept {
            if (relOffset == 0u || static_cast<size_t>(relOffset) + 8u > chunkWithHeader.size()) {
                return;
            }
            uint32_t magic = 0u;
            uint32_t size = 0u;
            ReadPod(chunkWithHeader, relOffset, magic);
            ReadPod(chunkWithHeader, static_cast<size_t>(relOffset) + 4u, size);
            if (magic != expectedMagic) {
                return;
            }
            const size_t payloadOffset = static_cast<size_t>(relOffset) + 8u;
            if (size > chunkWithHeader.size() - payloadOffset) {
                return;
            }
            outPayload = chunkWithHeader.subspan(payloadOffset, size);
        }

        void SetError(std::string* error, std::string msg) {
            if (error) {
                *error = std::move(msg);
            }
        }

        int8_t QuantizeNormalComponent(float v) noexcept {
            const float clamped = std::clamp(v, -1.0f, 1.0f);
            return static_cast<int8_t>(std::lround(clamped * 127.0f));
        }

        void ResetChunk(AdtChunkData& chunk) noexcept {
            std::memset(&chunk, 0, sizeof(AdtChunkData));
        }

        void ResetTile(AdtTileData& tile, int32_t tileX, int32_t tileY) {
            tile.tileX = tileX;
            tile.tileY = tileY;
            tile.version = 18u;
            tile.mhdrFlags = 0u;
            tile.textureNames.clear();
            std::memset(tile.validChunkMask, 0, sizeof(tile.validChunkMask));
            for (AdtChunkData& ch : tile.chunks) {
                ResetChunk(ch);
            }
        }

    } // namespace

    uint32_t AdtTileData::ValidChunkCount() const noexcept {
        uint32_t total = 0u;
        for (uint32_t w : validChunkMask) {
            total += static_cast<uint32_t>(std::popcount(w));
        }
        return total;
    }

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

    bool DecodeAdtAlphaMap(std::span<const uint8_t> mcalSlice,
                           uint32_t layerFlags,
                           uint8_t outAlpha[kAlphaMapBytes],
                           bool forceBigAlpha) noexcept {
        if (!outAlpha) {
            return false;
        }
        std::memset(outAlpha, 0, kAlphaMapBytes);
        if (mcalSlice.empty()) {
            return false;
        }

        // Format 1: RLE-compressed MCAL (WotLK MCLY flags & 0x200).
        if ((layerFlags & AdtLayerFlags::AlphaMapCompressed) != 0u) {
            size_t inPos = 0u;
            size_t outPos = 0u;
            while (outPos < kAlphaMapBytes && inPos < mcalSlice.size()) {
                const uint8_t ctrl = mcalSlice[inPos++];
                const bool fill = (ctrl & 0x80u) != 0u;
                const size_t count = static_cast<size_t>(ctrl & 0x7Fu);
                if (count == 0u) {
                    continue;
                }
                const size_t clampedCount = (std::min)(count, kAlphaMapBytes - outPos);
                if (fill) {
                    if (inPos >= mcalSlice.size()) {
                        return false;
                    }
                    const uint8_t val = mcalSlice[inPos++];
                    std::memset(outAlpha + outPos, val, clampedCount);
                    outPos += clampedCount;
                } else {
                    const size_t avail = (std::min)(clampedCount, mcalSlice.size() - inPos);
                    if (avail == 0u) {
                        return false;
                    }
                    std::memcpy(outAlpha + outPos, mcalSlice.data() + inPos, avail);
                    inPos += avail;
                    outPos += avail;
                }
            }
            return outPos == kAlphaMapBytes;
        }

        // Format 2: Uncompressed 8-bit 4096-byte MCAL (big alpha).
        if (forceBigAlpha || mcalSlice.size() >= kAlphaMapBytes) {
            if (mcalSlice.size() < kAlphaMapBytes) {
                return false;
            }
            std::memcpy(outAlpha, mcalSlice.data(), kAlphaMapBytes);
            return true;
        }

        // Format 3: 4-bit packed 2048-byte MCAL (low nibble = even pixel, high nibble = odd pixel).
        constexpr size_t kPackedBytes = kAlphaMapBytes / 2u; // 2048
        if (mcalSlice.size() >= kPackedBytes) {
            for (size_t i = 0; i < kPackedBytes; ++i) {
                const uint8_t packed = mcalSlice[i];
                const uint8_t lo = static_cast<uint8_t>(packed & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((packed >> 4u) & 0x0Fu);
                outAlpha[i * 2u + 0u] = static_cast<uint8_t>((lo << 4u) | lo);
                outAlpha[i * 2u + 1u] = static_cast<uint8_t>((hi << 4u) | hi);
            }
            return true;
        }

        return false;
    }

    bool ParseAdt(std::span<const uint8_t> bytes,
                  int32_t tileX,
                  int32_t tileY,
                  AdtTileData& out,
                  std::string* error) {
        ResetTile(out, tileX, tileY);

        if (bytes.size() < 8u) {
            SetError(error, "ADT buffer smaller than 8-byte IFF chunk header");
            return false;
        }

        bool sawMver = false;
        uint32_t mcnkSeq = 0u;
        size_t offset = 0u;

        while (offset + 8u <= bytes.size()) {
            uint32_t magic = 0u;
            uint32_t size = 0u;
            ReadPod(bytes, offset, magic);
            ReadPod(bytes, offset + 4u, size);

            const size_t payloadOffset = offset + 8u;
            if (size > bytes.size() - payloadOffset) {
                SetError(error, std::format("ADT chunk at offset {} declares size {} past buffer end {}",
                                            offset, size, bytes.size()));
                return false;
            }

            const std::span<const uint8_t> payload = bytes.subspan(payloadOffset, size);

            if (magic == kMagicMVER) {
                if (size < 4u) {
                    SetError(error, "ADT MVER chunk truncated");
                    return false;
                }
                ReadPod(payload, 0u, out.version);
                sawMver = true;
            } else if (magic == kMagicMHDR) {
                if (size >= 4u) {
                    ReadPod(payload, 0u, out.mhdrFlags);
                }
            } else if (magic == kMagicMTEX) {
                ParseMtexPayload(payload, out.textureNames);
            } else if (magic == kMagicMCNK) {
                if (size < sizeof(McnkHeaderRaw)) {
                    SetError(error, std::format("ADT MCNK #{} smaller than 128-byte header ({} bytes)",
                                                mcnkSeq, size));
                    return false;
                }

                McnkHeaderRaw hdr = {};
                ReadPod(payload, 0u, hdr);

                const uint32_t cx = (hdr.indexX < kAdtChunksPerSide) ? hdr.indexX : (mcnkSeq % kAdtChunksPerSide);
                const uint32_t cy = (hdr.indexY < kAdtChunksPerSide) ? hdr.indexY : (mcnkSeq / kAdtChunksPerSide);
                const uint32_t chunkIdx = cy * kAdtChunksPerSide + cx;

                if (chunkIdx < kChunksPerTile) {
                    AdtChunkData& chunk = out.chunks[chunkIdx];
                    ResetChunk(chunk);
                    chunk.cx = static_cast<uint8_t>(cx);
                    chunk.cy = static_cast<uint8_t>(cy);
                    chunk.flags = hdr.flags;
                    chunk.areaId = hdr.areaId;
                    chunk.holes = hdr.holes;
                    chunk.basePos[0] = hdr.position[0];
                    chunk.basePos[1] = hdr.position[1];
                    chunk.basePos[2] = hdr.position[2];

                    // Default flat +Z normals in case MCNR is absent.
                    for (uint32_t v = 0; v < kVerticesPerChunk; ++v) {
                        chunk.normals[v * 3u + 0u] = 0;
                        chunk.normals[v * 3u + 1u] = 0;
                        chunk.normals[v * 3u + 2u] = 127;
                    }

                    std::span<const uint8_t> mcalPayload;
                    const std::span<const uint8_t> subStream = payload.subspan(sizeof(McnkHeaderRaw));
                    ParseMcnkSubchunks(subStream, chunk, mcalPayload);

                    // Also honor WotLK header offsets when present (relative to MCNK FourCC start).
                    const std::span<const uint8_t> chunkWithHeader = bytes.subspan(offset, size + 8u);
                    std::span<const uint8_t> offPayload;
                    if (hdr.ofsHeight != 0u) {
                        ParseMcnkOffsetSubchunk(chunkWithHeader, hdr.ofsHeight, kMagicMCVT, offPayload);
                        if (offPayload.size() >= kVerticesPerChunk * sizeof(float)) {
                            std::memcpy(chunk.heights, offPayload.data(), kVerticesPerChunk * sizeof(float));
                        }
                    }
                    if (hdr.ofsNormal != 0u) {
                        offPayload = {};
                        ParseMcnkOffsetSubchunk(chunkWithHeader, hdr.ofsNormal, kMagicMCNR, offPayload);
                        if (offPayload.size() >= kVerticesPerChunk * 3u) {
                            std::memcpy(chunk.normals, offPayload.data(), kVerticesPerChunk * 3u);
                        }
                    }
                    if (hdr.ofsLayer != 0u) {
                        offPayload = {};
                        ParseMcnkOffsetSubchunk(chunkWithHeader, hdr.ofsLayer, kMagicMCLY, offPayload);
                        if (!offPayload.empty()) {
                            const uint32_t count = static_cast<uint32_t>(offPayload.size() / sizeof(AdtLayer));
                            const uint32_t capped = std::min<uint32_t>(count, kMaxLayersPerChunk);
                            chunk.layerCount = capped;
                            for (uint32_t i = 0; i < capped; ++i) {
                                ReadPod(offPayload, static_cast<size_t>(i) * sizeof(AdtLayer), chunk.layers[i]);
                            }
                        }
                    }
                    if (hdr.ofsAlpha != 0u && mcalPayload.empty()) {
                        offPayload = {};
                        ParseMcnkOffsetSubchunk(chunkWithHeader, hdr.ofsAlpha, kMagicMCAL, offPayload);
                        if (!offPayload.empty()) {
                            mcalPayload = offPayload;
                        }
                    }
                    if (hdr.ofsShadow != 0u && !chunk.hasShadowMap) {
                        offPayload = {};
                        ParseMcnkOffsetSubchunk(chunkWithHeader, hdr.ofsShadow, kMagicMCSH, offPayload);
                        if (offPayload.size() >= kShadowMapBytes) {
                            std::memcpy(chunk.shadowMap, offPayload.data(), kShadowMapBytes);
                            chunk.hasShadowMap = true;
                        }
                    }

                    if (chunk.layerCount == 0u && hdr.nLayers > 0u) {
                        chunk.layerCount = std::min<uint32_t>(hdr.nLayers, kMaxLayersPerChunk);
                    }

                    DecodeChunkAlphaMaps(chunk, mcalPayload, false);
                    RecomputeChunkBounds(chunk);
                    out.SetChunkValid(chunkIdx);
                }

                ++mcnkSeq;
            }

            offset = payloadOffset + size;
        }

        if (!sawMver && out.ValidChunkCount() == 0u) {
            SetError(error, "ADT buffer contains neither MVER nor valid MCNK chunks");
            return false;
        }

        return true;
    }

    bool ParseAdtTex0(std::span<const uint8_t> bytes,
                      AdtTileData& inOut,
                      std::string* error) {
        if (bytes.size() < 8u) {
            SetError(error, "ADT _tex0 buffer smaller than 8-byte IFF chunk header");
            return false;
        }

        uint32_t mcnkIdx = 0u;
        size_t offset = 0u;
        while (offset + 8u <= bytes.size()) {
            uint32_t magic = 0u;
            uint32_t size = 0u;
            ReadPod(bytes, offset, magic);
            ReadPod(bytes, offset + 4u, size);

            const size_t payloadOffset = offset + 8u;
            if (size > bytes.size() - payloadOffset) {
                SetError(error, std::format("ADT _tex0 chunk at offset {} truncated", offset));
                return false;
            }

            const std::span<const uint8_t> payload = bytes.subspan(payloadOffset, size);
            if (magic == kMagicMTEX) {
                ParseMtexPayload(payload, inOut.textureNames);
            } else if (magic == kMagicMCNK) {
                if (mcnkIdx < kChunksPerTile) {
                    AdtChunkData& chunk = inOut.chunks[mcnkIdx];
                    std::span<const uint8_t> mcalPayload;
                    ParseMcnkSubchunks(payload, chunk, mcalPayload);
                    DecodeChunkAlphaMaps(chunk, mcalPayload, false);
                }
                ++mcnkIdx;
            }

            offset = payloadOffset + size;
        }

        return true;
    }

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
