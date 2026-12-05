// Terrain tile parser for root ADT files and split _tex0 texture files.

#include "wxl/vulkan/world/AdtTile.hpp"
#include "AdtTileInternal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>

namespace wxl::vulkan::world {

    using namespace detail;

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

    } // namespace

    namespace detail {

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

    } // namespace detail

    uint32_t AdtTileData::ValidChunkCount() const noexcept {
        uint32_t total = 0u;
        for (uint32_t w : validChunkMask) {
            total += static_cast<uint32_t>(std::popcount(w));
        }
        return total;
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

} // namespace wxl::vulkan::world
