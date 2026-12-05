// Terrain alpha map decoding for ADT chunk texture layers.

#include "wxl/vulkan/world/AdtTile.hpp"
#include "AdtTileInternal.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::world {

    namespace detail {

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

    } // namespace detail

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

} // namespace wxl::vulkan::world
