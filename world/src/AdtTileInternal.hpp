// Internal helpers shared by the ADT tile parser, alpha map decoder and synthetic tile builder.

#pragma once

#include <cstdint>
#include <span>

#include "wxl/vulkan/world/AdtTile.hpp"

namespace wxl::vulkan::world {

    namespace detail {

        // Decodes every alpha-mapped layer of the chunk from its MCAL payload into chunk.alphaMaps.
        void DecodeChunkAlphaMaps(AdtChunkData& chunk, std::span<const uint8_t> mcalPayload, bool forceBigAlpha) noexcept;

        // Zeroes every field of the chunk.
        void ResetChunk(AdtChunkData& chunk) noexcept;

        // Resets the tile to an empty tile at the given coordinates with all chunks zeroed.
        void ResetTile(AdtTileData& tile, int32_t tileX, int32_t tileY);

    } // namespace detail

} // namespace wxl::vulkan::world
