// Pure CPU BLP2 parser and SKN1 recipe decoder for the 64-bit GPU skin-sheet compositor:
// prepares raw BC1/BC2/BC3 blocks (no CPU DXT decompression) or BGRA8 texels ready for Vulkan image upload,
// and parses the SKN1 recipe the model extension hands on a texture lock (its framing: wxl/m2/SkinSheetRecipe.hpp).

#pragma once

#include "wxl/m2/SkinSheetRecipe.hpp"
#include "wxl/vulkan/render/core/Blp2.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::render::replay::skin {

    using PreparedMip = wxl::vulkan::render::core::PreparedMip;
    using PreparedBlp = wxl::vulkan::render::core::PreparedBlp;

    struct Rect {
        uint32_t x = 0, y = 0, w = 0, h = 0;
    };

    struct RecipeLayer {
        uint8_t              kind  = 0; // 0 = recipe layer, 1 = armour layer
        uint8_t              blend = 0; // 0..6 (Copy, Alpha, AlphaAdd, Multiply, Overlay, Screen, HardLight)
        Rect                 rect;
        std::string          cacheKey;  // normalized path or "#<fnv64>" for inline bytes
        std::string          path;      // original path for native data chain lookup (empty if inline)
        std::vector<uint8_t> inlineBlp; // populated only when inlineLen > 0
    };

    struct ParsedRecipe {
        uint32_t                 width         = 0;
        uint32_t                 height        = 0;
        bool                     retailOverlay = true;
        std::vector<RecipeLayer> layers;
    };

    /// Normalizes a BLP path to lowercase with backslash separators for cache keys.
    std::string NormalizeLayerPath(std::string_view path);

    /// Produces a stable cache key for an unnamed inline BLP buffer.
    std::string InlineLayerKey(const uint8_t* bytes, size_t size);

    /// Parses an SKN1 recipe (wxl::m2::skinsheet) into its header and layer list.
    bool ParseSkinRecipe(const uint8_t* data, size_t size, ParsedRecipe& out);

    /// Prepares a BLP2 buffer for GPU upload: keeps DXT1/DXT3/DXT5 as raw BC1/BC2/BC3 blocks and raw BGRA8 as-is,
    /// unpacking only palette-indexed BLP2 (encoding 1) to BGRA8.
    using wxl::vulkan::render::core::PrepareBlpForGpu;

    /// Picks the smallest mip level of a layer texture whose dimensions are >= wantW x wantH (or 0 if none).
    uint32_t ChooseLayerMip(uint32_t texW, uint32_t texH, uint32_t mipCount, uint32_t wantW, uint32_t wantH);

    /// True when sampling this mip into [wantW x wantH] should use linear magnification (matching CPU Sampler).
    bool UseLinearFilter(uint32_t texW, uint32_t texH, uint32_t mip, uint32_t wantW, uint32_t wantH);

} // namespace wxl::vulkan::render::replay::skin
