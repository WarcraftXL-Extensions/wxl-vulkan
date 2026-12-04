// Pure CPU BLP2 parser preparing raw BC1/BC2/BC3 blocks (no CPU DXT decompression) or BGRA8 texels
// (with full mip chains) ready for Vulkan image upload. Shared across skin compositor and native M2/WMO/terrain caches.

#ifndef WXL_VULKAN_RENDER_CORE_BLP2_HPP
#define WXL_VULKAN_RENDER_CORE_BLP2_HPP

#include <volk.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace wxl::vulkan::render::core {

    struct PreparedMip {
        uint32_t width  = 0u;
        uint32_t height = 0u;
        size_t   offset = 0u;
        size_t   size   = 0u;
    };

    struct PreparedBlp {
        VkFormat                 format      = VK_FORMAT_UNDEFINED;
        uint32_t                 width       = 0u;
        uint32_t                 height      = 0u;
        bool                     forceOpaque = false;
        std::vector<PreparedMip> mips;
        std::vector<uint8_t>     data;
    };

    /// Prepares a BLP2 buffer for GPU upload: keeps DXT1/DXT3/DXT5 as raw BC1/BC2/BC3 blocks and raw BGRA8 as-is,
    /// unpacking only palette-indexed BLP2 (encoding 1) to BGRA8.
    bool PrepareBlpForGpu(const uint8_t* data, size_t size, PreparedBlp& out);

} // namespace wxl::vulkan::render::core

#endif
