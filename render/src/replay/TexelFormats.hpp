// The texture formats of the stream: what a GX format is in Vulkan, and the 16-bit formats expanded to BGRA8 (every
// GPU takes it). Used by the live switch session and by wxl-vulkan-gx-replay alike.

#pragma once

#include <cstdint>
#include <vector>

#include <volk.h>

namespace wxl::vulkan::render::replay {

    struct FormatMapping {
        VkFormat vk = VK_FORMAT_UNDEFINED;
        bool     expand16 = false;
        bool     compressed = false;
        uint32_t blockBytes = 0;
        bool     isDepth = false;
    };

    /// The Vulkan format of an EGxTexFormat; vk is VK_FORMAT_UNDEFINED for one the host does not take. @p depthFormat is
    /// the depth format the adapter chose, for D24X8.
    FormatMapping MapTexFormat(uint32_t gxFormat, VkFormat depthFormat);

    /// A 16-bit level (4444, 1555, 565) as BGRA8888.
    void Expand16ToBgra8(uint32_t gxFormat, const uint8_t* src, uint32_t w, uint32_t h, uint32_t pitch, std::vector<uint8_t>& out);

} // namespace wxl::vulkan::render::replay
