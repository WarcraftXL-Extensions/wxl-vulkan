// The texture formats of the stream (see TexelFormats.hpp).

#include "replay/TexelFormats.hpp"

#include "replay/GxConstants.hpp"

namespace wxl::vulkan::render::replay {

    // A 16-bit level (4444/1555/565) as BGRA8888, which every GPU takes.
    void Expand16ToBgra8(uint32_t gxFormat, const uint8_t* src, uint32_t w, uint32_t h, uint32_t pitch, std::vector<uint8_t>& out) {
        out.resize(static_cast<size_t>(w) * h * 4);
        for (uint32_t y = 0; y < h; y++) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(y) * pitch);
            uint8_t* dst = out.data() + static_cast<size_t>(y) * w * 4;
            for (uint32_t x = 0; x < w; x++) {
                const uint16_t v = row[x];
                uint8_t b = 0, g = 0, r = 0, a = 255;
                if (gxFormat == gxconst::kTexArgb4444) {
                    b = static_cast<uint8_t>((v & 0xFu) * 17u);
                    g = static_cast<uint8_t>(((v >> 4) & 0xFu) * 17u);
                    r = static_cast<uint8_t>(((v >> 8) & 0xFu) * 17u);
                    a = static_cast<uint8_t>(((v >> 12) & 0xFu) * 17u);
                } else if (gxFormat == gxconst::kTexArgb1555) {
                    b = static_cast<uint8_t>(((v & 31u) * 255u) / 31u);
                    g = static_cast<uint8_t>((((v >> 5) & 31u) * 255u) / 31u);
                    r = static_cast<uint8_t>((((v >> 10) & 31u) * 255u) / 31u);
                    a = (v & 0x8000u) ? 255u : 0u;
                } else { // Rgb565
                    b = static_cast<uint8_t>(((v & 31u) * 255u) / 31u);
                    g = static_cast<uint8_t>((((v >> 5) & 63u) * 255u) / 63u);
                    r = static_cast<uint8_t>((((v >> 11) & 31u) * 255u) / 31u);
                }
                dst[x * 4 + 0] = b;
                dst[x * 4 + 1] = g;
                dst[x * 4 + 2] = r;
                dst[x * 4 + 3] = a;
            }
        }
    }

    FormatMapping MapTexFormat(uint32_t gxFormat, VkFormat depthFormat) {
        switch (gxFormat) {
            case gxconst::kTexAbgr8888: return { VK_FORMAT_R8G8B8A8_UNORM, false, false, 4, false };
            case gxconst::kTexArgb8888: return { VK_FORMAT_B8G8R8A8_UNORM, false, false, 4, false };
            case gxconst::kTexArgb4444:
            case gxconst::kTexArgb1555:
            case gxconst::kTexRgb565:   return { VK_FORMAT_B8G8R8A8_UNORM, true,  false, 4, false };
            case gxconst::kTexDxt1:     return { VK_FORMAT_BC1_RGBA_UNORM_BLOCK, false, true, 8, false };
            case gxconst::kTexDxt3:     return { VK_FORMAT_BC2_UNORM_BLOCK, false, true, 16, false };
            case gxconst::kTexDxt5:     return { VK_FORMAT_BC3_UNORM_BLOCK, false, true, 16, false };
            case gxconst::kTexUv88:     return { VK_FORMAT_R8G8_SNORM, false, false, 2, false };
            case gxconst::kTexGr1616F:  return { VK_FORMAT_R16G16_SFLOAT, false, false, 4, false };
            case gxconst::kTexR32F:     return { VK_FORMAT_R32_SFLOAT, false, false, 4, false };
            case gxconst::kTexD24X8:    return { depthFormat, false, false, 4, true };
            default:                    return {};
        }
    }

} // namespace wxl::vulkan::render::replay
