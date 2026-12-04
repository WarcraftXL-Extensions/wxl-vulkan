// Pure CPU BLP2 parser preparing raw BC1/BC2/BC3 blocks or BGRA8 texels ready for Vulkan image upload.

#include "wxl/vulkan/render/core/Blp2.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::render::core {

    namespace {

        constexpr uint32_t kBlp2Magic    = 0x32504C42u; // 'BLP2'
        constexpr size_t   kBlpHeader    = 0x94u;
        constexpr size_t   kBlpPalette   = 0x94u;
        constexpr size_t   kBlpHeaderPal = 0x94u + 0x400u;

        uint32_t Rd32(const uint8_t* p) noexcept {
            uint32_t v = 0u;
            std::memcpy(&v, p, 4u);
            return v;
        }

    } // namespace

    bool PrepareBlpForGpu(const uint8_t* data, size_t size, PreparedBlp& out) {
        out = {};
        if (!data || size < kBlpHeader || Rd32(data) != kBlp2Magic) {
            return false;
        }
        const uint8_t  encoding  = data[0x08u];
        const uint8_t  alpha     = data[0x09u];
        const uint8_t  preferred = data[0x0Au];
        const uint8_t  hasMips   = data[0x0Bu];
        const uint32_t w         = Rd32(data + 0x0Cu);
        const uint32_t h         = Rd32(data + 0x10u);
        if (!w || !h || w > 8192u || h > 8192u) {
            return false;
        }

        out.width       = w;
        out.height      = h;
        out.forceOpaque = (alpha == 0u);

        uint32_t maxMips = 1u;
        if (hasMips) {
            for (uint32_t side = (std::max)(w, h); (side >> maxMips) > 0u && maxMips < 16u; ++maxMips) {
            }
        }

        if (encoding == 2u) {
            const uint32_t dxtKind    = preferred == 7u ? 7u : preferred == 1u ? 1u : 0u;
            const uint32_t blockBytes = dxtKind == 0u ? 8u : 16u;
            if (dxtKind == 7u) {
                out.format = VK_FORMAT_BC3_UNORM_BLOCK;
            } else if (dxtKind == 1u) {
                out.format = VK_FORMAT_BC2_UNORM_BLOCK;
            } else {
                out.format = (alpha != 0u) ? VK_FORMAT_BC1_RGBA_UNORM_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
            }

            size_t totalBytes = 0u;
            for (uint32_t l = 0u; l < maxMips; ++l) {
                const uint32_t lw       = (std::max)(w >> l, 1u);
                const uint32_t lh       = (std::max)(h >> l, 1u);
                const uint32_t off      = Rd32(data + 0x14u + 4u * l);
                const uint32_t len      = Rd32(data + 0x54u + 4u * l);
                const size_t   expected = size_t{ (std::max)((lw + 3u) / 4u, 1u) } *
                                          (std::max)((lh + 3u) / 4u, 1u) * blockBytes;
                if (!off || len < expected || size_t{ off } > size || expected > size - size_t{ off }) {
                    break;
                }
                out.mips.push_back({ lw, lh, totalBytes, expected });
                totalBytes += expected;
            }
            if (out.mips.empty()) {
                return false;
            }
            out.data.resize(totalBytes);
            for (uint32_t l = 0u; l < out.mips.size(); ++l) {
                const uint32_t off = Rd32(data + 0x14u + 4u * l);
                std::memcpy(out.data.data() + out.mips[l].offset, data + off, out.mips[l].size);
            }
            return true;
        }

        if (encoding == 3u) {
            out.format = VK_FORMAT_B8G8R8A8_UNORM;
            size_t totalBytes = 0u;
            for (uint32_t l = 0u; l < maxMips; ++l) {
                const uint32_t lw       = (std::max)(w >> l, 1u);
                const uint32_t lh       = (std::max)(h >> l, 1u);
                const uint32_t off      = Rd32(data + 0x14u + 4u * l);
                const uint32_t len      = Rd32(data + 0x54u + 4u * l);
                const size_t   expected = size_t{ lw } * lh * 4u;
                if (!off || len < expected || size_t{ off } > size || expected > size - size_t{ off }) {
                    break;
                }
                out.mips.push_back({ lw, lh, totalBytes, expected });
                totalBytes += expected;
            }
            if (out.mips.empty()) {
                return false;
            }
            out.data.resize(totalBytes);
            for (uint32_t l = 0u; l < out.mips.size(); ++l) {
                const uint32_t off = Rd32(data + 0x14u + 4u * l);
                std::memcpy(out.data.data() + out.mips[l].offset, data + off, out.mips[l].size);
            }
            return true;
        }

        if (encoding == 1u) {
            if (size < kBlpHeaderPal) {
                return false;
            }
            out.format         = VK_FORMAT_B8G8R8A8_UNORM;
            const uint8_t* pal = data + kBlpPalette;

            size_t totalBytes = 0u;
            for (uint32_t l = 0u; l < maxMips; ++l) {
                const uint32_t lw         = (std::max)(w >> l, 1u);
                const uint32_t lh         = (std::max)(h >> l, 1u);
                const uint32_t off        = Rd32(data + 0x14u + 4u * l);
                const uint32_t len        = Rd32(data + 0x54u + 4u * l);
                const size_t   count      = size_t{ lw } * lh;
                const size_t   alphaBytes = alpha == 1u ? (count + 7u) / 8u : alpha == 4u ? (count + 1u) / 2u : alpha == 8u ? count : 0u;
                if (!off || count + alphaBytes > len || size_t{ off } > size || count + alphaBytes > size - size_t{ off }) {
                    break;
                }
                out.mips.push_back({ lw, lh, totalBytes, count * 4u });
                totalBytes += count * 4u;
            }
            if (out.mips.empty()) {
                return false;
            }
            out.data.resize(totalBytes);
            for (uint32_t l = 0u; l < out.mips.size(); ++l) {
                const uint32_t off   = Rd32(data + 0x14u + 4u * l);
                const size_t   count = size_t{ out.mips[l].width } * out.mips[l].height;
                const uint8_t* src   = data + off;
                const uint8_t* am    = src + count;
                uint8_t*       dst   = out.data.data() + out.mips[l].offset;
                for (size_t i = 0u; i < count; ++i) {
                    const uint8_t* p = pal + 4u * src[i];
                    uint8_t        a = 255u;
                    if (alpha == 1u) {
                        a = ((am[i >> 3u] >> (i & 7u)) & 1u) ? 255u : 0u;
                    } else if (alpha == 4u) {
                        a = static_cast<uint8_t>(((am[i >> 1u] >> ((i & 1u) * 4u)) & 0xFu) * 17u);
                    } else if (alpha == 8u) {
                        a = am[i];
                    }
                    dst[i * 4u + 0u] = p[0]; // B
                    dst[i * 4u + 1u] = p[1]; // G
                    dst[i * 4u + 2u] = p[2]; // R
                    dst[i * 4u + 3u] = a;    // A
                }
            }
            return true;
        }

        return false;
    }

} // namespace wxl::vulkan::render::core
