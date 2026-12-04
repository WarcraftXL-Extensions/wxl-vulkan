// Pure CPU BLP2 parser and SKN1 recipe decoder for the 64-bit GPU skin-sheet compositor.

#include "replay/SkinBlpParser.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::replay::skin {

    namespace {
        uint32_t Rd32(const uint8_t* p) {
            uint32_t v;
            std::memcpy(&v, p, 4);
            return v;
        }

        uint16_t Rd16(const uint8_t* p) {
            uint16_t v;
            std::memcpy(&v, p, 2);
            return v;
        }

        uint64_t Fnv64(const uint8_t* data, size_t size) {
            uint64_t h = 0xCBF29CE484222325ull;
            for (size_t i = 0; i < size; ++i) {
                h = (h ^ data[i]) * 0x100000001B3ull;
            }
            return h;
        }
    } // namespace

    std::string NormalizeLayerPath(std::string_view path) {
        std::string key(path);
        for (char& c : key) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            else if (c == '/') c = '\\';
        }
        return key;
    }

    std::string InlineLayerKey(const uint8_t* bytes, size_t size) {
        return std::format("#{:016x}:{}", Fnv64(bytes, size), size);
    }

    bool ParseSkinRecipe(const uint8_t* data, size_t size, ParsedRecipe& out) {
        out = {};
        if (!data || size < 12 || Rd32(data) != kRecipeMagic) return false;
        const uint32_t w          = Rd16(data + 4);
        const uint32_t h          = Rd16(data + 6);
        const uint32_t layerCount = Rd16(data + 8);
        const uint32_t flags      = Rd16(data + 10);
        if (!w || !h || w > 4096 || h > 4096) return false;

        out.width         = w;
        out.height        = h;
        out.retailOverlay = (flags & 1u) != 0;
        out.layers.reserve((std::min)(layerCount, 128u));

        size_t at = 12;
        for (uint32_t i = 0; i < layerCount && at + 16 <= size; ++i) {
            const uint8_t  kind      = data[at + 0];
            const uint8_t  blend     = data[at + 1];
            const Rect     rect      = { Rd16(data + at + 2), Rd16(data + at + 4), Rd16(data + at + 6), Rd16(data + at + 8) };
            const uint16_t pathLen   = Rd16(data + at + 10);
            const uint32_t inlineLen = Rd32(data + at + 12);
            at += 16;
            if (at + pathLen + inlineLen > size) break;

            const std::string_view path(reinterpret_cast<const char*>(data + at), pathLen);
            const uint8_t*         inlinePtr = data + at + pathLen;
            at += pathLen + inlineLen;

            if (!rect.w || !rect.h) continue;
            RecipeLayer layer;
            layer.kind  = kind;
            layer.blend = blend;
            layer.rect  = rect;
            if (inlineLen > 0) {
                layer.cacheKey = InlineLayerKey(inlinePtr, inlineLen);
                layer.inlineBlp.assign(inlinePtr, inlinePtr + inlineLen);
            } else if (!path.empty()) {
                layer.cacheKey = NormalizeLayerPath(path);
                layer.path.assign(path);
            } else {
                continue;
            }
            out.layers.push_back(std::move(layer));
        }
        return true;
    }

    uint32_t ChooseLayerMip(uint32_t texW, uint32_t texH, uint32_t mipCount, uint32_t wantW, uint32_t wantH) {
        uint32_t chosen = 0;
        for (uint32_t l = 1; l < mipCount; ++l) {
            const uint32_t lw = (std::max)(texW >> l, 1u);
            const uint32_t lh = (std::max)(texH >> l, 1u);
            if (lw < wantW || lh < wantH) break;
            chosen = l;
        }
        return chosen;
    }

    bool UseLinearFilter(uint32_t texW, uint32_t texH, uint32_t mip, uint32_t wantW, uint32_t wantH) {
        const uint32_t lw = (std::max)(texW >> mip, 1u);
        const uint32_t lh = (std::max)(texH >> mip, 1u);
        return lw <= wantW && lh <= wantH && (lw != wantW || lh != wantH);
    }

} // namespace wxl::vulkan::render::replay::skin
