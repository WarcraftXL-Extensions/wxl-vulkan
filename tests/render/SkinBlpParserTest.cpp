// Unit tests for SKN1 binary recipe parsing and BLP2 GPU upload preparation (raw BC1/BC2/BC3, BGRA8, palette).

#include <doctest/doctest.h>

#include "replay/SkinBlpParser.hpp"

#include <cstring>
#include <vector>

using namespace wxl::vulkan::render::replay::skin;

namespace {
    void Put16(std::vector<uint8_t>& buf, size_t at, uint16_t v) { std::memcpy(buf.data() + at, &v, 2); }
    void Put32(std::vector<uint8_t>& buf, size_t at, uint32_t v) { std::memcpy(buf.data() + at, &v, 4); }

    std::vector<uint8_t> MakeBlp2(uint8_t encoding, uint8_t alpha, uint8_t preferred, uint32_t w, uint32_t h,
                                  const std::vector<std::vector<uint8_t>>& mips, const uint8_t* palette = nullptr) {
        const size_t headerSize = (encoding == 1) ? (0x94 + 0x400) : 0x94;
        std::vector<uint8_t> out(headerSize, 0);
        Put32(out, 0x00, 0x32504C42u); // 'BLP2'
        Put32(out, 0x04, 1u);
        out[0x08] = encoding;
        out[0x09] = alpha;
        out[0x0A] = preferred;
        out[0x0B] = mips.size() > 1 ? 1u : 0u;
        Put32(out, 0x0C, w);
        Put32(out, 0x10, h);
        if (encoding == 1 && palette) {
            std::memcpy(out.data() + 0x94, palette, 0x400);
        }
        for (size_t l = 0; l < mips.size() && l < 16; ++l) {
            const uint32_t off = static_cast<uint32_t>(out.size());
            const uint32_t len = static_cast<uint32_t>(mips[l].size());
            Put32(out, 0x14 + 4 * l, off);
            Put32(out, 0x54 + 4 * l, len);
            out.insert(out.end(), mips[l].begin(), mips[l].end());
        }
        return out;
    }
} // namespace

TEST_CASE("SkinBlpParser: parses SKN1 recipe with path and inline layers") {
    std::vector<uint8_t> rec(12, 0);
    Put32(rec, 0, wxl::m2::skinsheet::kRecipeMagic);
    Put16(rec, 4, 2048);
    Put16(rec, 6, 1024);
    Put16(rec, 8, 2);
    Put16(rec, 10, 1);

    const std::string path = "Character/Human/Male/HumanMaleSkin00_08_HD.blp";
    size_t            at   = rec.size();
    rec.resize(at + 16 + path.size(), 0);
    rec[at + 0] = 0; // recipe
    rec[at + 1] = 4; // overlay
    Put16(rec, at + 2, 0);
    Put16(rec, at + 4, 0);
    Put16(rec, at + 6, 2048);
    Put16(rec, at + 8, 1024);
    Put16(rec, at + 10, static_cast<uint16_t>(path.size()));
    Put32(rec, at + 12, 0);
    std::memcpy(rec.data() + at + 16, path.data(), path.size());

    const uint8_t inlinePayload[4] = { 1, 2, 3, 4 };
    at = rec.size();
    rec.resize(at + 16 + sizeof(inlinePayload), 0);
    rec[at + 0] = 1; // armour
    rec[at + 1] = 0;
    Put16(rec, at + 2, 128);
    Put16(rec, at + 4, 256);
    Put16(rec, at + 6, 512);
    Put16(rec, at + 8, 512);
    Put16(rec, at + 10, 0);
    Put32(rec, at + 12, sizeof(inlinePayload));
    std::memcpy(rec.data() + at + 16, inlinePayload, sizeof(inlinePayload));

    ParsedRecipe parsed;
    REQUIRE(ParseSkinRecipe(rec.data(), rec.size(), parsed));
    CHECK(parsed.width == 2048);
    CHECK(parsed.height == 1024);
    CHECK(parsed.retailOverlay);
    REQUIRE(parsed.layers.size() == 2);
    CHECK(parsed.layers[0].kind == 0);
    CHECK(parsed.layers[0].blend == 4);
    CHECK(parsed.layers[0].cacheKey == "character\\human\\male\\humanmaleskin00_08_hd.blp");
    CHECK(parsed.layers[1].kind == 1);
    CHECK(parsed.layers[1].rect.x == 128);
    CHECK(parsed.layers[1].inlineBlp.size() == 4);
    CHECK(parsed.layers[1].cacheKey.starts_with('#'));
}

TEST_CASE("SkinBlpParser: prepares raw BC1/BC2/BC3 without CPU decompression") {
    // 8x8 DXT1 opaque (2x2 blocks = 32 B) + 4x4 mip 1 (1x1 block = 8 B)
    std::vector<uint8_t> mip0(32, 0xAB);
    std::vector<uint8_t> mip1(8, 0xCD);
    const auto           dxt1Opaque = MakeBlp2(2, 0, 0, 8, 8, { mip0, mip1 });
    PreparedBlp          prep;
    REQUIRE(PrepareBlpForGpu(dxt1Opaque.data(), dxt1Opaque.size(), prep));
    CHECK(prep.format == VK_FORMAT_BC1_RGB_UNORM_BLOCK);
    CHECK(prep.forceOpaque);
    REQUIRE(prep.mips.size() == 2);
    CHECK(prep.mips[0].size == 32);
    CHECK(prep.mips[1].size == 8);
    CHECK(prep.data.size() == 40);
    CHECK(prep.data[0] == 0xAB);
    CHECK(prep.data[32] == 0xCD);

    // DXT1 1-bit alpha -> BC1_RGBA
    const auto dxt1Alpha = MakeBlp2(2, 1, 0, 8, 8, { mip0 });
    REQUIRE(PrepareBlpForGpu(dxt1Alpha.data(), dxt1Alpha.size(), prep));
    CHECK(prep.format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
    CHECK_FALSE(prep.forceOpaque);

    // DXT5 -> BC3 (16 bytes/block -> 64 B for 8x8)
    std::vector<uint8_t> dxt5Mip(64, 0x55);
    const auto           dxt5 = MakeBlp2(2, 8, 7, 8, 8, { dxt5Mip });
    REQUIRE(PrepareBlpForGpu(dxt5.data(), dxt5.size(), prep));
    CHECK(prep.format == VK_FORMAT_BC3_UNORM_BLOCK);
    CHECK(prep.data.size() == 64);
}

TEST_CASE("SkinBlpParser: unpacks palette BLP2 with 8-bit alpha to BGRA8") {
    uint8_t pal[0x400] = {};
    pal[4 * 1 + 0]     = 0x11; // B
    pal[4 * 1 + 1]     = 0x22; // G
    pal[4 * 1 + 2]     = 0x33; // R
    std::vector<uint8_t> mip = { 1, 1, 1, 1, 0x80, 0xFF, 0x00, 0x40 }; // 2x2 indices + 2x2 alpha
    const auto           blp = MakeBlp2(1, 8, 0, 2, 2, { mip }, pal);
    PreparedBlp          prep;
    REQUIRE(PrepareBlpForGpu(blp.data(), blp.size(), prep));
    CHECK(prep.format == VK_FORMAT_B8G8R8A8_UNORM);
    CHECK_FALSE(prep.forceOpaque);
    REQUIRE(prep.data.size() == 16);
    CHECK(prep.data[0] == 0x11);
    CHECK(prep.data[1] == 0x22);
    CHECK(prep.data[2] == 0x33);
    CHECK(prep.data[3] == 0x80);
    CHECK(prep.data[7] == 0xFF);
    CHECK(prep.data[11] == 0x00);
    CHECK(prep.data[15] == 0x40);
}

TEST_CASE("SkinBlpParser: mip selection and filter decision match CPU Sampler") {
    // 1024x512 texture with 4 mips -> target 512x256 picks mip 1 (exact match, point)
    CHECK(ChooseLayerMip(1024, 512, 4, 512, 256) == 1);
    CHECK_FALSE(UseLinearFilter(1024, 512, 1, 512, 256));

    // 256x128 armour stretched onto 1024x512 -> mip 0, linear magnification
    CHECK(ChooseLayerMip(256, 128, 4, 1024, 512) == 0);
    CHECK(UseLinearFilter(256, 128, 0, 1024, 512));

    // 1024x512 with 1 mip downscaled to 512x256 -> mip 0, point minification
    CHECK(ChooseLayerMip(1024, 512, 1, 512, 256) == 0);
    CHECK_FALSE(UseLinearFilter(1024, 512, 0, 512, 256));
}
