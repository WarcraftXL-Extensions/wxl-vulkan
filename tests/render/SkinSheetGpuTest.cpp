// End-to-end GPU test for the 64-bit Vulkan skin-sheet compositor (PsSkinCompose + BC1/BGRA8/Palette upload +
// mip blit) under the Vulkan validation layer: composes an SKN1 recipe with multiple blend modes, draws it onto
// the backbuffer, and checks pixel-exact agreement against the reference image with zero validation messages.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace cap = wxl::host::capture;

namespace {
    void Put16(std::vector<uint8_t>& buf, size_t at, uint16_t v) { std::memcpy(buf.data() + at, &v, 2); }
    void Put32(std::vector<uint8_t>& buf, size_t at, uint32_t v) { std::memcpy(buf.data() + at, &v, 4); }

    std::vector<uint8_t> MakeBlp2(uint8_t encoding, uint8_t alpha, uint8_t preferred, uint32_t w, uint32_t h,
                                  const std::vector<uint8_t>& mip0, const uint8_t* palette = nullptr) {
        const size_t         headerSize = (encoding == 1) ? (0x94 + 0x400) : 0x94;
        std::vector<uint8_t> out(headerSize, 0);
        Put32(out, 0x00, 0x32504C42u); // 'BLP2'
        Put32(out, 0x04, 1u);
        out[0x08] = encoding;
        out[0x09] = alpha;
        out[0x0A] = preferred;
        out[0x0B] = 0u;
        Put32(out, 0x0C, w);
        Put32(out, 0x10, h);
        if (encoding == 1 && palette) std::memcpy(out.data() + 0x94, palette, 0x400);
        Put32(out, 0x14, static_cast<uint32_t>(out.size()));
        Put32(out, 0x54, static_cast<uint32_t>(mip0.size()));
        out.insert(out.end(), mip0.begin(), mip0.end());
        return out;
    }

    void AppendInlineLayer(std::vector<uint8_t>& rec, uint8_t kind, uint8_t blend, uint16_t x, uint16_t y, uint16_t w,
                           uint16_t h, const std::vector<uint8_t>& blp) {
        const size_t at = rec.size();
        rec.resize(at + 16 + blp.size(), 0);
        rec[at + 0] = kind;
        rec[at + 1] = blend;
        Put16(rec, at + 2, x);
        Put16(rec, at + 4, y);
        Put16(rec, at + 6, w);
        Put16(rec, at + 8, h);
        Put16(rec, at + 10, 0);
        Put32(rec, at + 12, static_cast<uint32_t>(blp.size()));
        std::memcpy(rec.data() + at + 16, blp.data(), blp.size());
    }
} // namespace

TEST_CASE("SkinSheetGpu: SKN1 GPU composition matches expected colors with 0 Vulkan validation errors") {
    constexpr uint32_t kW = 64, kH = 64;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_skin_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "skin.gxcap").string();

    // Layer 0 (full 64x64, BGRA8 opaque): R=80, G=120, B=200, A=255
    std::vector<uint8_t> basePx(4 * 4 * 4);
    for (size_t i = 0; i < 16; ++i) {
        basePx[i * 4 + 0] = 200; // B
        basePx[i * 4 + 1] = 120; // G
        basePx[i * 4 + 2] = 80;  // R
        basePx[i * 4 + 3] = 255; // A
    }
    const auto baseBlp = MakeBlp2(3, 8, 0, 4, 4, basePx);

    // Layer 1 (left half 0..32 x 0..64, BC1/DXT1 opaque): pure green (RGB565 = 0x07E0 -> R=0, G=255, B=0)
    std::vector<uint8_t> dxt1Block = { 0xE0, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    const auto           bc1Blp    = MakeBlp2(2, 0, 0, 4, 4, dxt1Block);

    // Layer 2 (top-right 32..64 x 0..32, BGRA8 alpha=128): pure red (255, 0, 0, 128) -> Alpha blend over base
    std::vector<uint8_t> redPx(4 * 4 * 4);
    for (size_t i = 0; i < 16; ++i) {
        redPx[i * 4 + 0] = 0;
        redPx[i * 4 + 1] = 0;
        redPx[i * 4 + 2] = 255;
        redPx[i * 4 + 3] = 128;
    }
    const auto redBlp = MakeBlp2(3, 8, 0, 4, 4, redPx);

    // Layer 3 (bottom-right 32..64 x 32..64, Palette 8-bit alpha=128): armour layer yellow (255, 255, 0, 128)
    uint8_t pal[0x400] = {};
    pal[4 * 1 + 0]     = 0;   // B
    pal[4 * 1 + 1]     = 255; // G
    pal[4 * 1 + 2]     = 255; // R
    std::vector<uint8_t> palMip(16 + 16);
    for (size_t i = 0; i < 16; ++i) {
        palMip[i]      = 1;
        palMip[16 + i] = 128;
    }
    const auto armourBlp = MakeBlp2(1, 8, 0, 4, 4, palMip, pal);

    // Build SKN1 recipe
    std::vector<uint8_t> recipe(12, 0);
    Put32(recipe, 0, 0x534B4E31u);
    Put16(recipe, 4, kW);
    Put16(recipe, 6, kH);
    Put16(recipe, 8, 4);
    Put16(recipe, 10, 1);
    AppendInlineLayer(recipe, 0, 0, 0, 0, kW, kH, baseBlp);
    AppendInlineLayer(recipe, 0, 0, 0, 0, 32, kH, bc1Blp);
    AppendInlineLayer(recipe, 0, 1, 32, 0, 32, 32, redBlp);
    AppendInlineLayer(recipe, 1, 0, 32, 32, 32, 32, armourBlp);

    cap::Writer w;
    cap::FileHeader hdr{};
    hdr.magic         = cap::kMagic;
    hdr.version       = cap::kVersion;
    hdr.headerSize    = sizeof(hdr);
    hdr.api           = 1;
    hdr.width         = kW;
    hdr.height        = kH;
    hdr.engineFrame   = 1;
    hdr.sessionFrames = 1;
    hdr.mirror        = 1;
    w.PutRecord(hdr);

    // Upload SKN1 texture id 1
    {
        cap::TextureRecord tr{};
        tr.id         = 1;
        tr.target     = 0;
        tr.width      = kW;
        tr.height     = kH;
        tr.format     = 2;
        tr.dataFormat = 2;
        tr.flags      = 0;
        tr.levels     = 1;
        cap::TextureLevel lh{};
        lh.mip    = 0;
        lh.face   = 0;
        lh.width  = kW;
        lh.height = kH;
        lh.format = 0x534B4E31u;
        lh.pitch  = static_cast<uint32_t>(recipe.size());
        lh.size   = static_cast<uint32_t>(recipe.size());
        size_t s  = w.Begin(cap::kChunkTexture);
        w.PutRecord(tr);
        w.PutRecord(lh);
        w.Put(recipe.data(), recipe.size());
        w.End(s);
    }

    // Fullscreen quad sampling texture 1 via fixed-function pipeline
    struct Vertex {
        float    x, y, z;
        uint32_t color;
        float    u, v;
    };
    const Vertex verts[6] = {
        { -1.0f,  1.0f, 0.5f, 0xFFFFFFFFu, 0.0f, 0.0f },
        {  1.0f,  1.0f, 0.5f, 0xFFFFFFFFu, 1.0f, 0.0f },
        {  1.0f, -1.0f, 0.5f, 0xFFFFFFFFu, 1.0f, 1.0f },
        { -1.0f,  1.0f, 0.5f, 0xFFFFFFFFu, 0.0f, 0.0f },
        {  1.0f, -1.0f, 0.5f, 0xFFFFFFFFu, 1.0f, 1.0f },
        { -1.0f, -1.0f, 0.5f, 0xFFFFFFFFu, 0.0f, 1.0f },
    };
    constexpr uint64_t poolId = 0x1000ull, bufId = 0x2000ull;
    {
        cap::PoolRecord pr{ poolId, 0, 0, sizeof(verts), 0 };
        size_t          s = w.Begin(cap::kChunkPool);
        w.PutRecord(pr);
        w.End(s);
    }
    {
        cap::DataRecord dr{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t          s = w.Begin(cap::kChunkData);
        w.PutRecord(dr);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord br{ bufId, poolId, sizeof(Vertex), 6, sizeof(verts), 0 };
        size_t            s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(br);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[0] = 0.0f;
    state.viewport[1] = 1.0f;
    state.viewport[2] = 0.0f;
    state.viewport[3] = 1.0f;
    state.viewport[4] = 0.0f;
    state.viewport[5] = 1.0f;
    state.window[2]   = static_cast<float>(kH);
    state.window[3]   = static_cast<float>(kW);
    auto setIdent     = [](cap::Matrix& m) {
        std::memset(&m, 0, sizeof(m));
        m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    };
    setIdent(state.projection);
    setIdent(state.projNative);
    setIdent(state.xforms[8]);
    setIdent(state.xforms[9]);
    setIdent(state.xforms[10]);
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x1u | 0x10u | 0x40u; // Pos | Color0 | TexCoord0
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = bufId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
    state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
    state.attribs[6]       = { 6, 3, 16, sizeof(verts), bufId }; // TexCoord0 FLOAT2
    std::vector<uint8_t> lastState;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu; // ColorWrite RGBA
    rs[85].words[0] = 1u;   // ColorMaterial
    rs[21].object   = 1u;   // Texture0 = texture id 1
    rs[37].words[0] = 0u;   // ColorOp0 = Modulate
    rs[45].words[0] = 0u;   // AlphaOp0 = Modulate
    std::vector<uint8_t> lastRs;
    w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

    {
        size_t s = w.Begin(cap::kChunkClear);
        w.Put32(3);
        w.Put32(0xFF000000u);
        w.End(s);
    }
    {
        cap::DrawRecord dr{ 3, 0, 6, 0, 2, 0 };
        size_t          s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    }

    // Reference BGRA image (0xAARRGGBB)
    std::vector<uint32_t> shot(kW * kH, 0xFF000000u);
    auto                  lerp8 = [](uint32_t d, uint32_t s, uint32_t a) -> uint32_t { return (s * a + d * (255u - a) + 127u) / 255u; };
    const uint32_t        colGreen  = 0xFF00FF00u;
    const uint32_t        colRedTop = (0xFFu << 24) | (lerp8(80, 255, 128) << 16) | (lerp8(120, 0, 128) << 8) | lerp8(200, 0, 128);
    const uint32_t        colArmour = (0xFFu << 24) | (lerp8(80, 255, 128) << 16) | (lerp8(120, 255, 128) << 8) | lerp8(200, 0, 128);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            if (x < 32) shot[y * kW + x] = colGreen;
            else if (y < 32) shot[y * kW + x] = colRedTop;
            else shot[y * kW + x] = colArmour;
        }
    }
    {
        size_t s = w.Begin(cap::kChunkShot);
        w.Put32(kW);
        w.Put32(kH);
        w.Put(shot.data(), shot.size() * 4);
        w.End(s);
    }
    {
        cap::EndRecord er{};
        er.draws  = 1;
        er.clears = 1;
        size_t s  = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath     = capPath;
    opt.validation      = true;
    opt.halfPixelOffset = false;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
    std::filesystem::remove_all(dir, ec);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        MESSAGE("No Vulkan 1.3 GPU on this machine");
        return;
    }
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.texturesUploaded == 1);
    REQUIRE(rep.hasReference);
    MESSAGE("SkinSheetGpu: diffPixels=", rep.diffPixels, ", maxChannelDiff=", rep.maxChannelDiff);
    CHECK(rep.maxChannelDiff <= 1);
    CHECK(rep.diffPixels == 0);
}
