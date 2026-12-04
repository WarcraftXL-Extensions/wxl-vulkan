// wxl-modern-scene's colour grading as a native program, "wxl-modern-scene/grade" (its shaders/native/grade.hlsl, built here by
// DXC with the flags of NativeShaders.cmake, as that extension's build does), run by the runner (replay/NativePasses.cpp) on
// a mosaic of known colours with its lookup tables as GX textures of the stream, against its CPU twin, post/ColorGrade.cpp
// of the same checkout (Grade(), the arithmetic its Direct3D 9 pass follows): every pixel at most 1/255 apart on a channel,
// no message of the validation layer.
//
// The mosaic: 128x128, cells of 4x4 pixels, each cleared to its colour under a viewport of its own (OnClear clears the
// viewport's rectangle), 1024 colours: the corners of the cube, values on and between the slices of a 32 table, then a
// fixed pseudo-random draw. The tables: made-up strips (N 32 and 16) whose every texel is worked out from a formula, and a
// retail one (WXL_HOST_GRADE_BLP, colorgrading_8riv_stormsongday.blp: 1024x32, B,G,R,A) read by ColorGrade's ParseBlp.
//
// A last case times the program on a 1920x1080 frame (GxReplayOptions::repeat) and only says it.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"

#include "post/ColorGrade.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
    namespace cap = wxl::host::capture;
    namespace grade = scene::post::grade;

    /// A strip of N slices whose texel (slice b, column r, row g) holds f(r, g, b) of [0, 1], as B,G,R,A bytes.
    template <class F>
    std::vector<uint8_t> MakeStrip(uint32_t n, F f) {
        std::vector<uint8_t> px(static_cast<size_t>(n) * n * n * 4);
        for (uint32_t g = 0; g < n; ++g)
            for (uint32_t b = 0; b < n; ++b)
                for (uint32_t r = 0; r < n; ++r) {
                    const grade::Rgb c = f(r / float(n - 1), g / float(n - 1), b / float(n - 1));
                    uint8_t*         p = &px[(static_cast<size_t>(g) * n * n + b * n + r) * 4];
                    auto             byte = [](float v) { return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
                    p[0] = byte(c.b), p[1] = byte(c.g), p[2] = byte(c.r), p[3] = 255;
                }
        return px;
    }

    struct Table {
        uint32_t             n = 0;
        std::vector<uint8_t> bgra;
        grade::Strip         Strip() const { return { n, bgra.data() }; }
    };

    struct GradeCase {
        const char*  what;
        const Table* a;
        float        wa;
        const Table* b;  // null: one table
        float        wb;
    };

    /// The mosaic's colours, cell by cell (row-major from the top-left), as 0xAARRGGBB.
    std::vector<uint32_t> MosaicColours(uint32_t cells) {
        std::vector<uint32_t> out;
        auto                  rgb = [](uint32_t r, uint32_t g, uint32_t b) { return 0xFF000000u | (r << 16) | (g << 8) | b; };
        for (uint32_t i = 0; i < 8; ++i) out.push_back(rgb(i & 1 ? 255 : 0, i & 2 ? 255 : 0, i & 4 ? 255 : 0));
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t on = (k * 255 + 15) / 31, between = std::min(255u, on + 4);
            out.push_back(rgb(on, on, on));
            out.push_back(rgb(between, on, 255 - on));
            out.push_back(rgb(255 - between, between, on));
        }
        uint32_t seed = 0x2468ACE1u;
        while (out.size() < cells) {
            seed = seed * 1664525u + 1013904223u;
            out.push_back(0xFF000000u | (seed >> 8));
        }
        out.resize(cells);
        return out;
    }

    void PutTexture(cap::Writer& w8, uint64_t id, const Table& t) {
        cap::TextureRecord tr{};
        tr.id         = id;
        tr.width      = t.n * t.n;
        tr.height     = t.n;
        tr.depth      = 1;
        tr.format     = 2;  // GxTex_Argb8888, as GradePass.cpp makes the tables (GxTexCreate)
        tr.dataFormat = 2;
        tr.flags      = 0x1u | (1u << 9);  // CGxTexFlags(GxTex_Linear, 0, 0, 0, 0, 0, 1)
        tr.levels     = 1;
        cap::TextureLevel tl{};
        tl.width  = tr.width;
        tl.height = tr.height;
        tl.pitch  = tr.width * 4;
        tl.format = 2;
        tl.size   = static_cast<uint32_t>(t.bgra.size());
        const size_t s = w8.Begin(cap::kChunkTexture);
        w8.PutRecord(tr);
        w8.PutRecord(tl);
        w8.Put(t.bgra.data(), t.bgra.size());
        w8.End(s);
    }

    /// The capture: the mosaic cleared (cells of kCell pixels), the tables, the pass, and the SHOT its CPU twin gives (with `shot`).
    std::vector<uint8_t> GradeCapture(uint32_t w, uint32_t h, uint32_t kCell, const GradeCase& c, bool shot) {
        cap::Writer     w8;
        cap::FileHeader hdr{};
        hdr.magic         = cap::kMagic;
        hdr.version       = cap::kVersion;
        hdr.headerSize    = sizeof(hdr);
        hdr.api           = 1;
        hdr.width         = w;
        hdr.height        = h;
        hdr.engineFrame   = 1;
        hdr.sessionFrames = 1;
        hdr.mirror        = 1;
        w8.PutRecord(hdr);

        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(h);
        state.window[3] = static_cast<float>(w);
        auto setIdent = [](cap::Matrix& m) {
            std::memset(&m, 0, sizeof(m));
            m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        };
        setIdent(state.projection);
        setIdent(state.projNative);
        setIdent(state.xforms[8]);
        setIdent(state.xforms[9]);
        setIdent(state.xforms[10]);
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState     rs[cap::kRenderStates]{};
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

        // Each cell under its own viewport (x from the left, y from the top: ViewportScissorRect takes 1 - yh as the top).
        const uint32_t        cols = w / kCell, rows = h / kCell;
        const std::vector<uint32_t> colours = MosaicColours(cols * rows);
        for (uint32_t cy = 0; cy < rows; ++cy)
            for (uint32_t cx = 0; cx < cols; ++cx) {
                state.viewport[0] = static_cast<float>(cx * kCell) / w;
                state.viewport[1] = static_cast<float>((cx + 1) * kCell) / w;
                state.viewport[2] = 1.0f - static_cast<float>((cy + 1) * kCell) / h;
                state.viewport[3] = 1.0f - static_cast<float>(cy * kCell) / h;
                w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
                const size_t s = w8.Begin(cap::kChunkClear);
                w8.Put32(1);  // colour only
                w8.Put32(colours[cy * cols + cx]);
                w8.End(s);
            }
        state.viewport[0] = state.viewport[2] = 0.0f;
        state.viewport[1] = state.viewport[3] = 1.0f;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        const uint64_t idA = 0x7A0001ull, idB = 0x7A0002ull;
        PutTexture(w8, idA, *c.a);
        if (c.b) PutTexture(w8, idB, *c.b);
        {
            // GradePass.cpp's NativeParams: N, weight A, weight B, 0 (GradeParams of grade.hlsl).
            const float          params[4] = { static_cast<float>(c.a->n), c.wa, c.b ? c.wb : 0.0f, 0.0f };
            cap::NativePassInput refs[2]   = { { cap::kNativeInputGxTexture, cap::kNativeSamplerLinearClamp, idA },
                                               { cap::kNativeInputGxTexture, cap::kNativeSamplerLinearClamp, idB } };
            cap::NativePassRecord record{};
            record.abi        = cap::kNativePassAbi;
            record.flags      = cap::kNativePassReadsScene;
            record.nameBytes  = static_cast<uint32_t>(std::strlen("wxl-modern-scene/grade"));
            record.paramBytes = sizeof(params);
            record.inputCount = c.b ? 2u : 1u;
            cap::WriteNativePass(w8, record, refs, params, "wxl-modern-scene/grade");
        }
        if (shot) {
            const grade::Strip    sa = c.a->Strip();
            const grade::Strip    sb = c.b ? c.b->Strip() : grade::Strip{};
            std::vector<uint32_t> px(static_cast<size_t>(w) * h);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const uint32_t  in = colours[(y / kCell) * cols + x / kCell];
                    const grade::Rgb rgb = { ((in >> 16) & 255) / 255.0f, ((in >> 8) & 255) / 255.0f, (in & 255) / 255.0f };
                    const grade::Rgb o   = grade::Grade(&sa, c.wa, c.b ? &sb : nullptr, c.wb, 1.0f, rgb);
                    auto             byte = [](float v) { return static_cast<uint32_t>(std::lround(v * 255.0f)); };
                    px[static_cast<size_t>(y) * w + x] = 0xFF000000u | (byte(o.r) << 16) | (byte(o.g) << 8) | byte(o.b);
                }
            const size_t s = w8.Begin(cap::kChunkShot);
            w8.Put32(w);
            w8.Put32(h);
            w8.Put(px.data(), px.size() * 4);
            w8.End(s);
        }
        {
            cap::EndRecord er{};
            er.clears = cols * rows;
            const size_t s = w8.Begin(cap::kChunkEnd);
            w8.PutRecord(er);
            w8.End(s);
        }
        return w8.Bytes();
    }

    bool WriteFile(const std::string& path, const std::vector<uint8_t>& bytes) {
        FILE* f = nullptr;
        if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return false;
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        return ok;
    }

    /// A retail strip read by ColorGrade's own BLP reader, B,G,R,A only (empty when the file is absent or another kind).
    Table RetailTable(const char* path) {
        Table         t;
        std::ifstream in(path, std::ios::binary);
        if (!in) return t;
        const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        grade::Blp                 blp;
        if (!grade::ParseBlp(file.data(), file.size(), blp) || blp.dxt1) return t;
        t.n = blp.height;
        t.bgra.assign(blp.data, blp.data + blp.bytes);
        return t;
    }
}

TEST_CASE("native passes: wxl-modern-scene/grade gives its CPU twin's pixels (post/ColorGrade.cpp)")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_grade_gpu_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // A warm, contrasted grade and a cool, desaturated one (made up: every texel from its formula).
    Table warm{ 32, MakeStrip(32, [](float r, float g, float b) {
                    const float l = 0.3f * r + 0.59f * g + 0.11f * b;
                    return grade::Rgb{ std::pow(r, 0.8f) * 0.92f + 0.08f * b, g * g * (3.0f - 2.0f * g), 0.15f + 0.7f * b * (0.6f + 0.4f * l) };
                }) };
    Table cool{ 32, MakeStrip(32, [](float r, float g, float b) {
                    const float l = 0.3f * r + 0.59f * g + 0.11f * b;
                    return grade::Rgb{ 0.6f * l + 0.25f * r, 0.5f * l + 0.45f * g, 0.2f + 0.8f * std::sqrt(b) };
                }) };
    Table small{ 16, MakeStrip(16, [](float r, float g, float b) { return grade::Rgb{ 1.0f - r * 0.5f, std::sqrt(g), b * b }; }) };
    Table retail = RetailTable(WXL_HOST_GRADE_BLP);

    std::vector<GradeCase> cases = {
        { "warm (N 32) at 1", &warm, 1.0f, nullptr, 0.0f },
        { "warm 0.65 giving way to cool 0.35 (a fade)", &warm, 0.65f, &cool, 0.35f },
        { "N 16 at 0.5", &small, 0.5f, nullptr, 0.0f },
    };
    if (retail.n == 32) cases.push_back({ "retail colorgrading_8riv_stormsongday.blp at 1", &retail, 1.0f, nullptr, 0.0f });
    else MESSAGE("WXL_HOST_GRADE_BLP absent or not a B,G,R,A strip: the retail table is not tried (", WXL_HOST_GRADE_BLP, ")");

    int index = 0;
    for (const GradeCase& c : cases) {
        const std::string path = (dir / ("grade" + std::to_string(index++) + ".gxcap")).string();
        REQUIRE(WriteFile(path, GradeCapture(128, 128, 4, c, true)));

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO(std::string(c.what), ": ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePasses == 1);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.hasReference);
        MESSAGE(std::string(c.what), ": ", rep.diffPixels, " pixels more than 2/255 apart, at most ", rep.maxChannelDiff, " on a channel");
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }

    // The cost on a frame of the game's size: the fade (two tables), 30 steady frames.
    {
        const std::string path = (dir / "grade-1080.gxcap").string();
        REQUIRE(WriteFile(path, GradeCapture(1920, 1080, 40, cases[1], false)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = false;
        opt.repeat           = 30;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE(rep.ok);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        MESSAGE("1920x1080, two tables:", notes);
    }
    std::filesystem::remove_all(dir, ec);
}
