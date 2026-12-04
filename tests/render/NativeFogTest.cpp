// wxl-modern-adt's retail height fog as a native program, "wxl-modern-adt/fog" (its shaders/native/fog.hlsl, which includes
// its shaders/RetailFog.hlsli, built here by DXC with the flags of NativeShaders.cmake, as that extension's build does), run
// by the runner (replay/NativePasses.cpp) over the window's depth (kNativePassReadsDepth) and blended by its alpha
// (kNativePassBlend), against its CPU twin: the record made by wxl-modern-scene's src/fog/RetailFogModel.cpp (the fog the
// scene publishes in wxl.scene.fog, held by its tests to numbers worked out by hand), the fog style applied by its
// src/fog/FogStyles.cpp, then shaded by wxl-modern-adt's src/fog/RetailFogPixel.hpp (the pixel's position from the depth,
// the blend, held by that extension's tests to its Direct3D 9 program).
//
// The scene: 128x128, cells of 4x4 pixels, each cleared to a colour of its own and given a depth of its own by a draw that
// writes no colour (a full-cell quad at z 0 under a viewport whose depth range is that cell's depth: the depth written is
// exactly the viewport's minimum, a value k / (2^24 - 1) that a D24 and a D32 buffer both hold as it is); one cell in
// seven left at the cleared depth (the sky). The camera: a game-like projection (near 0.2, far 1000 yards, 50 degrees), the
// view turned and pitched, the light rows of retail lightdata.db2 (the case's comment says which).
//
// A last case times the program on a 1920x1080 frame (GxReplayOptions::repeat) and only says it.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"

#include "RetailFogPixel.hpp"
#include "fog/FogStyles.hpp"
#include "fog/RetailFogModel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {
    namespace cap = wxl::host::capture;
    namespace fog = wxl_modern_adt::fog;
    namespace model = scene::fog;
    static_assert(sizeof(fog::FogRecord::f) == sizeof(model::FogRecord::f), "the scene's record is the one the pixel reads");

    WXL_LightRgb Rgb(uint32_t c) { return { ((c >> 16) & 0xFF) / 255.0f, ((c >> 8) & 0xFF) / 255.0f, (c & 0xFF) / 255.0f }; }

    /// LightData of LightParams 6412 (map 2706's global light) at Time 0 (wxl-modern-adt's tests/RetailFogTest.cpp Row6412).
    WXL_LightState Row6412() {
        WXL_LightState s{};
        s.valid            = 1;
        s.lightId          = 13346;
        s.paramsId         = 6412;
        s.fogDensity       = 5.0f;
        s.fogHeightScaler  = 0.0012f;
        s.fogHeightDensity = 1.0f;
        s.sunFogAngle      = 1.0f;
        s.sunFogStrength   = 1.0f;
        s.endFogColorDistance = 500.0f;
        const float h[4]   = { 0.00125f, 0.61455f, 0.20615f, 0.18884f };
        std::memcpy(s.fogHeightCoefficients, h, sizeof h);
        s.skyFog            = Rgb(0x183069);
        s.endFogColor       = Rgb(0x131D35);
        s.fogHeightColor    = Rgb(0x12192A);
        s.endFogHeightColor = Rgb(0x0D3C79);
        return s;
    }

    /// A row whose FogHeightCoefficients are all 0 (read as the line, RetailFogLinearHeightCurve), with a sun fog: the shape
    /// of Floodgate's global set 6582 (FogDensity 8, FogHeight 360, FogHeightScaler 0.005, FogHeightDensity 3), its sun fog
    /// made up (6582 has none) so the program's sun branch is drawn too.
    WXL_LightState RowLinearSun() {
        WXL_LightState s{};
        s.valid            = 1;
        s.paramsId         = 6582;
        s.fogDensity       = 8.0f;
        s.fogHeight        = 360.0f;
        s.fogHeightScaler  = 0.005f;
        s.fogHeightDensity = 3.0f;
        s.mainFogStartDist = 12.0f;
        s.sunFogAngle      = 0.6f;
        s.sunFogStrength   = 0.8f;
        s.sunFogColor      = Rgb(0xF0C080);
        s.skyFog           = Rgb(0x8AA0B8);
        s.fogHeightColor   = Rgb(0x607088);
        return s;
    }

    struct FogCase {
        const char*          what;
        WXL_LightState       light;
        float                cameraZ;
        float                yaw, pitch;   // radians: the view's turn about up, its tilt up
        bool                 viewEnd;      // the view's end ramp (RetailViewDistance) and the sky's cover near the horizon
        bool                 styled;       // the README's example style applied
        fog::FogRecord       record;
        fog::PixelFrame      frame;
    };

    constexpr float kNear = 0.2f, kFar = 1000.0f;

    void Prepare(FogCase& c, uint32_t w, uint32_t h) {
        model::FogScene env;
        env.cameraZ  = c.cameraZ;
        env.farClip  = kFar;
        env.sunDir[0] = 0.5f, env.sunDir[1] = 0.0f, env.sunDir[2] = 0.8660254f;
        if (c.viewEnd) {
            env.viewStart = 300.0f, env.viewEnd = 600.0f;
            env.viewColour[0] = 0.52f, env.viewColour[1] = 0.6f, env.viewColour[2] = 0.86f;
        }
        WXL_LightState light = c.light;
        if (c.styled) {
            model::styles::Style s;
            s.density = 1.5f, s.heightDensity = 2.5f, s.height = 25.0f, s.heightScaler = 0.5f;
            s.colour[0] = 0.78f, s.colour[1] = 0.74f, s.colour[2] = 0.96f, s.colourMix = 0.4f;
            s.heightColour[0] = 0.9f, s.heightColour[1] = 0.86f, s.heightColour[2] = 1.0f, s.heightColourMix = 0.5f;
            model::styles::Apply(s, light);
        }
        const model::FogRecord made = model::RecordOf(light, env);
        std::memcpy(c.record.f, made.f, sizeof c.record.f);
        // The client's projection (CGxDevice::m_projNative, Direct3D's: z' = far / (far - near) - near far / (far - near) / z).
        const float yScale = 1.0f / std::tan(0.5f * 0.8726646f);
        c.frame.depthRange[0] = 0.0f, c.frame.depthRange[1] = 1.0f;
        c.frame.depthRange[2] = -kNear * kFar / (kFar - kNear);
        c.frame.depthRange[3] = kFar / (kFar - kNear);
        c.frame.lens[0] = yScale * static_cast<float>(h) / static_cast<float>(w);
        c.frame.lens[1] = yScale;
        // View axes (x right, y up, z ahead) in world axes: ahead along (cos yaw, sin yaw) pitched up, up mostly z.
        const float cy = std::cos(c.yaw), sy = std::sin(c.yaw), cp = std::cos(c.pitch), sp = std::sin(c.pitch);
        const float ahead[3] = { cy * cp, sy * cp, sp };
        const float right[3] = { sy, -cy, 0.0f };
        const float up[3]    = { -cy * sp, -sy * sp, cp };
        for (int i = 0; i < 3; ++i) {
            c.frame.toWorld[0][i] = right[i];
            c.frame.toWorld[1][i] = up[i];
            c.frame.toWorld[2][i] = ahead[i];
        }
        if (c.viewEnd) c.frame.sky[0] = 1.0f;
        c.frame.sky[2] = 0.1392f, c.frame.sky[3] = 0.4226f;
    }

    struct Cell {
        uint32_t colour;  // 0xAARRGGBB
        float    raw;     // the depth buffer's value (1: the sky)
    };

    std::vector<Cell> Cells(const FogCase& c, uint32_t count) {
        std::vector<Cell> out;
        uint32_t          seed = 0x13579BDFu;
        for (uint32_t i = 0; i < count; ++i) {
            seed = seed * 1664525u + 1013904223u;
            Cell cell;
            cell.colour = 0xFF000000u | (seed >> 8);
            if (i % 7 == 3) {
                cell.raw = 1.0f;
            } else {
                // Distances from 1 to 2000 yards, more of them near (where the fog's curve turns).
                const float t = static_cast<float>((i * 37u) % count) / static_cast<float>(count);
                const float z = 1.0f + 1999.0f * t * t;
                const double d = std::clamp(static_cast<double>(c.frame.depthRange[3]) + c.frame.depthRange[2] / z, 0.0, 1.0);
                const double k = std::floor(d * 16777215.0 + 0.5);
                cell.raw = static_cast<float>(std::min(k, 16777214.0) / 16777215.0);
            }
            out.push_back(cell);
        }
        return out;
    }

    /// How many pixels the twin moves by more than 2/255 (the pass is not a test of nothing), in the last shot made.
    uint32_t g_moved = 0;

    std::vector<uint8_t> FogCapture(uint32_t w, uint32_t h, uint32_t kCell, const FogCase& c, bool shot) {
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

        struct Vertex {
            float    x, y, z;
            uint32_t color;
        };
        // A quad over the whole viewport at z 0: the depth written is the viewport's minimum.
        const Vertex verts[6] = {
            { -1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
            { -1.0f, -1.0f, 0.0f, 0xFFFFFFFFu }, { 1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },  { -1.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
        };
        const uint64_t poolId = 0x1000ull, bufId = 0x2000ull;
        {
            cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkPool);
            w8.PutRecord(p);
            w8.End(s);
        }
        {
            cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
            size_t s = w8.Begin(cap::kChunkData);
            w8.PutRecord(d);
            w8.Put(verts, sizeof(verts));
            w8.End(s);
        }
        {
            cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 6, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkBuffer);
            w8.PutRecord(b);
            w8.End(s);
        }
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
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);  // depth test, depth write, colour write, fill
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u;  // depth test, LESS_OR_EQUAL (14 = 0)
        rs[15].words[0] = 1u;  // depth write
        rs[16].words[0] = 0u;  // no colour written: the draws write the depth only
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);  // colour and depth (1)
            w8.Put32(0xFF000000u);
            w8.End(s);
        }

        const uint32_t          cols = w / kCell, rows = h / kCell;
        const std::vector<Cell> cells = Cells(c, cols * rows);
        uint32_t                draws = 0;
        for (uint32_t cy = 0; cy < rows; ++cy)
            for (uint32_t cx = 0; cx < cols; ++cx) {
                const Cell& cell  = cells[cy * cols + cx];
                state.viewport[0] = static_cast<float>(cx * kCell) / w;
                state.viewport[1] = static_cast<float>((cx + 1) * kCell) / w;
                state.viewport[2] = 1.0f - static_cast<float>((cy + 1) * kCell) / h;
                state.viewport[3] = 1.0f - static_cast<float>(cy * kCell) / h;
                state.viewport[4] = state.viewport[5] = cell.raw < 1.0f ? cell.raw : 1.0f;
                w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
                {
                    const size_t s = w8.Begin(cap::kChunkClear);
                    w8.Put32(1);  // colour only
                    w8.Put32(cell.colour);
                    w8.End(s);
                }
                if (cell.raw < 1.0f) {
                    cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
                    const size_t    s = w8.Begin(cap::kChunkDraw);
                    w8.PutRecord(dr);
                    w8.End(s);
                    ++draws;
                }
            }
        state.viewport[0] = state.viewport[2] = state.viewport[4] = 0.0f;
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        {
            const fog::FogParams  params = fog::MakeFogParams(c.record, c.frame);
            cap::NativePassRecord record{};
            record.abi        = cap::kNativePassAbi;
            record.flags      = cap::kNativePassReadsDepth | cap::kNativePassBlend;
            record.nameBytes  = static_cast<uint32_t>(std::strlen("wxl-modern-adt/fog"));
            record.paramBytes = sizeof(params);
            cap::WriteNativePass(w8, record, nullptr, &params, "wxl-modern-adt/fog");
        }
        if (shot) {
            g_moved = 0;
            std::vector<uint32_t> px(static_cast<size_t>(w) * h);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const Cell&    cell = cells[(y / kCell) * cols + x / kCell];
                    const uint32_t in   = cell.colour;
                    const float    target[3] = { ((in >> 16) & 255) / 255.0f, ((in >> 8) & 255) / 255.0f, (in & 255) / 255.0f };
                    float          out[3]    = { target[0], target[1], target[2] };
                    fog::ShadePixel(c.record, c.frame, (x + 0.5f) / w, (y + 0.5f) / h, cell.raw, target, out);
                    auto byte = [](float v) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
                    px[static_cast<size_t>(y) * w + x] = 0xFF000000u | (byte(out[0]) << 16) | (byte(out[1]) << 8) | byte(out[2]);
                    float moved = 0.0f;
                    for (int i = 0; i < 3; ++i) moved = std::max(moved, std::fabs(out[i] - target[i]));
                    g_moved += moved > 2.0f / 255.0f ? 1u : 0u;
                }
            const size_t s = w8.Begin(cap::kChunkShot);
            w8.Put32(w);
            w8.Put32(h);
            w8.Put(px.data(), px.size() * 4);
            w8.End(s);
        }
        {
            cap::EndRecord er{};
            er.draws  = draws;
            er.clears = cols * rows + 1;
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
}

TEST_CASE("native passes: wxl-modern-adt/fog gives its CPU twin's pixels (fog/RetailFogModel.cpp, fog/RetailFogPixel.hpp)")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_fog_gpu_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    std::vector<FogCase> cases = {
        { "Terremine's global set 6412 at midnight, camera 100 yd up, looking level", Row6412(), 100.0f, 0.4f, 0.0f, false, false },
        { "the same with the view's end ramp (300 to 600 yd) and the sky covered near the horizon, looking 10 degrees up", Row6412(),
          100.0f, -1.1f, 0.1745f, true, false },
        { "a linear height curve (coefficients 0) with a sun fog, camera 350 yd up under FogHeight 360, looking 20 degrees down",
          RowLinearSun(), 350.0f, 2.5f, -0.349f, false, false },
        { "the README's example style (example-dream) over 6412, looking 5 degrees down", Row6412(), 60.0f, 0.9f, -0.087f, true, true },
    };

    int index = 0;
    for (FogCase& c : cases) {
        Prepare(c, 128, 128);
        const std::string path = (dir / ("fog" + std::to_string(index++) + ".gxcap")).string();
        REQUIRE(WriteFile(path, FogCapture(128, 128, 4, c, true)));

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
        MESSAGE(std::string(c.what), ": ", rep.diffPixels, " pixels more than 2/255 apart, at most ", rep.maxChannelDiff, " on a channel; the fog moves ",
                g_moved, " of the 16384 pixels by more than 2/255");
        CHECK(g_moved > 4096);
        CHECK(rep.maxChannelDiff <= 2);
        CHECK(rep.diffPixels == 0);
    }

    // The cost on a frame of the game's size: the view's end ramp and the sky's cover, 30 steady frames.
    {
        FogCase c = cases[1];
        Prepare(c, 1920, 1080);
        const std::string path = (dir / "fog-1080.gxcap").string();
        REQUIRE(WriteFile(path, FogCapture(1920, 1080, 40, c, false)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = false;
        opt.repeat           = 30;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE(rep.ok);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        MESSAGE("1920x1080, the view's end ramp and the sky's cover:", notes);
    }
    std::filesystem::remove_all(dir, ec);
}
