// wxl-modern-adt's volumetric fog as the native programs of wxl.gxnative version 2: its four passes
// (shaders/native/vfog_noise, vfog_inject, vfog_integrate: compute; vfog_apply: pixel; built here by DXC with the flags of
// NativeShaders.cmake, as that extension's build does), described by its src/fog/VolumetricFog.cpp (Describe, the parameter
// block of Make) and run by the runner (replay/NativePasses.cpp: compute passes, volumes kept from frame to frame), against
// its CPU twin of the same checkout: the plain wall (noise 0, light 0: the Direct3D 9 wall's density, held to its march by
// wxl-modern-adt's own tests), integrated and laid over the scene as the programs do (PlainVolume, PlainPixel).
//
// The scene: 128x128, cells of 4x4 pixels, each cleared to a colour of its own and given a depth of its own (a draw that
// writes no colour under a viewport of that depth); one cell in seven left at the sky. The camera 200 yards inside
// Quillgrave's frontier (a circle of 510.8 yards), looking out at it.
//
// A last case times the four programs on a 1920x1080 frame with the wall as shipped (noise and light on).
//
// WXL_HOST_VFOG_SOURCES (a checkout whose VolumetricFog.hpp has the other sources): the map's VFOG (a box and an ellipsoid,
// retail's material injection program) and a liquid fog volume ahead of the camera, added to the wall's froxels, plain
// (mode 2) and lit (mode 1, their noises 0), with the wall and without it, against the same twin (SourceMedia); and the
// cost with them as shipped. WXL_HOST_VFOG_SHOTS (a folder, in the environment): each case's image kept there
// (<case>-vulkan.png), to set the wall's images against another checkout's. WXL_HOST_VFOG_TOWN_PROBE (in the environment)
// takes parts out of the town's frame for its cost: 1 the noises off, 2 no liquid fog, 3 no VFOG, 4 plain, 5 none (the wall
// alone).
//
// WXL_HOST_GAME_DEPTH=world or device: every scene's depth as the game writes it (the world's viewport 0..0.94, the game's
// projection), read with the world's range or with the device's range after the world (0..1, which leaves the fog over the
// sky alone). The images are named -world or -device.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"

#include "fog/FogWallShape.hpp"
#include "fog/VolumetricFog.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {
    namespace cap = wxl::host::capture;
    namespace fog = wxl_modern_adt::fog;
    namespace vol = wxl_modern_adt::fog::volumetric;

    constexpr float kNearPlane = 0.2f, kFarPlane = 1000.0f;

    // WXL_HOST_GAME_DEPTH (in the environment): the depth as the game has it. The world's projection as wxl-core.log logged
    // it on map 2863 (projA -0.2000, projB 1.000157, yScale 1.9626), and the world's depth written under
    // CGWorldFrame::OnWorldRender's viewport 0..0.94 (Wow.exe 0x00ADEEE4), not 0..1. "world": the block reads it with the
    // world's range; "device": with the device's range after the world (0..1: the whole world within 3.3 yards of the eye).
    // Unset: the tests' own projection and range.
    constexpr float kGameProjA = -0.2f, kGameProjB = 1.000157f, kGameYScale = 1.9626f, kGameWorldZMax = 0.94f;
    int g_gameDepth = 0;  // 0 the tests' own, 1 the world's range, 2 the device's range (wrong for the world's depth)
    int GameDepth() {
        static const int mode = [] {
            const char* k = std::getenv("WXL_HOST_GAME_DEPTH");
            if (!k) return 0;
            const std::string s = k;
            return s == "world" ? 1 : s == "device" ? 2 : 0;
        }();
        return mode;
    }
    /// What the window's depth holds for Direct3D's z/w `d` (0..1): the game's world range when WXL_HOST_GAME_DEPTH is set.
    float RawOfNdc(double d) {
        if (g_gameDepth) d *= kGameWorldZMax;
        return static_cast<float>(std::min(std::floor(d * 16777215.0 + 0.5), 16777214.0) / 16777215.0);
    }

    struct Case {
        const char* what;
        float       yaw, pitch;
        bool        plain;  // noise 0, light 0: the twin's
        int         sources = 0;  // 0 none, else their mode (1 lit, 2 plain, 3 debug)
        bool        wall    = true;
        bool        noise   = false;  // the sources' noises on (as shipped: not the twin's)
    };

    struct Scene {
        vol::View   view;
        vol::Look   look;
        fog::wall::Shape shape;
        vol::Grid   grid;
        vol::Params params;
#ifdef WXL_HOST_VFOG_SOURCES
        vol::Sources sources;
#endif
    };

#ifdef WXL_HOST_VFOG_SOURCES
    /// Ahead of the camera (3923.6, -104.6, 40) looking east: a box and an ellipsoid of the map's VFOG kind, a liquid fog.
    vol::Sources SourcesAhead(int mode, bool noise) {
        vol::Sources s;
        s.mode = mode;
        vol::Vfog box;
        box.centre[0] = 4003.6f, box.centre[1] = -104.6f, box.centre[2] = 45.0f;
        box.axis[0][0] = 0.8660254f, box.axis[0][1] = 0.5f;
        box.axis[1][0] = -0.5f, box.axis[1][1] = 0.8660254f;
        box.axis[2][2] = 1.0f;
        box.size[0] = 60.0f, box.size[1] = 80.0f, box.size[2] = 30.0f;
        box.density = 0.08f;
        box.colour[0] = 0.47f, box.colour[1] = 0.62f, box.colour[2] = 0.72f;
        box.farStart = 1000.0f, box.farWidth = 300.0f;
        vol::Vfog ball = box;
        ball.ellipsoid = true;
        ball.centre[0] = 3983.6f, ball.centre[1] = -134.6f, ball.centre[2] = 50.0f;
        ball.size[0] = 50.0f, ball.size[1] = 50.0f, ball.size[2] = 40.0f;
        ball.density = 0.12f;
        ball.colour[0] = 0.9f, ball.colour[1] = 0.55f, ball.colour[2] = 0.35f;
        ball.exponent = 1.5f;
        ball.nearDistance = ball.nearWidth = 100.0f, ball.nearDensity = 0.5f;
        s.vfogs = { box, ball };
        vol::LiquidFog pool;
        pool.rect[0] = 3933.6f, pool.rect[1] = -130.0f, pool.rect[2] = 3966.9f, pool.rect[3] = -80.0f;
        pool.heights[0] = 33.0f, pool.heights[1] = 35.0f, pool.heights[2] = 34.0f, pool.heights[3] = 36.0f;
        pool.colour[0] = 0.32f, pool.colour[1] = 0.43f, pool.colour[2] = 0.68f;
        pool.density = 0.2f;
        s.liquids = { pool };
        s.ambient[0] = 0.3f, s.ambient[1] = 0.32f, s.ambient[2] = 0.36f;
        s.vfogNoise   = noise ? 1.0f : 0.0f;
        s.liquidNoise = noise ? 1.0f : 0.0f;
        return s;
    }

    /// The 16 VFOG of 2863's _fogs.wdt nearest the town's centre as fog/VolumeFogData.cpp NativeVfog makes them (boxes: model
    /// 0; the turns left out: a half turn about z for most), and 24 liquid fogs of a chunk each around the camera: a frame of
    /// the town at its heaviest, for the cost.
    vol::Sources QuillgraveTown() {
        struct Row {
            float x, y, z, sx, sy, sz, density, r, g, b;
        };
        static const Row rows[] = {
            { 3599.2f, -67.2f, 106.7f, 100, 100, 34, 0.15f, 0.471f, 0.616f, 0.718f },  { 3642.4f, -131.5f, 104.0f, 100, 100, 55, 0.1f, 0.471f, 0.616f, 0.718f },
            { 3558.4f, -123.5f, 98.6f, 100, 100, 34, 0.25f, 0.471f, 0.616f, 0.718f },  { 3720.8f, -135.5f, 95.2f, 100, 100, 75, 0.1f, 0.471f, 0.616f, 0.718f },
            { 3757.1f, -163.3f, 118.1f, 100, 100, 34, 0.09f, 0.471f, 0.616f, 0.718f }, { 3787.3f, -99.5f, 115.1f, 100, 100, 34, 0.15f, 0.471f, 0.616f, 0.718f },
            { 3742.1f, -216.3f, 89.9f, 250, 250, 75, 0.1f, 0.471f, 0.616f, 0.718f },   { 3522.8f, -273.5f, 67.8f, 300, 280, 100, 0.08f, 0.376f, 0.518f, 0.616f },
            { 3897.6f, -158.2f, 140.9f, 280, 300, 100, 0.05f, 0.376f, 0.518f, 0.616f }, { 3850.2f, -319.4f, 124.1f, 280, 300, 100, 0.08f, 0.376f, 0.518f, 0.616f },
            { 4053.3f, -205.4f, 162.3f, 280, 300, 100, 0.15f, 0.376f, 0.518f, 0.616f }, { 4066.6f, -30.3f, 171.2f, 280, 300, 100, 0.25f, 0.376f, 0.518f, 0.616f },
            { 3534.6f, -492.9f, 14.9f, 700, 700, 200, 0.015f, 0.675f, 0.745f, 0.784f }, { 3752.3f, 361.1f, 209.0f, 1000, 300, 655, 0.15f, 0.424f, 0.729f, 0.89f },
            { 3746.6f, -701.7f, -5.1f, 800, 300, 900, 0.5f, 0.392f, 0.306f, 0.259f },  { 4167.5f, 67.8f, 182.7f, 1000, 300, 655, 0.15f, 0.424f, 0.729f, 0.89f },
        };
        vol::Sources s;
        s.mode = 1;
        for (const Row& r : rows) {
            vol::Vfog f;
            f.centre[0] = r.x, f.centre[1] = r.y, f.centre[2] = r.z;
            f.axis[0][0] = f.axis[1][1] = f.axis[2][2] = 1.0f;
            f.size[0] = r.sx, f.size[1] = r.sy, f.size[2] = r.sz;
            f.density = r.density;
            f.colour[0] = r.r, f.colour[1] = r.g, f.colour[2] = r.b;
            f.farStart = 1000.0f, f.farWidth = 300.0f;
            f.noiseA[0] = 0.3f, f.noiseA[1] = 0.6f, f.noiseB[0] = 0.2f;
            s.vfogs.push_back(f);
        }
        for (int k = 0; k < 24; ++k) {
            vol::LiquidFog l;
            const float x = 3560.0f + 33.33f * static_cast<float>(k % 6), y = -160.0f + 33.33f * static_cast<float>(k / 6);
            l.rect[0] = x, l.rect[1] = y, l.rect[2] = x + 33.33f, l.rect[3] = y + 33.33f;
            for (float& h : l.heights) h = 104.0f;
            l.colour[0] = 0.32f, l.colour[1] = 0.43f, l.colour[2] = 0.68f;
            l.density = 0.25f;
            s.liquids.push_back(l);
        }
        s.ambient[0] = 0.3f, s.ambient[1] = 0.32f, s.ambient[2] = 0.36f;
        const float scale = 100.0f;
        s.vfogTiles[0] = 1.0f / scale, s.vfogTiles[1] = 2.0f / scale;
        return s;
    }
#endif

    Scene Make(const Case& c, uint32_t w, uint32_t h) {
        Scene s;
        if (c.wall) s.shape.circles.push_back({ 3612.8f, -104.6f, 510.8f });
        else s.look.density = 0.0f;
        vol::View& v = s.view;
        const float yScale = 1.0f / std::tan(0.5f * 0.8726646f);
        v.depthRange[0] = 0.0f, v.depthRange[1] = 1.0f;
        v.depthRange[2] = -kNearPlane * kFarPlane / (kFarPlane - kNearPlane);
        v.depthRange[3] = kFarPlane / (kFarPlane - kNearPlane);
        v.lens[0] = yScale * static_cast<float>(h) / static_cast<float>(w);
        v.lens[1] = yScale;
        g_gameDepth = GameDepth();
        if (g_gameDepth) {
            v.depthRange[1] = g_gameDepth == 1 ? 1.0f / kGameWorldZMax : 1.0f;
            v.depthRange[2] = kGameProjA, v.depthRange[3] = kGameProjB;
            v.lens[0] = kGameYScale * static_cast<float>(h) / static_cast<float>(w);
            v.lens[1] = kGameYScale;
        }
        v.targetSize[0] = static_cast<float>(w), v.targetSize[1] = static_cast<float>(h);
        const float cy = std::cos(c.yaw), sy = std::sin(c.yaw), cp = std::cos(c.pitch), sp = std::sin(c.pitch);
        const float ahead[3] = { cy * cp, sy * cp, sp };
        const float right[3] = { sy, -cy, 0.0f };
        const float up[3]    = { -cy * sp, -sy * sp, cp };
        for (int i = 0; i < 3; ++i) {
            v.toWorld[0][i] = right[i];
            v.toWorld[1][i] = up[i];
            v.toWorld[2][i] = ahead[i];
        }
        v.camera[0] = 3612.8f + 310.8f, v.camera[1] = -104.6f, v.camera[2] = 40.0f;
        v.plain[0] = 0.62f, v.plain[1] = 0.66f, v.plain[2] = 0.78f;
        v.sunColour[0] = 1.0f, v.sunColour[1] = 0.9f, v.sunColour[2] = 0.75f;
        v.jitter = 0.5f;
        if (c.plain) {
            s.look.noise = 0.0f;
            s.look.light = 0.0f;
        }
        s.grid = vol::GridFor(w, h);
        uint32_t left = 0;
#ifdef WXL_HOST_VFOG_SOURCES
        if (c.sources == 4) {
            // The town's centre, 408 yards inside the frontier, looking along the main street.
            v.camera[0] = 3612.8f, v.camera[1] = -104.6f, v.camera[2] = 110.0f;
            s.sources = QuillgraveTown();
            if (const char* probe = std::getenv("WXL_HOST_VFOG_TOWN_PROBE")) {  // the cost probe (see the head)
                const int k = std::atoi(probe);
                if (k == 1) s.sources.vfogNoise = s.sources.liquidNoise = 0.0f;
                if (k == 2) s.sources.liquids.clear();
                if (k == 3) s.sources.vfogs.clear();
                if (k == 4) s.sources.mode = 2;
                if (k == 5) s.sources.mode = 0;
            }
            uint32_t out = 0;
            s.params = vol::Make(v, s.look, s.shape, s.grid, left, &s.sources, &out);
            MESSAGE("the town's frame: ", s.sources.vfogs.size(), " VFOG and ", s.sources.liquids.size(), " liquid fogs, ", out,
                    " left out, ", s.params.count, " rows");
            return s;
        }
        if (c.sources) {
            s.sources = SourcesAhead(c.sources, c.noise);
            uint32_t out = 0;
            s.params = vol::Make(v, s.look, s.shape, s.grid, left, &s.sources, &out);
            REQUIRE(out == 0);
            return s;
        }
#endif
        s.params = vol::Make(v, s.look, s.shape, s.grid, left);
        return s;
    }

    struct Cell {
        uint32_t colour;
        float    raw;
    };

    bool g_allSky = false;  // every cell at the sky

    std::vector<Cell> Cells(const Scene& s, uint32_t count) {
        std::vector<Cell> out;
        uint32_t          seed = 0x2468ACE1u;
        for (uint32_t i = 0; i < count; ++i) {
            seed = seed * 1664525u + 1013904223u;
            Cell cell;
            cell.colour = 0xFF000000u | (seed >> 8);
            if (g_allSky || i % 7 == 3) {
                cell.raw = 1.0f;
            } else {
                // Distances from 5 to 900 yards: before the wall, in it and past it.
                const float t = static_cast<float>((i * 37u) % count) / static_cast<float>(count);
                const float z = 5.0f + 895.0f * t;
                const double d = std::clamp(static_cast<double>(s.view.depthRange[3]) + s.view.depthRange[2] / z, 0.0, 1.0);
                cell.raw = RawOfNdc(d);
            }
            out.push_back(cell);
        }
        return out;
    }

    uint32_t g_moved = 0;

    // WXL_HOST_VFOG_HOOKS: wxl.fog v3's hooks as fog/FogWall.cpp WritePasses writes them, with another extension's programs
    // (wxl-shared-test/stest_media, stest_layer): 0 none; 1 its media all zeros, 2 its media a fog of 0.02 a yard
    // (vfog_integrate_media, input 2); 3 its near layer leaving everything (T 1, no light), 4 a red layer half over the
    // scene 2 yards from the eye (vfog_apply's input 1, the layer's row after the block's at row 40.w).
    int g_hook = 0;
    constexpr uint32_t kLayerW = 32, kLayerH = 32;

    std::vector<uint8_t> Capture(uint32_t w, uint32_t h, uint32_t kCell, const Scene& sc, bool shot) {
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
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u;
        rs[15].words[0] = 1u;
        rs[16].words[0] = 0u;
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF000000u);
            w8.End(s);
        }
        const uint32_t          cols = w / kCell, rows = h / kCell;
        const std::vector<Cell> cells = Cells(sc, cols * rows);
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
                    w8.Put32(1);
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

        // The passes as wxl-modern-adt describes them (its odd frame's volumes: any will do for one frame).
        vol::Pass passes[4];
        vol::Describe(sc.grid, false, passes);
        const uint32_t passCount = 4;
        auto writePass = [&](const vol::Pass& p, const void* bytes, uint32_t size, int32_t groupsX) {
            cap::NativePassRecord record{};
            record.abi        = cap::kNativePassAbi;
            record.flags      = p.flags;
            record.nameBytes  = static_cast<uint32_t>(std::strlen(p.name));
            record.paramBytes = size;
            record.inputCount = p.inputCount;
            std::memcpy(record.rect, p.rect, sizeof record.rect);
            if (groupsX > 0) record.rect[0] = groupsX;
            cap::NativePassInput inputs[4] = {};
            for (uint32_t i = 0; i < p.inputCount; ++i) {
                const uint64_t low = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p.inputs[i].texture));
                inputs[i]          = { p.inputs[i].kind, p.inputs[i].sampler, (static_cast<uint64_t>(p.inputs[i].reserved) << 32) | low };
            }
            REQUIRE(cap::NativePassInvalid(record, inputs) == nullptr);
            cap::WriteNativePass(w8, record, inputs, bytes, p.name);
        };
        for (uint32_t k = 0; k < passCount; ++k) {
            const vol::Pass& p = passes[k];
#ifdef WXL_HOST_VFOG_HOOKS
            // The other extension's pass, then the fog's with its volume named (shared), as FogWall.cpp does.
            auto shared = [&](const vol::Pass& base, const char* name, const char* volume, uint32_t size, const void* bytes, uint32_t bytesSize) {
                cap::NativePassRecord record{};
                record.abi        = cap::kNativePassAbi;
                record.flags      = base.flags;
                record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
                record.paramBytes = bytesSize;
                record.inputCount = base.inputCount + 1;
                std::memcpy(record.rect, base.rect, sizeof record.rect);
                cap::NativePassInput inputs[5] = {};
                std::string_view     strings[cap::kNativePassMaxInputs];
                for (uint32_t i = 0; i < base.inputCount; ++i) {
                    const uint64_t low = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base.inputs[i].texture));
                    inputs[i]          = { base.inputs[i].kind, base.inputs[i].sampler, (static_cast<uint64_t>(base.inputs[i].reserved) << 32) | low };
                }
                inputs[base.inputCount] = { cap::kNativeInputSharedVolume, cap::kNativeSamplerStorage,
                                            cap::NativeStringInputId(static_cast<uint32_t>(std::strlen(volume)), size) };
                strings[base.inputCount] = volume;
                REQUIRE(cap::NativePassInvalid(record, inputs) == nullptr);
                cap::WriteNativePass(w8, record, inputs, bytes, name, strings);
            };
            auto own = [&](const char* name, uint32_t number, uint32_t vw, uint32_t vh, uint32_t vd, const int32_t (&groups)[3], const void* bytes,
                           uint32_t bytesSize) {
                cap::NativePassRecord record{};
                record.abi        = cap::kNativePassAbi;
                record.flags      = cap::kNativePassCompute;
                record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
                record.paramBytes = bytesSize;
                record.inputCount = 1;
                record.rect[0] = groups[0], record.rect[1] = groups[1], record.rect[2] = groups[2];
                const cap::NativePassInput input = { cap::kNativeInputVolume, cap::kNativeSamplerStorage,
                                                     cap::NativeVolumeId(number, cap::kNativeVolumeRgba16f, vw, vh, vd) };
                REQUIRE(cap::NativePassInvalid(record, &input) == nullptr);
                cap::WriteNativePass(w8, record, &input, bytes, name);
            };
            const uint32_t gridSize = static_cast<uint32_t>(cap::NativeVolumeId(0, 0, sc.grid.x, sc.grid.y, sc.grid.z) >> 32);
            if ((g_hook == 1 || g_hook == 2) && k == 2) {
                const float    fogA   = g_hook == 2 ? 0.02f : 0.0f;
                const uint32_t m[8]   = { 0, 0, 0, 0, sc.grid.x, sc.grid.y, sc.grid.z, 0 };
                float          mf[8];
                std::memcpy(mf, m, sizeof m);
                mf[0] = mf[1] = mf[2] = fogA * 0.5f;
                mf[3] = fogA;
                const int32_t groups[3] = { static_cast<int32_t>((sc.grid.x + 7) / 8), static_cast<int32_t>((sc.grid.y + 7) / 8), static_cast<int32_t>(sc.grid.z) };
                own("wxl-shared-test/stest_media", 1, sc.grid.x, sc.grid.y, sc.grid.z, groups, mf, sizeof mf);
                shared(p, vol::kIntegrateMediaProgram, "wxl-shared-test:1", gridSize, sc.params.rows, sc.params.Bytes());
                continue;
            }
            if ((g_hook == 3 || g_hook == 4) && k == 3) {
                const float red = g_hook == 4 ? 0.4f : 0.0f, left = g_hook == 4 ? 0.5f : 1.0f;
                float       lf[12] = { red, 0.0f, 0.0f, left, 1.0e4f, 2.0f, 0.0f, 0.0f };
                const uint32_t size[4] = { kLayerW, kLayerH, 0, 0 };
                std::memcpy(lf + 8, size, sizeof size);
                const int32_t groups[3] = { static_cast<int32_t>(kLayerW / 8), static_cast<int32_t>(kLayerH / 8), 1 };
                own("wxl-shared-test/stest_layer", 2, kLayerW, kLayerH, 2, groups, lf, sizeof lf);
                vol::Params apply = sc.params;
                REQUIRE(apply.count < vol::kMaxRows);
                apply.rows[apply.count][0] = static_cast<float>(kLayerW);
                apply.rows[apply.count][1] = static_cast<float>(kLayerH);
                apply.rows[40][3]          = static_cast<float>(apply.count);
                ++apply.count;
                shared(p, p.name, "wxl-shared-test:2", static_cast<uint32_t>(cap::NativeVolumeId(0, 0, kLayerW, kLayerH, 2) >> 32), apply.rows,
                       apply.Bytes());
                continue;
            }
#endif
            writePass(p, p.params ? static_cast<const void*>(sc.params.rows) : nullptr, p.params ? sc.params.Bytes() : 0u, 0);
        }
        if (shot) {
            g_moved = 0;
            const std::vector<float> volume = vol::PlainVolume(sc.params, sc.grid);
            std::vector<uint32_t>    px(static_cast<size_t>(w) * h);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const Cell&    cell = cells[(y / kCell) * cols + x / kCell];
                    const uint32_t in   = cell.colour;
                    const float    target[3] = { ((in >> 16) & 255) / 255.0f, ((in >> 8) & 255) / 255.0f, (in & 255) / 255.0f };
                    float          out[3]    = { target[0], target[1], target[2] };
                    float          fogged[4] = {};
                    const bool any = vol::PlainPixel(sc.params, sc.grid, volume, x + 0.5f, y + 0.5f, cell.raw, fogged);
                    if (any)
                        for (int i = 0; i < 3; ++i) out[i] = target[i] * (1.0f - fogged[3]) + std::clamp(fogged[i], 0.0f, 1.0f) * fogged[3];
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

TEST_CASE("native passes: wxl-modern-adt's volumetric fog, its plain wall, gives its CPU twin's pixels (fog/VolumetricFog.cpp)")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_gpu_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const Case cases[] = {
        { "200 yards inside the frontier, looking out at it, level", 0.0f, 0.0f, true },
        { "the same, turned 30 degrees and looking 12 degrees up", 0.5236f, 0.2094f, true },
        { "the same, turned -40 degrees and looking 15 degrees down", -0.698f, -0.2618f, true },
#ifdef WXL_HOST_VFOG_SOURCES
        { "a VFOG box, a VFOG ellipsoid and a liquid fog ahead, plain, with the wall", -0.2f, -0.1f, true, 2 },
        { "the same lit (ambient, the sun by retail's phase), turned 10 degrees, looking 6 degrees down", 0.1745f, -0.1047f, true, 1 },
        { "the same lit without the wall, looking 15 degrees down", -0.35f, -0.2618f, true, 1, false },
        { "the debug view (the wall red, a VFOG green, a liquid fog blue)", -0.2f, -0.1f, true, 3 },
#endif
    };
    const char* keep  = std::getenv("WXL_HOST_VFOG_SHOTS");
    int         index = 0;
    for (const Case& c : cases) {
        const Scene       sc   = Make(c, 128, 128);
        const std::string name = "vfog" + std::to_string(index++);
        const std::string path = (dir / (name + ".gxcap")).string();
        REQUIRE(WriteFile(path, Capture(128, 128, 4, sc, true)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        if (keep && *keep) {
            std::filesystem::create_directories(keep, ec);
            opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        }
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
        CHECK(rep.nativePasses == 4);
        CHECK(rep.nativePassesRun == 4);
        REQUIRE(rep.hasReference);
        MESSAGE(std::string(c.what), " (froxels ", sc.grid.x, " x ", sc.grid.y, " x ", sc.grid.z, "): ", rep.diffPixels,
                " pixels more than 2/255 apart, at most ", rep.maxChannelDiff, " on a channel; the wall moves ", g_moved,
                " of the 16384 pixels by more than 2/255");
        CHECK(g_moved > 2048);
        CHECK(rep.maxChannelDiff <= 2);
        CHECK(rep.diffPixels == 0);
    }

    // The cost on a frame of the game's size, the wall as shipped (its noise and light), 30 steady frames; then with the
    // other sources as shipped (their noise and light), and without the wall.
    struct Cost {
        bool plain;
        int  sources;
        bool wall;
        const char* look;
    };
    const Cost costs[] = {
        { false, 0, true, ", the wall as shipped:" },
        { true, 0, true, ", the plain wall:" },
#ifdef WXL_HOST_VFOG_SOURCES
        { false, 1, true, ", the wall and the other sources as shipped (2 VFOG, a liquid fog):" },
        { false, 1, false, ", the other sources as shipped without the wall:" },
        { false, 4, true, ", Quillgrave's town (its 16 nearest VFOG, 24 liquid fogs, the wall), as shipped:" },
#endif
    };
    int costIndex = 0;
    for (const Cost& k : costs) {
        Case c = { "1920x1080", 0.3f, 0.05f, k.plain };
        c.sources = k.sources, c.wall = k.wall, c.noise = true;
        const bool        plain = k.plain;
        const Scene       sc    = Make(c, 1920, 1080);
        const std::string path  = (dir / ("vfog-1080-" + std::to_string(costIndex++) + ".gxcap")).string();
        (void)plain;
        REQUIRE(WriteFile(path, Capture(1920, 1080, 40, sc, false)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = false;
        opt.repeat           = 30;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE(rep.ok);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        MESSAGE("1920x1080, froxels ", sc.grid.x, " x ", sc.grid.y, " x ", sc.grid.z, std::string(k.look), notes);
    }
    std::filesystem::remove_all(dir, ec);
}

// The wall as the game sees it. The camera 100 yards inside the frontier on its east side, 7 yards above the ground there
// (165 yards above the sea), looking out at it level and 10 degrees up; the wall as shipped (its noise and light:
// RetailFogWallNative 1), over the sky alone and over the cells; alone, then (WXL_HOST_VFOG_SOURCES) with the 16 VFOG of 2863
// nearest the town as shipped (their noise and light). Their images go to WXL_HOST_VFOG_SHOTS (frontier<k>-vulkan.png): set
// one checkout's against another's. No twin here (lit, noised): the plain twin's share of the sky the wall hides, by rows of
// the image, is told for the same views.
TEST_CASE("native passes: the wall as the game sees it, 100 yards inside the frontier, with the VFOG and without")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_frontier_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const char* keep = std::getenv("WXL_HOST_VFOG_SHOTS");
    struct View {
        float pitch;
        bool  sky;
        bool  vfog;
    };
    const View views[] = { { 0.0f, true, false }, { 0.1745f, true, false }, { 0.0f, false, false },
#ifdef WXL_HOST_VFOG_SOURCES
                           { 0.0f, true, true },  { 0.1745f, true, true },  { 0.0f, false, true },
#endif
    };
    int index = 0;
    for (const View& view : views) {
        Case c = { "frontier", 0.0f, view.pitch, false };
        Scene sc = Make(c, 128, 128);
        sc.view.camera[0] = 3612.8f + 410.8f, sc.view.camera[1] = -104.6f, sc.view.camera[2] = 172.0f;
        uint32_t left = 0;
#ifdef WXL_HOST_VFOG_SOURCES
        if (view.vfog) {
            sc.sources = QuillgraveTown();
            sc.sources.liquids.clear();
            uint32_t out = 0;
            sc.params = vol::Make(sc.view, sc.look, sc.shape, sc.grid, left, &sc.sources, &out);
        } else
#endif
            sc.params = vol::Make(sc.view, sc.look, sc.shape, sc.grid, left);
        // The plain twin of the same view: the share of the sky hidden, row by row (every 16th row, the image's middle column).
        {
            Scene plain = sc;
            plain.look.noise = 0.0f, plain.look.light = 0.0f;
#ifdef WXL_HOST_VFOG_SOURCES
            if (view.vfog) {
                plain.sources.mode = 2;
                plain.sources.vfogNoise = 0.0f;
                uint32_t out = 0;
                plain.params = vol::Make(plain.view, plain.look, plain.shape, plain.grid, left, &plain.sources, &out);
            } else
#endif
                plain.params = vol::Make(plain.view, plain.look, plain.shape, plain.grid, left);
            const std::vector<float> volume = vol::PlainVolume(plain.params, plain.grid);
            std::string rows;
            for (uint32_t y = 0; y < 128; y += 16) {
                float fogged[4] = {};
                const bool any = vol::PlainPixel(plain.params, plain.grid, volume, 64.5f, y + 0.5f, 1.0f, fogged);
                char text[32];
                std::snprintf(text, sizeof text, " %u:%.2f", y, any ? fogged[3] : 0.0f);
                rows += text;
            }
            MESSAGE("frontier view ", index, " (pitch ", view.pitch, view.vfog ? ", with the VFOG" : ", the wall alone",
                    "): the plain twin's alpha over the sky by row (0 the top):", rows);
        }
        const std::string name = "frontier" + std::to_string(index++);
        const std::string path = (dir / (name + ".gxcap")).string();
        // Over the sky alone: every cell at the far plane.
        g_allSky = view.sky;
        std::vector<uint8_t> bytes = Capture(128, 128, 4, sc, false);
        g_allSky = false;
        REQUIRE(WriteFile(path, bytes));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath = path;
        if (keep && *keep) {
            std::filesystem::create_directories(keep, ec);
            opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        }
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        INFO(name, ": ", rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
    }
    std::filesystem::remove_all(dir, ec);
}



#ifdef WXL_HOST_VFOG_HOOKS
// wxl.fog v3's hooks. Another extension's media all zeros, or a near layer that leaves everything, change nothing
// (<= 1/255); its media of 0.02 a yard thickens the fog everywhere; a red layer half over the scene turns it red.
TEST_CASE("native passes: wxl.fog v3's hooks, another extension's media in vfog_integrate_media and its near layer in vfog_apply")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_hooks_test";
    std::error_code             ec;
    std::filesystem::create_directories(dir, ec);
    const Case view = { "200 yards inside the frontier, looking out at it, level", 0.0f, 0.0f, true };
    const Scene sc = Make(view, 128, 128);
    std::vector<uint32_t> images[5];
    const char* keep = std::getenv("WXL_HOST_VFOG_SHOTS");
    for (int mode = 0; mode < 5; ++mode) {
        g_hook = mode;
        const std::string name = "hook" + std::to_string(mode);
        const std::string path = (dir / (name + ".gxcap")).string();
        REQUIRE(WriteFile(path, Capture(128, 128, 4, sc, false)));
        g_hook = 0;
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        if (keep && *keep) opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.keepPixels       = true;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("hook mode ", mode, ": ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == rep.nativePasses);
        CHECK(rep.nativePasses == (mode ? 5u : 4u));
        images[mode] = rep.pixels;
    }
    auto channel = [](uint32_t px, int c) { return static_cast<int>((px >> (8 * c)) & 0xFFu); };
    auto apart = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        int most = 0;
        for (size_t i = 0; i < a.size(); ++i)
            for (int c = 0; c < 3; ++c) most = std::max(most, std::abs(channel(a[i], c) - channel(b[i], c)));
        return most;
    };
    REQUIRE(images[0].size() == 128u * 128u);
    const int zeroMedia = apart(images[0], images[1]), noLayer = apart(images[0], images[3]);
    size_t thicker = 0, redder = 0;
    for (size_t i = 0; i < images[0].size(); ++i) {
        int moved = 0;
        for (int c = 0; c < 3; ++c) moved += std::abs(channel(images[2][i], c) - channel(images[0][i], c));
        thicker += moved > 6;
        redder += channel(images[4][i], 2) > channel(images[0][i], 2) + 20;
    }
    MESSAGE("hooks: media of zeros at most ", zeroMedia, " apart; a layer leaving all ", noLayer, " apart; media of 0.02 a yard moves ", thicker,
            " of the 16384 pixels; the red layer reddens ", redder);
    CHECK(zeroMedia <= 1);
    CHECK(noLayer <= 1);
    CHECK(thicker > 8192);
    CHECK(redder > 8192);
    std::filesystem::remove_all(dir, ec);
}
#endif
