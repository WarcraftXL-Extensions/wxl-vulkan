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

}

#include "NativeVolumetricCapture.inl"

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "NativeVolumetricPassTest.inl"
