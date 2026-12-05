// Part of GxReplayTest.cpp: the scene frame block, its stencil and lights under validation, and chained
// passes that read the scene.

TEST_CASE("SceneFrame v4: semantic 8-bit stencil, NativeEnv, shared lights SSBO, and scene_debug shader under Vulkan validation")
{
    constexpr uint32_t kW = 128, kH = 128;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_sceneframe_v4_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    struct Vertex {
        float    x, y, z;
        uint32_t color;
    };
    // Quad 0 (left strip: x in [-1, -0.25], y in [-1, 1]): tagged Terrain (1).
    // Quad 1 (right strip: x in [0.25, 1], y in [-1, 1]): tagged WMO | Indoor (0x42).
    // Middle strip (x in [-0.25, 0.25]): untouched Sky (0).
    const Vertex verts[12] = {
        { -1.0f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f, 1.0f, 0.5f, 0xFF000000u },
        { -1.0f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f,  1.0f, 0.5f, 0xFF000000u }, { -1.0f,  1.0f, 0.5f, 0xFF000000u },
        {  0.25f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f, 1.0f, 0.5f, 0xFF000000u },
        {  0.25f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f,  1.0f, 0.5f, 0xFF000000u }, {  0.25f, 1.0f, 0.5f, 0xFF000000u },
    };

    auto buildCapture = [&](uint32_t debugMode, uint32_t passFlags) {
        cap::Writer     w8;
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
        w8.PutRecord(hdr);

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
            cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 12, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkBuffer);
            w8.PutRecord(b);
            w8.End(s);
        }

        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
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
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u; // depth test
        rs[15].words[0] = 1u; // depth write
        rs[16].words[0] = 15u;
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

        // Emit world frame block (camera at origin, looking along +Z with identity view & perspective-like proj).
        cap::NativeFrameRecord frame{};
        frame.abi        = cap::kNativeFrameAbi;
        frame.event      = cap::kNativeFrameWorldBegin;
        frame.clientFrame = 42;
        frame.flags      = cap::kNativeFrameWorld;
        frame.seconds    = 12.5;
        frame.view[0]    = frame.view[5] = frame.view[10] = frame.view[15] = 1.0f;
        // Simple perspective projection: x_clip = x, y_clip = y, z_clip = z, w_clip = z (so (0,0,1000) projects to NDC (0,0)!)
        frame.projection[0]  = 1.0f;
        frame.projection[5]  = 1.0f;
        frame.projection[10] = 1.0f;
        frame.projection[11] = 1.0f;
        frame.projection[14] = -0.1f;
        frame.viewport[0]    = 0.0f;
        frame.viewport[1]    = 1.0f;
        frame.viewport[2]    = 0.0f;
        frame.viewport[3]    = 1.0f;
        frame.viewport[4]    = 0.0f;
        frame.viewport[5]    = 0.94f;
        REQUIRE(cap::NativeFrameInvalid(frame) == nullptr);
        cap::WriteNativeFrame(w8, frame);

        // Emit NativeEnv pointing sun straight ahead (+Z) so reticle lands dead-center (64, 64), plus vivid skyTop (red).
        cap::NativeEnvRecord env{};
        env.abi           = cap::kNativeEnvAbi;
        env.flags         = cap::kNativeEnvValid | cap::kNativeEnvFromRetailLight | cap::kNativeEnvHasOverrideSun;
        env.sunDir[2]     = 1.0f;
        env.sunDir[3]     = 1.0f;
        env.sunColor[0]   = 1.0f;
        env.sunColor[1]   = 0.9f;
        env.sunColor[2]   = 0.2f;
        env.sunColor[3]   = 1.0f;
        env.skyTop[0]     = 1.0f; // pure linear red swatch 0
        env.skyTop[1]     = 0.0f;
        env.skyTop[2]     = 0.0f;
        env.skybox[0]     = 555u;
        env.skybox[3]     = env.flags;
        REQUIRE(cap::NativeEnvInvalid(env) == nullptr);
        cap::WriteNativeEnv(w8, env);

        // Emit shared frame lights SSBO (light[0] bright green so HUD bar 3 reads pure green from BDA!).
        cap::NativePointLight lights[2]{};
        lights[0] = { { 1.0f, 2.0f, 10.0f }, 20.0f, { 0.0f, 1.0f, 0.0f }, 1.0f, 1u, { 0, 0, 0 } };
        lights[1] = { { -4.0f, 0.0f, 15.0f }, 12.0f, { 0.0f, 0.0f, 1.0f }, 1.0f, 1u, { 0, 0, 0 } };
        cap::WriteNativeLights(w8, lights, 2);

        // Clear color (black) + depth/stencil (1.0 / 0 = Sky).
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF000000u);
            w8.End(s);
        }

        // Draw 0: Terrain (tag 1) on left strip.
        cap::WriteSceneTag(w8, cap::kSceneTagTerrain);
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }

        // Draw 1: WMO | Indoor (0x42) on right strip.
        cap::WriteSceneTag(w8, cap::kSceneTagWmo | cap::kSceneTagIndoorBit);
        {
            cap::DrawRecord dr{ 3, 6, 6, 6, 11, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }

        // Reset tag to Sky before world end.
        cap::WriteSceneTag(w8, cap::kSceneTagSky);

        // Native pass: wxl-host/scene_debug.
        const uint32_t params[4] = { debugMode, 0u, 0u, 0u };
        const char*    prog      = "wxl-host/scene_debug";
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = passFlags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(prog));
        record.paramBytes = sizeof(params);
        REQUIRE(cap::NativePassInvalid(record, nullptr) == nullptr);
        cap::WriteNativePass(w8, record, nullptr, params, prog);

        cap::EndRecord er{};
        er.draws  = 2;
        er.clears = 1;
        size_t es = w8.Begin(cap::kChunkEnd);
        w8.PutRecord(er);
        w8.End(es);
        return w8.Bytes();
    };

    auto runCase = [&](const char* name, uint32_t debugMode, uint32_t passFlags) {
        const std::vector<uint8_t> bytes = buildCapture(debugMode, passFlags);
        const std::string          path  = (dir / name).string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.keepPixels       = true;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        return wxl::vulkan::render::ReplayGxCapture(opt);
    };

    auto channelR = [](uint32_t bgra) { return (bgra >> 16) & 0xFFu; };
    auto channelG = [](uint32_t bgra) { return (bgra >> 8) & 0xFFu; };
    auto channelB = [](uint32_t bgra) { return bgra & 0xFFu; };

    // Case A: Mode 3 (semantic 8-bit stencil categories, no scene blend -> exact category RGB readback!).
    {
        const wxl::vulkan::render::GxReplayReport rep = runCase("stencil_mode3.gxcap", 3u, cap::kNativePassReadsStencil);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("scene_debug mode 3: ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.pixels.size() == static_cast<size_t>(kW) * kH);

        // Left pixel (x=16, y=64): Terrain = green (0.16, 0.76, 0.28) -> ~(41, 194, 71).
        const uint32_t terrainPx = rep.pixels[64 * kW + 16];
        CHECK(channelG(terrainPx) > 170u);
        CHECK(channelR(terrainPx) < 60u);
        CHECK(channelB(terrainPx) < 95u);

        // Center pixel (x=64, y=64): Sky = deep blue (0.10, 0.22, 0.58) -> ~(26, 56, 148).
        const uint32_t skyPx = rep.pixels[64 * kW + 64];
        CHECK(channelB(skyPx) > 130u);
        CHECK(channelR(skyPx) < 45u);
        CHECK(channelG(skyPx) < 80u);

        // Right pixels: WMO | Indoor (0x42): verify both non-hatched amber ((x+y)&7 >= 2) and bright hatched stripe ((x+y)&7 < 2)!
        // (x=96, y=64): (96+64)=160, 160 & 7 == 0 -> hatched bright stripe!
        // (x=99, y=64): (99+64)=163, 163 & 7 == 3 -> darkened amber (0.95*0.78, 0.62*0.78, 0.12*0.78) -> ~(189, 123, 24).
        const uint32_t wmoHatchPx = rep.pixels[64 * kW + 96];
        const uint32_t wmoBasePx  = rep.pixels[64 * kW + 99];
        CHECK(channelR(wmoBasePx) > 170u);
        CHECK(channelG(wmoBasePx) > 105u);
        CHECK(channelB(wmoBasePx) < 45u);
        CHECK(channelB(wmoHatchPx) > channelB(wmoBasePx) + 100u); // diagonal indoor hatch clearly brightens blue channel!
    }

    // Case B: Mode 5 (Sun reticle + skyband palette + shared lights BDA indicator).
    {
        const wxl::vulkan::render::GxReplayReport rep =
            runCase("sun_hud_mode5.gxcap", 5u, cap::kNativePassReadsScene | cap::kNativePassReadsLights);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("scene_debug mode 5: ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.pixels.size() == static_cast<size_t>(kW) * kH);

        // Center pixel (64, 64): glowing sun core -> near bright warm white (R>220, G>210, B>180)!
        const uint32_t centerPx = rep.pixels[64 * kW + 64];
        CHECK(channelR(centerPx) > 220u);
        CHECK(channelG(centerPx) > 210u);
        CHECK(channelB(centerPx) > 180u);

        // Top-left HUD (scale=0.25 on 128x128: margin=3, swW=6, swH=5, gap=0.75):
        // Swatch 0 center at (6, 5): skyTop = pure red!
        const uint32_t sw0Px = rep.pixels[5 * kW + 6];
        CHECK(channelR(sw0Px) > 220u);
        CHECK(channelG(sw0Px) < 30u);
        CHECK(channelB(sw0Px) < 30u);

        // Status bar row 1 (indY0 = 5 + 1.5 = 6.5 -> y = 10, indW = 13.5, indStep = 14.25):
        // Bar 0 (retail light, x ~ 10, y = 10): green (R<80, G>190)
        // Bar 1 (override sun, x ~ 24, y = 10): gold (R>220, G>190, B<70)
        // Bar 3 (shared lights BDA light[0].color = pure green, x ~ 52, y = 10): green (R<30, G>220, B<30)
        const uint32_t bar0Px = rep.pixels[10 * kW + 10];
        const uint32_t bar1Px = rep.pixels[10 * kW + 24];
        const uint32_t bar3Px = rep.pixels[10 * kW + 52];
        CHECK(channelG(bar0Px) > 190u);
        CHECK(channelR(bar1Px) > 220u);
        CHECK(channelG(bar1Px) > 190u);
        CHECK(channelR(bar3Px) < 30u);
        CHECK(channelG(bar3Px) > 220u);
        CHECK(channelB(bar3Px) < 30u);
    }

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("chained fullscreen READS_SCENE passes use zero-copy ping-pong; blended and partial-rect use snapshot fallback")
{
    constexpr uint32_t kW = 64, kH = 64;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_pingpong_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    auto writePass = [](cap::Writer& out, const char* name, uint32_t flags, const int32_t (&rect)[4],
                        const std::vector<float>& params) {
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = flags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
        record.paramBytes = static_cast<uint32_t>(params.size() * sizeof(float));
        std::memcpy(record.rect, rect, sizeof(record.rect));
        REQUIRE(cap::NativePassInvalid(record, nullptr) == nullptr);
        cap::WriteNativePass(out, record, nullptr, params.data(), name);
    };

    // Case A: 2 consecutive fullscreen READS_SCENE passes (identity -> depth_tint) across 3 frames (repeat=2).
    // Clear is 0xFF336699 (51, 102, 153); depth 0.5 on left half, 1.0 on right half.
    // Pass 1 (identity, tint 0.5, 0.5, 1.0, 1.0): (25.5, 51, 153) everywhere.
    // Pass 2 (depth_tint, color 1, 0, 0, 1; density 0.5):
    //   left (fog = 1 - exp(-1) = 0.63212): (25.5*0.36788 + 255*0.63212, 51*0.36788, 153*0.36788) = (171, 19, 56) = 0xFFAB1338
    //   right (fog = 1.0): (255, 0, 0) = 0xFFFF0000
    {
        NativeCase c{ "", 0, {}, true, 0xFFAB1338u, 0xFFFF0000u };
        c.passes = [&](cap::Writer& out) {
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 0.5f, 0.5f, 1.0f, 1.0f });
            writePass(out, "wxl-host/depth_tint", cap::kNativePassReadsScene | cap::kNativePassReadsDepth,
                      { 0, 0, 0, 0 }, { 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f, 0.0f });
        };
        const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
        const std::string          path  = (dir / "chained_fullscreen.gxcap").string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.repeat           = 2;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            std::filesystem::remove_all(dir, ec);
            return;
        }
        INFO(rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 2);
        CHECK(rep.nativePingPongs == 2);
        CHECK(rep.nativeSceneCopies == 0);
        REQUIRE(rep.hasReference);
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }

    // Case B: Mixed chain: fullscreen ping-pong -> partial-rect copy -> blended copy -> fullscreen ping-pong.
    // Clear is 0xFF336699 (51, 102, 153).
    // Pass 1 (fullscreen ping-pong, tint 0.5, 0.5, 0.5, 1.0): (25.5, 51, 76.5) everywhere.
    // Pass 2 (partial rect [0,0,32,64] -> copy fallback, tint 2.0, 1.0, 0.5, 1.0):
    //   left: (51, 51, 38.25), right untouched: (25.5, 51, 76.5).
    // Pass 3 (blended fullscreen -> copy fallback, tint 0, 0, 0, 0.5):
    //   left: (25.5, 25.5, 19.125), right: (12.75, 25.5, 38.25).
    // Pass 4 (fullscreen ping-pong, tint 1.0, 2.0, 1.0, 1.0):
    //   left: (26, 51, 19) = 0xFF1A3313, right: (13, 51, 38) = 0xFF0D3326.
    {
        NativeCase c{ "", 0, {}, false, 0xFF1A3313u, 0xFF0D3326u };
        c.passes = [&](cap::Writer& out) {
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 0.5f, 0.5f, 0.5f, 1.0f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, static_cast<int32_t>(kW / 2), static_cast<int32_t>(kH) },
                      { 2.0f, 1.0f, 0.5f, 1.0f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene | cap::kNativePassBlend, { 0, 0, 0, 0 },
                      { 0.0f, 0.0f, 0.0f, 0.5f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 1.0f, 2.0f, 1.0f, 1.0f });
        };
        const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
        const std::string          path  = (dir / "mixed_pingpong_fallback.gxcap").string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        INFO(rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 4);
        CHECK(rep.nativePingPongs == 2);
        CHECK(rep.nativeSceneCopies == 2);
        REQUIRE(rep.hasReference);
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }

    std::filesystem::remove_all(dir, ec);
}
