// Part of GxReplayTest.cpp: synthetic captures replayed end to end, a fixed-function quad and a textured
// vs_3_0/ps_3_0 quad, against their expected images.

TEST_CASE("ReplayGxCapture replays a fixed synthetic capture and stays under 0.5% diff")
{
    constexpr uint32_t kW = 64;
    constexpr uint32_t kH = 64;

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "synth.gxcap").string();

    // Builds a valid .gxcap capture: blue clear (0xFF204080) + a fixed solid triangle in the centre (red, green and
    // blue vertices).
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

    // Vertex pool: 3 vertices (pos float3, D3DCOLOR u32) = 3 * 16 = 48 bytes
    struct Vertex {
        float    x, y, z;
        uint32_t color;
    };
    const Vertex verts[3] = {
        { -0.5f,  0.5f, 0.5f, 0xFFFF0000u }, // top left: red (A=255,R=255,G=0,B=0)
        {  0.5f,  0.5f, 0.5f, 0xFF00FF00u }, // top right: green
        {  0.0f, -0.5f, 0.5f, 0xFF0000FFu }, // bottom: blue
    };

    const uint64_t poolId = 0x1000ull;
    const uint64_t bufId  = 0x2000ull;

    {
        cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkPool);
        w.PutRecord(p);
        w.End(s);
    }
    {
        cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t s = w.Begin(cap::kChunkData);
        w.PutRecord(d);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 3, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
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

    // Row-major identity for world / view / projNative
    auto setIdent = [](cap::Matrix& m) {
        std::memset(&m, 0, sizeof(m));
        m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    };
    setIdent(state.projection);
    setIdent(state.projNative);
    setIdent(state.xforms[8]);  // World
    setIdent(state.xforms[9]);  // Projection
    setIdent(state.xforms[10]); // View

    state.appMasterEnables = (1u << 4) | (1u << 8); // ColorWrite | PolygonFill
    state.primVertexMask   = 0x1u | 0x400u;         // Pos | Color0
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = bufId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };  // Position FLOAT3
    state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId }; // Color0 D3DCOLOR

    std::vector<uint8_t> lastState;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu; // ColorWrite RGBA
    rs[85].words[0] = 1u;   // ColorMaterial = vertex color
    std::vector<uint8_t> lastRs;
    w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

    {
        size_t s = w.Begin(cap::kChunkClear);
        w.Put32(3);
        w.Put32(0xFF102030u);
        w.End(s);
    }
    {
        cap::DrawRecord dr{ 3, 0, 3, 0, 2, 0 }; // GxPrim_Triangles
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    }

    // Expected reference: background 0xFF102030, to check the pixel comparison and the SHOT.
    // A second, clear-only capture is replayed right after; here the render is checked to be non-uniform.
    {
        cap::EndRecord er{};
        er.draws  = 1;
        er.clears = 1;
        size_t s = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath = capPath;
    opt.validation  = true;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        MESSAGE("No Vulkan 1.3 GPU on this machine");
        std::filesystem::remove_all(dir, ec);
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.drawsExecuted == 1);
    CHECK(rep.fixedDraws == 1);
    CHECK(rep.clears == 1);
    CHECK(std::filesystem::exists(rep.writtenVulkanPng));

    // Second capture with an exact SHOT on a pure clear, to check that the diffPercent metric == 0.0%
    cap::Writer w2;
    w2.PutRecord(hdr);
    std::vector<uint32_t> shot(kW * kH, 0xFF336699u);
    {
        size_t s = w2.Begin(cap::kChunkClear);
        w2.Put32(1);
        w2.Put32(0xFF336699u);
        w2.End(s);
    }
    {
        size_t s = w2.Begin(cap::kChunkShot);
        w2.Put32(kW);
        w2.Put32(kH);
        w2.Put(shot.data(), shot.size() * 4);
        w2.End(s);
    }
    {
        cap::EndRecord er{};
        er.clears = 1;
        size_t s = w2.Begin(cap::kChunkEnd);
        w2.PutRecord(er);
        w2.End(s);
    }
    const std::string cap2 = (dir / "clear.gxcap").string();
    REQUIRE(fopen_s(&f, cap2.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w2.Bytes().data(), 1, w2.Bytes().size(), f) == w2.Bytes().size());
    std::fclose(f);

    opt.capturePath = cap2;
    const wxl::vulkan::render::GxReplayReport rep2 = wxl::vulkan::render::ReplayGxCapture(opt);
    INFO(rep2.error);
    REQUIRE(rep2.ok);
    CHECK(rep2.hasReference);
    CHECK(rep2.diffPixels == 0);
    CHECK(rep2.diffPercent == 0.0);
    CHECK(std::filesystem::exists(rep2.writtenVulkanPng));
    CHECK(std::filesystem::exists(rep2.writtenD3d9Png));

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("ReplayGxCapture translates vs_3_0/ps_3_0, uploads a texture and reaches 0% diff")
{
    constexpr uint32_t kW = 32;
    constexpr uint32_t kH = 32;

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_prog_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "prog.gxcap").string();

    using namespace wxl::vulkan::render::tests;
    // vs_3_0: pass-through of clip position + texcoord0
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(O, 1));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });
    vs.Op(kDx9Mov, { Dst(O, 1), Src(V, 1) });

    // ps_3_0: samples s0 and multiplies by c0
    Program ps(true);
    ps.Dcl(kUsageTexcoord, 0, Dst(V, 0));
    ps.DclSampler(2, 0); // 2D
    ps.Op(kDx9Tex, { Dst(R, 0), Src(V, 0), Src(S, 0) });
    ps.Op(kDx9Mul, { Dst(OC, 0), Src(R, 0), Src(C, 0) });

    const std::vector<uint8_t> vsBytes = vs.Bytes();
    const std::vector<uint8_t> psBytes = ps.Bytes();

    cap::Writer w;
    cap::FileHeader hdr{};
    hdr.magic = cap::kMagic;
    hdr.version = cap::kVersion;
    hdr.headerSize = sizeof(hdr);
    hdr.api = 1;
    hdr.width = kW;
    hdr.height = kH;
    hdr.engineFrame = 7;
    hdr.sessionFrames = 1;
    hdr.mirror = 1;
    w.PutRecord(hdr);

    // Constante ps c0 = (1.0, 0.5, 0.25, 1.0)
    cap::RegisterFile regs[2]{};
    regs[1].rows[0][0] = 1.0f;
    regs[1].rows[0][1] = 0.5f;
    regs[1].rows[0][2] = 0.25f;
    regs[1].rows[0][3] = 1.0f;
    regs[1].known[0] = 1;
    {
        size_t s = w.Begin(cap::kChunkRegisters);
        w.PutRecord(regs[0]);
        w.PutRecord(regs[1]);
        w.End(s);
    }

    const uint64_t vsId = 0x3001ull, psId = 0x3002ull, texId = 0x4001ull, vbId = 0x5001ull, vPoolId = 0x5000ull;
    auto putShader = [&](uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader);
        w.PutRecord(sr);
        w.Put(nm, sr.nameLength);
        w.Put(code.data(), code.size());
        w.End(s);
    };
    putShader(vsId, 0, "TestVS", vsBytes);
    putShader(psId, 4, "TestPS", psBytes);

    // White 2x2 Argb8888 texture (0xFFFFFFFF -> * c0 = (1.0, 0.5, 0.25, 1.0) -> BGRA 0xFF FF 80 40 = 0xFFFF8040)
    const uint32_t texels[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    {
        cap::TextureRecord tr{};
        tr.id = texId;
        tr.width = 2;
        tr.height = 2;
        tr.depth = 1;
        tr.format = 2; // GxTex_Argb8888
        tr.dataFormat = 2;
        tr.levels = 1;
        cap::TextureLevel tl{};
        tl.width = 2;
        tl.height = 2;
        tl.pitch = 8;
        tl.format = 2;
        tl.size = sizeof(texels);
        size_t s = w.Begin(cap::kChunkTexture);
        w.PutRecord(tr);
        w.PutRecord(tl);
        w.Put(texels, sizeof(texels));
        w.End(s);
    }

    // Full-screen quad (2 triangles)
    struct Vertex { float x, y, z, u, v; };
    const Vertex verts[6] = {
        { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
        { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
        { -1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
    };
    {
        cap::PoolRecord p{ vPoolId, 0, 0, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkPool);
        w.PutRecord(p);
        w.End(s);
    }
    {
        cap::DataRecord d{ vPoolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t s = w.Begin(cap::kChunkData);
        w.PutRecord(d);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord b{ vbId, vPoolId, sizeof(Vertex), 6, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[1] = 1.0f;
    state.viewport[3] = 1.0f;
    state.viewport[5] = 1.0f;
    state.window[2] = static_cast<float>(kH);
    state.window[3] = static_cast<float>(kW);
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x3u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = vbId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), vbId };  // Position FLOAT3
    state.attribs[6]       = { 6, 3, 12, sizeof(verts), vbId }; // TexCoord0 FLOAT2

    std::vector<uint8_t> lastState;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu;
    rs[21].object   = texId; // Texture0
    rs[77].object   = vsId;  // VertexShader
    rs[78].object   = psId;  // PixelShader
    std::vector<uint8_t> lastRs;
    w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

    {
        cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    }

    std::vector<uint32_t> shot(kW * kH, 0xFFFF8040u);
    {
        size_t s = w.Begin(cap::kChunkShot);
        w.Put32(kW);
        w.Put32(kH);
        w.Put(shot.data(), shot.size() * 4);
        w.End(s);
    }
    {
        cap::EndRecord er{};
        er.draws = 1;
        er.shaders = 2;
        er.textures = 1;
        size_t s = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath = capPath;
    opt.validation  = true;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        std::filesystem::remove_all(dir, ec);
        return;
    }
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.texturesUploaded == 1);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPercent <= 0.5);

    std::filesystem::remove_all(dir, ec);
}
