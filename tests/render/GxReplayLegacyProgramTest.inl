// Part of GxReplayTest.cpp: shader model 1 to 3 programs translated by TranslateDx9 and replayed on a quad.

TEST_CASE("TranslateDx9 supports ps_2_0 (t#, v#, s#, lrp, oC#)")
{
    // FFXGlow ps_2_0 tokens : def c0, dcl t0.xy, dcl t1.xy, dcl v0, dcl_2d s0..s1, texld, lrp, mul, mad, mov r0.w, mov oC0
    static constexpr uint32_t kFfxGlowPs20[] = {
        0xffff0200u, 0x05000051u, 0xa00f0000u, 0x3f800000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x0200001fu, 0x80000000u, 0xb0030000u, 0x0200001fu, 0x80000000u, 0xb0030001u,
        0x0200001fu, 0x80000000u, 0x900f0000u, 0x0200001fu, 0x90000000u, 0xa00f0800u,
        0x0200001fu, 0x90000000u, 0xa00f0801u, 0x03000042u, 0x800f0000u, 0xb0e40000u, 0xa0e40800u,
        0x03000042u, 0x800f0001u, 0xb0e40001u, 0xa0e40801u, 0x04000012u, 0x80070002u, 0x90aa0000u,
        0x80e40001u, 0x80e40000u, 0x03000005u, 0x80070000u, 0x80e40001u, 0x80e40001u,
        0x04000004u, 0x80070000u, 0x80e40000u, 0x90ff0000u, 0x80e40002u, 0x02000001u,
        0x80080000u, 0xa0000000u, 0x02000001u, 0x800f0800u, 0x80e40000u, 0x0000ffffu,
    };

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE(wxl::vulkan::render::legacy::DecodeDx9(reinterpret_cast<const uint8_t*>(kFfxGlowPs20), sizeof(kFfxGlowPs20), prog, &err));
    CHECK(prog.stage == wxl::vulkan::render::legacy::Dx9Stage::Pixel);
    CHECK(prog.major == 2);

    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err));
    CHECK(!spv.spirv.empty());
    CHECK((spv.samplers & 3u) == 3u);
    CHECK((spv.colorTargets & 1u) == 1u);

    // The same program without the alpha test has no instruction that may drop the pixel (it has no texkill).
    auto demotes = [](const std::vector<uint32_t>& words) {
        size_t count = 0;
        for (size_t at = 5; at < words.size() && (words[at] >> 16); at += words[at] >> 16)
            count += (words[at] & 0xFFFFu) == 5380u;  // OpDemoteToHelperInvocation
        return count;
    };
    wxl::vulkan::render::legacy::Dx9Translation withoutTest;
    wxl::vulkan::render::legacy::Dx9TranslateOptions options;
    options.alphaTest = false;
    REQUIRE(wxl::vulkan::render::legacy::TranslateDx9(prog, withoutTest, &err, options));
    CHECK(demotes(spv.spirv) == 1);
    CHECK(demotes(withoutTest.spirv) == 0);
    CHECK(withoutTest.colorTargets == spv.colorTargets);
}

TEST_CASE("TranslateDx9 supports the interface mask programs (vs_3_0 and ps_3_0)")
{
    // wxl-interface-extended's MaskedTexture.hlsl, as fxc 10.1 compiles it (VertexMain vs_3_0, PixelMain ps_3_0): without a
    // Direct3D 9 device the extension hands them to the client's device as bytecode in their CGxShader records.
    static constexpr uint8_t kVs[] = {
        0, 3, 254, 255, 254, 255, 32, 0, 67, 84, 65, 66, 28, 0, 0, 0,
        83, 0, 0, 0, 0, 3, 254, 255, 1, 0, 0, 0, 28, 0, 0, 0,
        0, 129, 0, 0, 76, 0, 0, 0, 48, 0, 0, 0, 2, 0, 0, 0,
        4, 0, 2, 0, 60, 0, 0, 0, 0, 0, 0, 0, 99, 95, 116, 114,
        97, 110, 115, 102, 111, 114, 109, 0, 1, 0, 3, 0, 1, 0, 4, 0,
        4, 0, 0, 0, 0, 0, 0, 0, 118, 115, 95, 51, 95, 48, 0, 77,
        105, 99, 114, 111, 115, 111, 102, 116, 32, 40, 82, 41, 32, 72, 76, 83,
        76, 32, 83, 104, 97, 100, 101, 114, 32, 67, 111, 109, 112, 105, 108, 101,
        114, 32, 49, 48, 46, 49, 0, 171, 81, 0, 0, 5, 4, 0, 15, 160,
        0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        31, 0, 0, 2, 0, 0, 0, 128, 0, 0, 15, 144, 31, 0, 0, 2,
        3, 0, 0, 128, 1, 0, 15, 144, 31, 0, 0, 2, 10, 0, 0, 128,
        2, 0, 15, 144, 31, 0, 0, 2, 5, 0, 0, 128, 3, 0, 15, 144,
        31, 0, 0, 2, 5, 0, 1, 128, 4, 0, 15, 144, 31, 0, 0, 2,
        0, 0, 0, 128, 0, 0, 15, 224, 31, 0, 0, 2, 10, 0, 0, 128,
        1, 0, 15, 224, 31, 0, 0, 2, 5, 0, 0, 128, 2, 0, 3, 224,
        31, 0, 0, 2, 5, 0, 1, 128, 3, 0, 3, 224, 31, 0, 0, 2,
        5, 0, 2, 128, 4, 0, 7, 224, 4, 0, 0, 4, 0, 0, 15, 128,
        0, 0, 36, 144, 4, 0, 64, 160, 4, 0, 21, 160, 9, 0, 0, 3,
        0, 0, 1, 224, 0, 0, 228, 128, 0, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 2, 224, 0, 0, 228, 128, 1, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 4, 224, 0, 0, 228, 128, 2, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 8, 224, 0, 0, 228, 128, 3, 0, 228, 160, 1, 0, 0, 2,
        1, 0, 15, 224, 2, 0, 228, 144, 1, 0, 0, 2, 2, 0, 3, 224,
        3, 0, 228, 144, 1, 0, 0, 2, 3, 0, 3, 224, 4, 0, 228, 144,
        1, 0, 0, 2, 4, 0, 7, 224, 1, 0, 228, 144, 255, 255, 0, 0,
    };
    static constexpr uint8_t kPs[] = {
        0, 3, 255, 255, 254, 255, 43, 0, 67, 84, 65, 66, 28, 0, 0, 0,
        127, 0, 0, 0, 0, 3, 255, 255, 2, 0, 0, 0, 28, 0, 0, 0,
        0, 129, 0, 0, 120, 0, 0, 0, 68, 0, 0, 0, 3, 0, 1, 0,
        1, 0, 6, 0, 76, 0, 0, 0, 0, 0, 0, 0, 92, 0, 0, 0,
        3, 0, 0, 0, 1, 0, 2, 0, 104, 0, 0, 0, 0, 0, 0, 0,
        115, 95, 109, 97, 115, 107, 0, 171, 4, 0, 12, 0, 1, 0, 1, 0,
        1, 0, 0, 0, 0, 0, 0, 0, 115, 95, 116, 101, 120, 116, 117, 114,
        101, 0, 171, 171, 4, 0, 12, 0, 1, 0, 1, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 112, 115, 95, 51, 95, 48, 0, 77, 105, 99, 114, 111,
        115, 111, 102, 116, 32, 40, 82, 41, 32, 72, 76, 83, 76, 32, 83, 104,
        97, 100, 101, 114, 32, 67, 111, 109, 112, 105, 108, 101, 114, 32, 49, 48,
        46, 49, 0, 171, 81, 0, 0, 5, 0, 0, 15, 160, 135, 22, 153, 62,
        162, 69, 22, 63, 213, 120, 233, 61, 0, 0, 128, 63, 81, 0, 0, 5,
        1, 0, 15, 160, 0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 31, 0, 0, 2, 10, 0, 0, 128, 0, 0, 15, 144,
        31, 0, 0, 2, 5, 0, 0, 128, 1, 0, 3, 144, 31, 0, 0, 2,
        5, 0, 1, 128, 2, 0, 3, 144, 31, 0, 0, 2, 5, 0, 2, 128,
        3, 0, 7, 144, 31, 0, 0, 2, 0, 0, 0, 144, 0, 8, 15, 160,
        31, 0, 0, 2, 0, 0, 0, 144, 1, 8, 15, 160, 66, 0, 0, 3,
        0, 0, 15, 128, 1, 0, 228, 144, 0, 8, 228, 160, 5, 0, 0, 3,
        1, 0, 15, 128, 0, 0, 228, 128, 0, 0, 228, 144, 8, 0, 0, 3,
        0, 0, 8, 128, 1, 0, 228, 128, 0, 0, 228, 160, 4, 0, 0, 4,
        0, 0, 7, 128, 0, 0, 228, 128, 0, 0, 228, 145, 0, 0, 255, 128,
        4, 0, 0, 4, 0, 8, 7, 128, 3, 0, 170, 144, 0, 0, 228, 128,
        1, 0, 228, 128, 2, 0, 0, 3, 0, 0, 3, 128, 0, 0, 255, 160,
        2, 0, 228, 145, 88, 0, 0, 4, 0, 0, 3, 128, 0, 0, 228, 128,
        1, 0, 0, 160, 1, 0, 85, 160, 88, 0, 0, 4, 0, 0, 3, 128,
        2, 0, 228, 144, 0, 0, 228, 128, 1, 0, 85, 160, 66, 0, 0, 3,
        2, 0, 15, 128, 3, 0, 228, 144, 1, 8, 228, 160, 5, 0, 0, 3,
        0, 0, 1, 128, 0, 0, 0, 128, 2, 0, 255, 128, 5, 0, 0, 3,
        0, 0, 1, 128, 0, 0, 85, 128, 0, 0, 0, 128, 5, 0, 0, 3,
        0, 8, 8, 128, 0, 0, 0, 128, 1, 0, 255, 128, 255, 255, 0, 0,
    };

    for (const auto& [bytes, size, stage] : { std::tuple{ kVs, sizeof(kVs), wxl::vulkan::render::legacy::Dx9Stage::Vertex },
                                               std::tuple{ kPs, sizeof(kPs), wxl::vulkan::render::legacy::Dx9Stage::Pixel } })
    {
        wxl::vulkan::render::legacy::Dx9Program prog;
        std::string                    err;
        REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(bytes, size, prog, &err), err);
        CHECK(prog.stage == stage);
        CHECK(prog.major == 3);
        wxl::vulkan::render::legacy::Dx9Translation spv;
        REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
        CHECK(!spv.spirv.empty());
        if (stage == wxl::vulkan::render::legacy::Dx9Stage::Pixel) CHECK((spv.samplers & 3u) == 3u);
    }
}

namespace {
    /// A 2x2 Argb8888 texture bound at a stage.
    struct StageTexture {
        uint32_t stage;
        uint32_t texels[4];  ///< row 0 then row 1
    };

    /// A full-screen quad (position, texture coordinate 0 at 0.5, 0.5) drawn by @p vs and @p ps with @p regs
    /// (vertex, pixel) and @p textures, replayed against a D3D9 shot of one colour, @p expected (BGRA).
    wxl::vulkan::render::GxReplayReport ReplayLegacyQuad(const char* name, const std::vector<uint8_t>& vsBytes, const std::vector<uint8_t>& psBytes,
                                                const cap::RegisterFile (&regs)[2], std::initializer_list<StageTexture> textures, uint32_t expected)
    {
        constexpr uint32_t kW = 16;
        constexpr uint32_t kH = 16;
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / (std::string("wxl_host_gxreplay_") + name);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        const std::string capPath = (dir / "legacy.gxcap").string();

        cap::Writer w;
        cap::FileHeader hdr{};
        hdr.magic = cap::kMagic;
        hdr.version = cap::kVersion;
        hdr.headerSize = sizeof(hdr);
        hdr.api = 1;
        hdr.width = kW;
        hdr.height = kH;
        hdr.engineFrame = 1;
        hdr.sessionFrames = 1;
        hdr.mirror = 1;
        w.PutRecord(hdr);
        {
            size_t s = w.Begin(cap::kChunkRegisters);
            w.PutRecord(regs[0]);
            w.PutRecord(regs[1]);
            w.End(s);
        }

        const uint64_t vsId = 0x3001ull, psId = 0x3002ull, vbId = 0x5001ull, vPoolId = 0x5000ull;
        auto putShader = [&](uint64_t id, int32_t target, const char* label, const std::vector<uint8_t>& code) {
            cap::ShaderRecord sr{ id, target, {}, static_cast<uint32_t>(std::strlen(label)), static_cast<uint32_t>(code.size()) };
            size_t s = w.Begin(cap::kChunkShader);
            w.PutRecord(sr);
            w.Put(label, sr.nameLength);
            w.Put(code.data(), code.size());
            w.End(s);
        };
        putShader(vsId, 0, "LegacyVS", vsBytes);
        putShader(psId, 4, "LegacyPS", psBytes);

        cap::RenderState rs[cap::kRenderStates]{};
        rs[16].words[0] = 0xFu;
        rs[77].object = vsId;
        rs[78].object = psId;
        uint32_t textureCount = 0;

        for (const StageTexture& texture : textures) {
            cap::TextureRecord tr{};
            tr.id = 0x4001ull + texture.stage;
            tr.width = 2;
            tr.height = 2;
            tr.depth = 1;
            tr.format = 2;  // GxTex_Argb8888
            tr.dataFormat = 2;
            tr.levels = 1;
            cap::TextureLevel tl{};
            tl.width = 2;
            tl.height = 2;
            tl.pitch = 8;
            tl.format = 2;
            tl.size = sizeof(texture.texels);
            size_t s = w.Begin(cap::kChunkTexture);
            w.PutRecord(tr);
            w.PutRecord(tl);
            w.Put(texture.texels, sizeof(texture.texels));
            w.End(s);
            rs[21 + texture.stage].object = tr.id;  // Texture0 + stage
            textureCount++;
        }

        struct Vertex { float x, y, z, u, v; };
        const Vertex verts[6] = {
            { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, 1.0f, 0.5f, 0.5f, 0.5f },
            { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, 1.0f, 0.5f, 0.5f, 0.5f }, { -1.0f, 1.0f, 0.5f, 0.5f, 0.5f },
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
        state.primVertexMask = 0x3u;
        state.primVertexSize = sizeof(Vertex);
        state.primVertexBuf = vbId;
        state.attribs[0] = { 0, 4, 0, sizeof(verts), vbId };   // Position FLOAT3
        state.attribs[6] = { 6, 3, 12, sizeof(verts), vbId };  // TexCoord0 FLOAT2
        std::vector<uint8_t> lastState;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        std::vector<uint8_t> lastRs;
        w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w.Begin(cap::kChunkDraw);
            w.PutRecord(dr);
            w.End(s);
        }

        std::vector<uint32_t> shot(kW * kH, expected);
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
            er.textures = textureCount;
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
        opt.validation = true;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        std::filesystem::remove_all(dir, ec);
        return rep;
    }

    /// vs_2_0 of the legacy quad tests: oPos = v0, oT0 = v1, oT1 = c1, oD0 = c0, oFog = c2.x, oPts = c2.y.
    std::vector<uint8_t> LegacyVertexProgram() {
        using namespace wxl::vulkan::render::tests;
        Program vs(false, 2, 0);
        vs.Dcl(kUsagePosition, 0, Dst(V, 0));
        vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
        vs.Op(kDx9Mov, { Dst(RASTOUT, 0), Src(V, 0) });                // oPos
        vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 1) });                      // oT0
        vs.Op(kDx9Mov, { Dst(O, 1), Src(C, 1) });                      // oT1
        vs.Op(kDx9Mov, { Dst(ATTROUT, 0), Src(C, 0) });                // oD0
        vs.Op(kDx9Mov, { Dst(RASTOUT, 1), Src(C, 2, Swz(0, 0, 0, 0)) }); // oFog
        vs.Op(kDx9Mov, { Dst(RASTOUT, 2), Src(C, 2, Swz(1, 1, 1, 1)) }); // oPts
        return vs.Bytes();
    }
}

TEST_CASE("TranslateDx9 translates vs_2_0 (oPos, oFog, oPts, oD#, oT#) and refuses vs_1_1")
{
    const std::vector<uint8_t> bytes = LegacyVertexProgram();
    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(bytes.data(), bytes.size(), prog, &err), err);
    CHECK(prog.major == 2);
    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
    CHECK(spv.writesPointSize);
    CHECK(spv.inputs == ((1u << RENDER_DX9_INPUT_POSITION) | (1u << RENDER_DX9_INPUT_TEXCOORD0)));

    // vs_1_1 has no instruction length to decode by.
    const uint32_t vs11[] = { 0xFFFE0101u, 0x00000001u, 0x800F0000u, 0x90E40000u, 0x0000FFFFu };
    CHECK_FALSE(wxl::vulkan::render::legacy::DecodeDx9(reinterpret_cast<const uint8_t*>(vs11), sizeof(vs11), prog, &err));
}

TEST_CASE("vs_2_0 and ps_1_1: tex, texcoord, modifiers, co-issue, v# and c# bounds")
{
    using namespace wxl::vulkan::render::tests;
    // ps_1_1, tokens without length; the expected colour is worked out in the comments.
    Program ps(true, 1, 1);
    ps.Def(0, 0.5f, 0.25f, 2.0f, -3.0f);                          // c0 read as (0.5, 0.25, 1, -1): -1..+1
    ps.Def(1, 0.0f, 0.0f, 0.0f, 0.5f);
    ps.Op(kDx9Tex, { Dst(T, 0) });                                  // t0 = (0.8, 0.4, 0.2, 1)
    ps.Op(kDx9TexCoord, { Dst(T, 1) });                             // set 1 (-0.25, 0.75, 1.5, 0) -> (0, 0.75, 1, 1)
    ps.Op(kDx9Mul, { Dst(R, 0), Src(T, 0), Src(V, 0) });            // v0 (0.5, 2, -1, 0.75) read as (0.5, 1, 0, 0.75): r0 = (0.4, 0.4, 0, 0.75)
    ps.Op(kDx9Add, { Shifted(Dst(R, 1), 15), Src(R, 0), Src(C, 0, kXyzw, kSrcBias) });  // r1 = (0.2, 0.075, 0.25, -0.375)
    ps.Op(kDx9Mad, { Dst(R, 0, 0x7), Src(T, 1), Src(R, 1, kXyzw, kSrcComplement), Src(R, 0) });  // r0.rgb = (0.4, 1.09375, 0.75)
    ps.CoIssue(kDx9Add, { Dst(R, 0, 0x8), Src(R, 0, Swz(2, 2, 2, 2)), Src(C, 1, Swz(3, 3, 3, 3)) });  // r0.a = r0.b before the pair (0) + 0.5
    ps.Op(kDx9Mul, { Dst(R, 0, 0x7), Src(R, 0), Src(R, 0, Swz(3, 3, 3, 3)) });  // (0.2, 0.546875, 0.375): 51, 139, 96
    const std::vector<uint8_t> psBytes = ps.Bytes();

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(psBytes.data(), psBytes.size(), prog, &err), err);
    CHECK(prog.major == 1);
    CHECK(prog.instructions.size() == 9);
    CHECK(prog.instructions[7].coissue);

    cap::RegisterFile regs[2]{};
    SetRow(regs[0], 0, 0.5f, 2.0f, -1.0f, 0.75f);
    SetRow(regs[0], 1, -0.25f, 0.75f, 1.5f, 0.0f);
    SetRow(regs[0], 2, 0.3f, 4.0f, 0.0f, 0.0f);
    const uint32_t solid = 0xFFCC6633u;  // A 1, R 0.8, G 0.4, B 0.2
    const wxl::vulkan::render::GxReplayReport rep = ReplayLegacyQuad("ps11", LegacyVertexProgram(), psBytes, regs, { { 0, { solid, solid, solid, solid } } }, 0xFF338B60u);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("vs_2_0 and ps_1_4: texld, texcrd _dw, phase, dependent read, _x2")
{
    using namespace wxl::vulkan::render::tests;
    Program ps(true, 1, 4);
    ps.Def(0, 0.1f, 0.05f, 0.2f, 0.0f);                                        // _x2: (0.2, 0.1, 0.4)
    ps.Op(kDx9Tex, { Dst(R, 0), Src(T, 0) });                                   // texld r0, t0: stage 0 = (0.8, 0.4, 0.2, 1)
    ps.Op(kDx9TexCoord, { Dst(R, 1, 0x7), Src(T, 1, Swz(0, 1, 3, 3), kSrcDivideW) });  // texcrd r1.rgb, t1_dw.xyw: (0.5, 1.5) / 2
    ps.Phase();
    ps.Op(kDx9Tex, { Dst(R, 3), Src(R, 1) });                                   // texld r3, r1: stage 3 at (0.25, 0.75) = texel (0, 1)
    ps.Op(kDx9Mul, { Dst(R, 0, 0x7), Src(R, 0), Src(R, 3) });                   // (0.48, 0.08, 0.2)
    ps.CoIssue(kDx9Mov, { Dst(R, 0, 0x8), Src(C, 0, Swz(2, 2, 2, 2)) });
    ps.Op(kDx9Mad, { Dst(R, 0, 0x7), Src(R, 0), Src(V, 0), Src(C, 0, kXyzw, kSrcX2) });  // v0 (0.5, 1, 0): (0.44, 0.18, 0.4): 112, 46, 102
    const std::vector<uint8_t> psBytes = ps.Bytes();

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(psBytes.data(), psBytes.size(), prog, &err), err);
    CHECK(prog.instructions[3].opcode == wxl::vulkan::render::legacy::kDx9Phase);
    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
    CHECK(spv.samplers == ((1u << 0) | (1u << 3)));
    CHECK(spv.colorTargets == 1u);

    cap::RegisterFile regs[2]{};
    SetRow(regs[0], 0, 0.5f, 2.0f, -1.0f, 0.75f);
    SetRow(regs[0], 1, 0.5f, 1.5f, 9.0f, 2.0f);
    SetRow(regs[0], 2, 0.3f, 4.0f, 0.0f, 0.0f);
    const uint32_t solid = 0xFFCC6633u;
    const uint32_t black = 0xFF000000u;
    const wxl::vulkan::render::GxReplayReport rep = ReplayLegacyQuad("ps14", LegacyVertexProgram(), psBytes, regs,
        { { 0, { solid, solid, solid, solid } }, { 3, { black, black, 0xFF9933FFu, black } } }, 0xFF702E66u);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPixels == 0);
}
