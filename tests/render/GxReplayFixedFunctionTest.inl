// Part of GxReplayTest.cpp: fixed-function states replayed on a quad (the texture matrix of a generated
// coordinate, the polygon offset as a depth bias).

namespace {
    /// One fixed-function capture (identity world, view and projection; a white 2x2 texture of four colours on
    /// stage 0, modulated by white vertices), drawn as @p draws, compared with a uniform @p expected image.
    struct FixedQuadCase {
        uint32_t texGen        = 0;      ///< GxRs_TexGen0
        uint32_t textureShader = 0;      ///< GxRs_TextureShader0
        float    tex0[16]      = {};     ///< GxXform_Tex0
        float    u = 0.0f, v = 0.0f;     ///< the vertices' coordinate set 0
        bool     depthPair     = false;  ///< a red quad at z 0.7 written first, then the textured one at z 0.7 + behind
        float    behind        = 0.0f;
        float    polygonOffset = 0.0f;   ///< GxRs_PolygonOffset of the textured quad
    };

    wxl::vulkan::render::GxReplayReport ReplayFixedQuad(const FixedQuadCase& c, uint32_t expected, const char* name)
    {
        constexpr uint32_t kW = 16, kH = 16;
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_texgen_test";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string capPath = (dir / (std::string(name) + ".gxcap")).string();

        cap::Writer     w;
        cap::FileHeader hdr{};
        hdr.magic = cap::kMagic, hdr.version = cap::kVersion, hdr.headerSize = sizeof(hdr), hdr.api = 1;
        hdr.width = kW, hdr.height = kH, hdr.engineFrame = 1, hdr.sessionFrames = 1, hdr.mirror = 1;
        w.PutRecord(hdr);

        // Texels (D3DCOLOR): (0,0) red, (1,0) green, (0,1) blue, (1,1) yellow.
        const uint32_t texels[4] = { 0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFF00u };
        const uint64_t texId = 0x4001ull, poolId = 0x5000ull, bufId = 0x5001ull, bufIdB = 0x5002ull;
        {
            cap::TextureRecord tr{};
            tr.id = texId, tr.width = 2, tr.height = 2, tr.depth = 1, tr.format = 2, tr.dataFormat = 2, tr.levels = 1;
            cap::TextureLevel tl{};
            tl.width = 2, tl.height = 2, tl.pitch = 8, tl.format = 2, tl.size = sizeof(texels);
            size_t s = w.Begin(cap::kChunkTexture);
            w.PutRecord(tr);
            w.PutRecord(tl);
            w.Put(texels, sizeof(texels));
            w.End(s);
        }

        struct Vertex { float x, y, z; uint32_t color; float u, v; };
        auto quad = [&](Vertex* q, float z, uint32_t color) {
            const float xy[6][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, -1 }, { 1, 1 }, { -1, 1 } };
            for (int i = 0; i < 6; i++) q[i] = { xy[i][0], xy[i][1], z, color, c.u, c.v };
        };
        Vertex verts[12];
        quad(verts, 0.7f, 0xFFFF0000u);
        quad(verts + 6, 0.7f + c.behind, 0xFFFFFFFFu);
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
            // The red quad (A) and the textured one (B), each its own buffer: a draw without indices starts at its
            // buffer (CGxDeviceD3d::Draw 0x006A3620 ignores the batch's start there).
            cap::BufferRecord a{ bufId, poolId, sizeof(Vertex), 6, 6 * sizeof(Vertex), 0 };
            cap::BufferRecord b{ bufIdB, poolId, sizeof(Vertex), 6, 6 * sizeof(Vertex), 6 * sizeof(Vertex) };
            for (const cap::BufferRecord& r : { a, b }) {
                size_t s = w.Begin(cap::kChunkBuffer);
                w.PutRecord(r);
                w.End(s);
            }
        }

        auto ident = [](cap::Matrix& m) {
            std::memset(&m, 0, sizeof(m));
            m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        };
        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(kH), state.window[3] = static_cast<float>(kW);
        ident(state.projection), ident(state.projNative), ident(state.xforms[8]), ident(state.xforms[9]), ident(state.xforms[10]);
        std::memcpy(state.xforms[0].m, c.tex0, sizeof(c.tex0));
        // ColorWrite | PolygonFill, and DepthTest | DepthWrite for the pair.
        state.appMasterEnables = (1u << 4) | (1u << 8) | (c.depthPair ? (1u << 2) | (1u << 3) : 0u);
        state.primVertexMask   = 0x1u | 0x10u | 0x40u;  // the attributes bound: position, colour 0, coordinate set 0
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };   // Position FLOAT3
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };  // Color0 D3DCOLOR
        state.attribs[6]       = { 6, 3, 16, sizeof(verts), bufId };  // TexCoord0 FLOAT2
        std::vector<uint8_t> lastState, lastRs;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        cap::RenderState rs[cap::kRenderStates]{};
        rs[16].words[0] = 0xFu;  // ColorWrite
        rs[85].words[0] = 1u;    // ColorMaterial
        rs[13].words[0] = c.depthPair ? 1u : 0u;  // DepthTest
        rs[15].words[0] = c.depthPair ? 1u : 0u;  // DepthWrite
        {
            size_t s = w.Begin(cap::kChunkClear);
            w.Put32(3);
            w.Put32(0xFF808080u);
            w.End(s);
        }
        if (c.depthPair) {
            w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w.Begin(cap::kChunkDraw);
            w.PutRecord(dr);
            w.End(s);
        }
        state.primVertexBuf = bufIdB;
        state.attribs[0].buffer = state.attribs[4].buffer = state.attribs[6].buffer = bufIdB;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        rs[21].object   = texId;            // Texture0
        rs[37].words[0] = 0;                // ColorOp0 Mod
        rs[45].words[0] = 0;                // AlphaOp0 Mod
        rs[53].words[0] = c.texGen;         // TexGen0
        rs[61].words[0] = c.textureShader;  // TextureShader0
        std::memcpy(&rs[0].words[0], &c.polygonOffset, 4);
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
            er.draws = c.depthPair ? 2 : 1, er.clears = 1, er.textures = 1;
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
        return wxl::vulkan::render::ReplayGxCapture(opt);
    }
} // namespace

TEST_CASE("a generated coordinate goes through the stage's texture matrix as CGxDeviceD3d::IXformSetTex makes it")
{
    // A box projection as ProjectTex::Render2d sets it: TexGen World, TextureShader 1, GxXform_Tex0 a matrix that sends
    // every camera-space position to (0.75, 0.25), the centre of the green texel. The generation matrix alone
    // would leave the generated position as the screen's (x, y): four colours.
    FixedQuadCase c;
    c.texGen = 2, c.textureShader = 1;
    c.tex0[12] = 0.75f, c.tex0[13] = 0.25f, c.tex0[15] = 1.0f;
    wxl::vulkan::render::GxReplayReport rep = ReplayFixedQuad(c, 0xFF00FF00u, "world");
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.fixedTexGenDraws == 1);
    CHECK(rep.diffPixels == 0);

    // Coordinates of the vertices with TextureShader 1 and no generation: D3DTTFF_COUNT2, the translation moved to the
    // third row. (0, 0) + (0.25, 0.75) is the centre of the blue texel.
    FixedQuadCase p;
    p.textureShader = 1;
    p.tex0[0] = p.tex0[5] = p.tex0[10] = p.tex0[15] = 1.0f;
    p.tex0[12] = 0.25f, p.tex0[13] = 0.75f;
    rep = ReplayFixedQuad(p, 0xFF0000FFu, "count2");
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.fixedTexGenDraws == 0);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("GxRs_PolygonOffset is a depth, as D3DRS_DEPTHBIAS")
{
    // The textured quad 200 steps of D24 behind the red one, pulled in front by the offset of ProjectTexRender2d
    // (0.4 * 2 * 3.0518044e-05, about 410 steps): it wins. Without the offset, the red one stays.
    FixedQuadCase c;
    c.tex0[0] = c.tex0[5] = c.tex0[10] = c.tex0[15] = 1.0f;
    c.u = 0.75f, c.v = 0.25f;
    c.depthPair     = true;
    c.behind        = 200.0f / 16777216.0f;
    c.polygonOffset = 0.4f * 2.0f * 3.0518044e-05f;
    wxl::vulkan::render::GxReplayReport rep = ReplayFixedQuad(c, 0xFF00FF00u, "bias");
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.diffPixels == 0);

    c.polygonOffset = 0.0f;
    rep             = ReplayFixedQuad(c, 0xFFFF0000u, "nobias");
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.diffPixels == 0);
}
