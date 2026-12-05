// Part of GxReplayTest.cpp: shader constant rows uploaded exactly as needed and grown on demand.

TEST_CASE("exact floatRows register uploads allocate only needed rows and grow safely on demand")
{
    constexpr uint32_t kW = 32, kH = 32;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_registers_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "partial_regs.gxcap").string();

    using namespace wxl::vulkan::render::tests;
    // Pass-through VS reading no c# registers (floatRows == 0 -> clamped to 1 row = 16 B).
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });

    // Three PS shaders reading c15 (16 rows = 256 B), c0 (1 row = 16 B), and c31 (32 rows = 512 B).
    auto makeConstPs = [](uint32_t reg) {
        Program ps(true);
        ps.Op(kDx9Mov, { Dst(OC, 0), Src(C, reg) });
        return ps.Bytes();
    };
    const std::vector<uint8_t> vsBytes   = vs.Bytes();
    const std::vector<uint8_t> ps16Bytes = makeConstPs(15);
    const std::vector<uint8_t> ps1Bytes  = makeConstPs(0);
    const std::vector<uint8_t> ps32Bytes = makeConstPs(31);

    cap::Writer     w;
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

    cap::RegisterFile regs[2]{};
    SetRow(regs[1], 0, 0.25f, 0.5f, 0.75f, 1.0f);  // -> 0xFF4080BF
    SetRow(regs[1], 15, 1.0f, 0.5f, 0.0f, 1.0f);   // -> 0xFFFF8000
    SetRow(regs[1], 31, 0.0f, 1.0f, 0.5f, 1.0f);   // -> 0xFF00FF80
    {
        size_t s = w.Begin(cap::kChunkRegisters);
        w.PutRecord(regs[0]);
        w.PutRecord(regs[1]);
        w.End(s);
    }

    const uint64_t vsId = 0x6001ull, ps16Id = 0x6002ull, ps1Id = 0x6003ull, ps32Id = 0x6004ull;
    const uint64_t vPoolId = 0x6100ull, vbId = 0x6101ull;
    auto putShader = [&](uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader);
        w.PutRecord(sr);
        w.Put(nm, sr.nameLength);
        w.Put(code.data(), code.size());
        w.End(s);
    };
    putShader(vsId, 0, "RegVS", vsBytes);
    putShader(ps16Id, 4, "RegPS16", ps16Bytes);
    putShader(ps1Id, 4, "RegPS1", ps1Bytes);
    putShader(ps32Id, 4, "RegPS32", ps32Bytes);

    // Three non-overlapping vertical strips: [0..8), [8..16), [16..32) in pixel X.
    struct Vertex { float x, y, z; };
    const Vertex verts[18] = {
        // Strip 0: x in [-1.0, -0.5] -> pixels [0..8)
        { -1.0f, -1.0f, 0.5f }, { -0.5f, -1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f },
        { -1.0f, -1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f }, { -1.0f,  1.0f, 0.5f },
        // Strip 1: x in [-0.5,  0.0] -> pixels [8..16)
        { -0.5f, -1.0f, 0.5f }, {  0.0f, -1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f },
        { -0.5f, -1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f },
        // Strip 2: x in [ 0.0,  1.0] -> pixels [16..32)
        {  0.0f, -1.0f, 0.5f }, {  1.0f, -1.0f, 0.5f }, {  1.0f,  1.0f, 0.5f },
        {  0.0f, -1.0f, 0.5f }, {  1.0f,  1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f },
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
        cap::BufferRecord b{ vbId, vPoolId, sizeof(Vertex), 18, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[1]      = 1.0f;
    state.viewport[3]      = 1.0f;
    state.viewport[5]      = 1.0f;
    state.window[2]        = static_cast<float>(kH);
    state.window[3]        = static_cast<float>(kW);
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x1u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = vbId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), vbId };
    std::vector<uint8_t> lastState, lastRs;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu;
    rs[77].object   = vsId;

    auto drawStrip = [&](uint64_t psId, uint32_t startVert) {
        rs[78].object = psId;
        w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        cap::DrawRecord dr{ 3, startVert, 6, startVert, startVert + 5, 0 };
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    };
    // Draw 1: ps16 (allocates VS 16B + PS 256B = 272B)
    // Draw 2: ps1  (reuses VS + PS 256B -> 0B allocated)
    // Draw 3: ps32 (reuses VS, grows PS 256B -> 512B allocated)
    drawStrip(ps16Id, 0);
    drawStrip(ps1Id, 6);
    drawStrip(ps32Id, 12);

    std::vector<uint32_t> shot(static_cast<size_t>(kW) * kH);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            shot[static_cast<size_t>(y) * kW + x] = (x < 8) ? 0xFFFF8000u : (x < 16) ? 0xFF4080BFu : 0xFF00FF80u;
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
        er.draws   = 3;
        er.shaders = 4;
        size_t s = w.Begin(cap::kChunkEnd);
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
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        std::filesystem::remove_all(dir, ec);
        return;
    }
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.drawsExecuted == 3);
    CHECK(rep.registerBytesAllocated == 16u + 256u + 512u);
    REQUIRE(rep.hasReference);
    CHECK(rep.maxChannelDiff <= 1);
    CHECK(rep.diffPixels == 0);

    std::filesystem::remove_all(dir, ec);
}
