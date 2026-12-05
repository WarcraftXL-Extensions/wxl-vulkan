// Part of GxReplayTest.cpp: the live session (its ring between the two processes, the shared image and
// its resize).

TEST_CASE("GxSession SPSC ring wrap-around and wakeup closed")
{
    namespace gm = wxl::host::protocol::gxsession;

    auto ctrl = std::make_unique<gm::StreamControl>();
    gm::InitStream(*ctrl);
    std::vector<uint8_t> ring(gm::kStreamDataBytes, 0);

    HANDLE dataEv  = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE spaceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    REQUIRE(dataEv != nullptr);
    REQUIRE(spaceEv != nullptr);

    constexpr size_t kTotalBytes = (gm::kStreamDataBytes) + (8u << 20); // 40 MiB (> 32 MiB -> wrap complet)
    std::vector<uint8_t> expected(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) expected[i] = static_cast<uint8_t>((i * 131u) ^ (i >> 9));

    std::vector<uint8_t> received(kTotalBytes, 0);
    bool                 readOk = false;

    std::thread reader([&] {
        size_t at = 0;
        while (at < kTotalBytes)
        {
            const uint32_t chunk = static_cast<uint32_t>((std::min<size_t>)(999983u, kTotalBytes - at));
            if (!gm::ReadRing(*ctrl, ring.data(), dataEv, spaceEv, received.data() + at, chunk)) return;
            at += chunk;
        }
        readOk = true;
    });

    size_t sent = 0;
    while (sent < kTotalBytes)
    {
        const uint32_t chunk = static_cast<uint32_t>((std::min<size_t>)(1500007u, kTotalBytes - sent));
        REQUIRE(gm::WriteRing(*ctrl, ring.data(), dataEv, spaceEv, expected.data() + sent, chunk, 5000));
        sent += chunk;
    }
    reader.join();
    CHECK(readOk);
    CHECK(std::memcmp(expected.data(), received.data(), kTotalBytes) == 0);

    // Check of the immediate wake-up on close.
    bool closedRead = true;
    std::thread blocked([&] {
        uint32_t tmp = 0;
        closedRead   = gm::ReadRing(*ctrl, ring.data(), dataEv, spaceEv, &tmp, sizeof(tmp));
    });
    Sleep(20);
    wxl::host::transport::StoreRelease(ctrl->closed, 1u);
    SetEvent(dataEv);
    blocked.join();
    CHECK_FALSE(closedRead);

    CloseHandle(dataEv);
    CloseHandle(spaceEv);
}

TEST_CASE("GxSession SharedImage + Resize keeps caches and draws")
{
    wxl::vulkan::render::ProbeOptions opt;
    opt.validation = true;
    auto ctxRes    = wxl::vulkan::render::Context::Create(opt, wxl::vulkan::render::Logger{});
    if (!ctxRes) {
        MESSAGE("No compatible Vulkan GPU: ", ctxRes.Failure().what);
        return;
    }
    auto& ctx = *ctxRes.Value();
    const uint64_t luid64 = ctx.Start().chosen.luid;
    const bool     useKm  = ctx.Start().chosen.caps.win32KeyedMutex;

    IDXGIFactory1* factory = nullptr;
    REQUIRE(SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))));
    IDXGIAdapter1* chosen = nullptr;
    for (UINT i = 0;; i++) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        a->GetDesc1(&desc);
        const uint64_t aLuid = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) |
                               desc.AdapterLuid.LowPart;
        if (aLuid == luid64 && !chosen) chosen = a;
        else a->Release();
    }
    if (!chosen) {
        factory->Release();
        MESSAGE("DXGI adapter LUID missing");
        return;
    }

    ID3D11Device*        d3d     = nullptr;
    ID3D11DeviceContext* d3dCtx  = nullptr;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(chosen, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                        &d3d, nullptr, &d3dCtx)));
    chosen->Release();
    factory->Release();
    if (const char* gap = useKm ? wxl::host::test::KeyedMutexGap(d3d) : nullptr) {
        d3dCtx->Release();
        d3d->Release();
        MESSAGE("skipped: the GPU shares through keyed mutexes and this D3D11 has none that work (", std::string(gap), ")");
        return;
    }

    struct SharedPair {
        ID3D11Texture2D* tex[2]   = {};
        IDXGIKeyedMutex* mtx[2]   = {};
        HANDLE           dup[2]   = {};
        ID3D11Texture2D* probe    = nullptr;
        void             Release() {
            for (int i = 0; i < 2; i++) {
                if (mtx[i]) { mtx[i]->Release(); mtx[i] = nullptr; }
                if (tex[i]) { tex[i]->Release(); tex[i] = nullptr; }
                if (dup[i]) { CloseHandle(dup[i]); dup[i] = nullptr; }
            }
            if (probe) { probe->Release(); probe = nullptr; }
        }
    };

    auto makePair = [&](uint32_t w, uint32_t h, SharedPair& out) {
        out.Release();
        for (int i = 0; i < 2; i++) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width            = w;
            td.Height           = h;
            td.MipLevels        = 1;
            td.ArraySize        = 1;
            td.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            td.MiscFlags        = D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
                                  (useKm ? D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX : D3D11_RESOURCE_MISC_SHARED);
            REQUIRE(SUCCEEDED(d3d->CreateTexture2D(&td, nullptr, &out.tex[i])));
            if (useKm) REQUIRE(SUCCEEDED(out.tex[i]->QueryInterface(__uuidof(IDXGIKeyedMutex), reinterpret_cast<void**>(&out.mtx[i]))));
            IDXGIResource1* res = nullptr;
            REQUIRE(SUCCEEDED(out.tex[i]->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&res))));
            HANDLE nt = nullptr;
            REQUIRE(SUCCEEDED(res->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt)));
            res->Release();
            REQUIRE(DuplicateHandle(GetCurrentProcess(), nt, GetCurrentProcess(), &out.dup[i], 0, FALSE, DUPLICATE_SAME_ACCESS));
            CloseHandle(nt);
        }
        D3D11_TEXTURE2D_DESC pd{};
        pd.Width            = 4;
        pd.Height           = 4;
        pd.MipLevels        = 1;
        pd.ArraySize        = 1;
        pd.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
        pd.SampleDesc.Count = 1;
        pd.Usage            = D3D11_USAGE_STAGING;
        pd.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(d3d->CreateTexture2D(&pd, nullptr, &out.probe)));
    };

    SharedPair pair;
    makePair(64, 64, pair);

    wxl::vulkan::render::GxSessionDesc mdesc;
    mdesc.width            = 64;
    mdesc.height           = 64;
    mdesc.keyedMutex       = useKm;
    mdesc.sharedHandles[0] = pair.dup[0];
    mdesc.sharedHandles[1] = pair.dup[1];
    pair.dup[0]            = nullptr;
    pair.dup[1]            = nullptr;

    auto sessRes = wxl::vulkan::render::GxSession::Create(ctx, mdesc);
    REQUIRE(sessRes);
    auto& sess = *sessRes.Value();

    using namespace wxl::vulkan::render::tests;
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(O, 1));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });
    vs.Op(kDx9Mov, { Dst(O, 1), Src(V, 1) });
    Program ps(true);
    ps.Op(kDx9Mov, { Dst(OC, 0), Src(C, 0) });
    const std::vector<uint8_t> vsBytes = vs.Bytes(), psBytes = ps.Bytes();

    struct Vertex { float x, y, z, u, v; };
    const Vertex verts[6] = {
        { -1.0f, -1.0f, 0.5f, 0.0f, 0.0f }, {  1.0f, -1.0f, 0.5f, 1.0f, 0.0f }, {  1.0f,  1.0f, 0.5f, 1.0f, 1.0f },
        { -1.0f, -1.0f, 0.5f, 0.0f, 0.0f }, {  1.0f,  1.0f, 0.5f, 1.0f, 1.0f }, { -1.0f,  1.0f, 0.5f, 0.0f, 1.0f },
    };

    cap::StreamState st;
    auto feedChunks = [&](const cap::Writer& cw) {
        const auto& b   = cw.Bytes();
        size_t      at  = 0;
        bool        end = false;
        while (at + sizeof(cap::ChunkHeader) <= b.size()) {
            cap::ChunkHeader ch{};
            std::memcpy(&ch, b.data() + at, sizeof(ch));
            at += sizeof(ch);
            REQUIRE(at + ch.size <= b.size());
            std::string ce;
            REQUIRE(cap::ReadChunk(ch, b.data() + at, st, sess.Sink(), end, &ce));
            at += (ch.size + 3u) & ~3u;
        }
    };

    cap::Writer w1;
    auto putShader = [&](cap::Writer& w, uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader); w.PutRecord(sr); w.Put(nm, sr.nameLength); w.Put(code.data(), code.size()); w.End(s);
    };
    putShader(w1, 0x1111ull, 0, "SwVS", vsBytes);
    putShader(w1, 0x2222ull, 4, "SwPS", psBytes);
    { size_t s = w1.Begin(cap::kChunkPool); w1.PutRecord(cap::PoolRecord{ 0x3333ull, 0, 0, sizeof(verts), 0 }); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkData); w1.PutRecord(cap::DataRecord{ 0x3333ull, 0, sizeof(verts), 1, cap::kDataWritten }); w1.Put(verts, sizeof(verts)); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkBuffer); w1.PutRecord(cap::BufferRecord{ 0x4444ull, 0x3333ull, sizeof(Vertex), 6, sizeof(verts), 0 }); w1.End(s); }

    cap::DeviceState state{};
    state.viewport[1] = 1.0f; state.viewport[3] = 1.0f; state.viewport[5] = 1.0f;
    state.window[2] = 64.0f; state.window[3] = 64.0f;
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x3u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = 0x4444ull;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), 0x4444ull };
    state.attribs[6]       = { 6, 3, 12, sizeof(verts), 0x4444ull };
    std::vector<uint8_t> lastState, lastRs;
    w1.Delta(cap::kChunkState, &state, sizeof(state), lastState);
    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu; rs[77].object = 0x1111ull; rs[78].object = 0x2222ull;
    w1.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    { size_t s = w1.Begin(cap::kChunkConstants); w1.Put32(1); w1.Put32(0); w1.Put32(1); w1.Put(red, sizeof(red)); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkDraw); w1.PutRecord(cap::DrawRecord{ 3, 0, 6, 0, 5, 0 }); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkEnd); w1.PutRecord(cap::EndRecord{}); w1.End(s); }

    std::string               err;
    wxl::vulkan::render::GxSessionTimes times;
    REQUIRE(sess.BeginFrame(err));
    feedChunks(w1);
    REQUIRE(sess.EndFrame(1, 100, 0, times, err));

    auto readPixel = [&](uint32_t slot, uint32_t x, uint32_t y) -> uint32_t {
        if (pair.mtx[slot]) REQUIRE(SUCCEEDED(pair.mtx[slot]->AcquireSync(1, 10000)));
        const D3D11_BOX box{ x, y, 0, x + 1, y + 1, 1 };
        d3dCtx->CopySubresourceRegion(pair.probe, 0, 0, 0, 0, pair.tex[slot], 0, &box);
        if (pair.mtx[slot]) pair.mtx[slot]->ReleaseSync(0);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(SUCCEEDED(d3dCtx->Map(pair.probe, 0, D3D11_MAP_READ, 0, &mapped)));
        uint32_t px = 0;
        std::memcpy(&px, mapped.pData, 4);
        d3dCtx->Unmap(pair.probe, 0);
        return px;
    };
    CHECK(readPixel(0, 32, 32) == 0xFFFF0000u);

    // Resize 64x64 -> 96x96: shaders/pools/buffers stay cached!
    SharedPair pair2;
    makePair(96, 96, pair2);
    REQUIRE(sess.Resize(96, 96, pair2.dup[0], pair2.dup[1], useKm, err));
    pair2.dup[0] = nullptr;
    pair2.dup[1] = nullptr;
    pair.Release();
    pair = pair2;
    pair2.tex[0] = pair2.tex[1] = pair2.probe = nullptr;
    pair2.mtx[0] = pair2.mtx[1] = nullptr;

    cap::Writer w2;
    state.window[2] = 96.0f; state.window[3] = 96.0f;
    w2.Delta(cap::kChunkState, &state, sizeof(state), lastState);
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    { size_t s = w2.Begin(cap::kChunkConstants); w2.Put32(1); w2.Put32(0); w2.Put32(1); w2.Put(green, sizeof(green)); w2.End(s); }
    { size_t s = w2.Begin(cap::kChunkDraw); w2.PutRecord(cap::DrawRecord{ 3, 0, 6, 0, 5, 0 }); w2.End(s); }
    { size_t s = w2.Begin(cap::kChunkEnd); w2.PutRecord(cap::EndRecord{}); w2.End(s); }

    REQUIRE(sess.BeginFrame(err));
    feedChunks(w2);
    REQUIRE(sess.EndFrame(2, 200, 1, times, err));
    CHECK(times.shaders == 2);
    CHECK(times.drawsExecuted == 1);
    CHECK(readPixel(1, 80, 80) == 0xFF00FF00u);

    pair.Release();
    d3dCtx->Release();
    d3d->Release();
    CHECK(ctx.Instance().ValidationMessages() == 0);
}
