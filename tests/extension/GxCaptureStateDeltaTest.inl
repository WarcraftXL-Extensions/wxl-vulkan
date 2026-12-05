// Part of GxCaptureTest.cpp: the cost per frame, the field deltas against the blocks, data patches, and a
// scene begun again without a present.

// Bench (run with -tc="*bench*" -ns): what the capture costs the client's main thread per frame in the
// switch, on a frame shaped as Plumetombe's (about 1 300 draws; a render state, a texture and the constants changing
// at each draw; a third of the draws on stream data written just before, 1 KiB each).
TEST_CASE("GxCapture direct mode: cost per frame bench" * doctest::skip())
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 1080.0f);
    writeF(0x174 + 12, 1920.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    // A static pool and buffer, a stream pool and buffer.
    auto makePool = [](std::vector<uint8_t>& pool, uint32_t usage, uint32_t size) {
        pool.assign(0x40, 0);
        std::memcpy(pool.data() + 0x0C, &usage, 4);
        std::memcpy(pool.data() + 0x10, &size, 4);
    };
    auto makeBuf = [](std::vector<uint8_t>& buf, const std::vector<uint8_t>& pool, uint32_t size) {
        buf.assign(0x20, 0);
        const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data()), item = 32, items = size / 32, index = 0;
        std::memcpy(buf.data() + 0x08, &poolAddr, 4);
        std::memcpy(buf.data() + 0x0C, &item, 4);
        std::memcpy(buf.data() + 0x10, &items, 4);
        std::memcpy(buf.data() + 0x14, &size, 4);
        std::memcpy(buf.data() + 0x18, &index, 4);
    };
    std::vector<uint8_t> staticPool, streamPool, staticBuf, streamBuf;
    makePool(staticPool, 0, 1 << 20);
    makePool(streamPool, 2, 1 << 20);
    makeBuf(staticBuf, staticPool, 1 << 20);
    makeBuf(streamBuf, streamPool, 1024);
    std::vector<std::vector<uint8_t>> textures(50);
    for (auto& t : textures)
    {
        t.assign(0x60, 0);
        const uint32_t w = 64, h = 64, fmt = 2, flags = 0x80;  // targets: no texels to read, the cost of the bookkeeping
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
    }

    std::vector<uint8_t> live;
    live.reserve(64u << 20);
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        if (l->size() > (48u << 20)) l->clear();
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    std::vector<uint8_t> data(1024, 7);
    float                constants[4 * 8] = {};
    uint32_t             batch[4]         = { 3, 0, 300, 0 };
    std::vector<double>  frames;
    LARGE_INTEGER        f;
    QueryPerformanceFrequency(&f);
    gxcap::SceneBegin(dev.data());
    for (int frame = 0; frame < 120; ++frame)
    {
        LARGE_INTEGER t0, t1;
        QueryPerformanceCounter(&t0);
        for (uint32_t d = 0; d < 1300; ++d)
        {
            const bool stream = d % 3 == 0;
            const uint32_t bufAddr = reinterpret_cast<uint32_t>(stream ? streamBuf.data() : staticBuf.data());
            write32(0x28B4, bufAddr);
            write32(0x28BC, bufAddr);
            if (stream)
            {
                char* p = reinterpret_cast<char*>(data.data());
                gxcap::Locked(streamBuf.data(), p);
                gxcap::Unlocking(streamBuf.data());
            }
            const uint32_t blend = d % 4, texAddr = reinterpret_cast<uint32_t>(textures[d % textures.size()].data());
            std::memcpy(rs.data() + 1 * 0x18, &blend, 4);
            std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &texAddr, 4);
            constants[0] = static_cast<float>(d);
            gxcap::Registers(0, d % 200, 2, constants);
            gxcap::Draw(dev.data(), batch, 1);
        }
        gxcap::Present(dev.data(), frame & 1);
        gxcap::SceneBegin(dev.data());
        QueryPerformanceCounter(&t1);
        frames.push_back(1e6 * (t1.QuadPart - t0.QuadPart) / f.QuadPart);
    }
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    std::sort(frames.begin() + 10, frames.end());
    std::printf("capture of a frame of 1300 draws: p50 %.0f us, p99 %.0f us (%.2f us a draw)\n", frames[10 + (frames.size() - 10) / 2],
                frames[10 + (frames.size() - 10) * 99 / 100], frames[10 + (frames.size() - 10) / 2] / 1300.0);
}

// Render.SwitchCaptureDeltas: the host's copy of what the capture sends, from the stream alone: the state and
// the render states at each draw, the pools' bytes (DATA and DPAT).
namespace
{
    struct HostCopy final : cap::StreamSink
    {
        cap::DeviceState                         state{};
        cap::RenderState                         rs[cap::kRenderStates]{};
        std::map<uint64_t, std::vector<uint8_t>> pools;
        std::vector<std::vector<uint8_t>>        atDraws;  ///< state then render states, at each draw
        uint32_t                                 patches = 0, patchRuns = 0, datas = 0;
        bool OnState(const cap::DeviceState& s) override { state = s; return true; }
        bool OnRenderStates(const cap::RenderState (&r)[cap::kRenderStates]) override { std::memcpy(rs, r, sizeof rs); return true; }
        bool OnPool(const cap::PoolRecord& r) override
        {
            if (!pools.contains(r.id)) pools[r.id].assign(r.size, 0);
            return true;
        }
        bool OnData(const cap::DataRecord& r, const uint8_t* b) override
        {
            ++datas;
            if (r.known && b) std::memcpy(pools[r.pool].data() + r.offset, b, r.size);
            return true;
        }
        bool OnDataPatch(const cap::DataRecord& r, uint32_t runs, const uint8_t* b, size_t n) override
        {
            ++patches;
            patchRuns += runs;
            return cap::ApplyDataPatch(r, runs, b, n, pools[r.pool].data() + r.offset);
        }
        bool OnDraw(const cap::DrawRecord&) override
        {
            std::vector<uint8_t> v(sizeof state + sizeof rs);
            std::memcpy(v.data(), &state, sizeof state);
            std::memcpy(v.data() + sizeof state, rs, sizeof rs);
            atDraws.push_back(std::move(v));
            return true;
        }
        void Read(const std::vector<uint8_t>& live)
        {
            cap::StreamState st;
            size_t           at  = 0;
            bool             end = false;
            while (at + sizeof(cap::ChunkHeader) <= live.size())
            {
                cap::ChunkHeader ch{};
                std::memcpy(&ch, live.data() + at, sizeof ch);
                at += sizeof ch;
                std::string err;
                REQUIRE_MESSAGE(cap::ReadChunk(ch, live.data() + at, st, *this, end, &err), err);
                at += (ch.size + 3u) & ~3u;
            }
        }
    };

    bool LiveAppend(void* u, const void* d, uint32_t n)
    {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    }
    void LiveEndNothing(void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {}

    /// The same frames of draws through the capture, with or without its deltas; what the host gets.
    HostCopy DrawsThroughCapture(bool deltas)
    {
        namespace gxcap = wxl::vulkan::extension::gx::capture;
        static std::vector<uint8_t> dev, rs, pool, buf;
        dev.assign(0x3EA4, 0);
        rs.assign(cap::kRenderStates * 0x18, 0);
        auto put32 = [](std::vector<uint8_t>& m, uint32_t off, uint32_t v) { std::memcpy(m.data() + off, &v, 4); };
        put32(dev, 0x174 + 8, 0x43870000u);   // 270.0f
        put32(dev, 0x174 + 12, 0x43F00000u);  // 480.0f
        put32(dev, 0x1B4, 1);
        put32(dev, 0x28F0, cap::kRenderStates);
        put32(dev, 0x28F4, reinterpret_cast<uint32_t>(rs.data()));
        pool.assign(0x40, 0);
        put32(pool, 0x0C, 2);    // stream
        put32(pool, 0x10, 512);  // m_size
        buf.assign(0x20, 0);
        put32(buf, 0x08, reinterpret_cast<uint32_t>(pool.data()));
        put32(buf, 0x0C, 16);
        put32(buf, 0x10, 16);
        put32(buf, 0x14, 256);
        put32(dev, 0x28B4, reinterpret_cast<uint32_t>(buf.data()));
        put32(dev, 0x28A8, 1);
        put32(dev, 0x2870, reinterpret_cast<uint32_t>(buf.data()));
        std::vector<uint8_t> backing(512, 0);

        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        gxcap::SetDeltas(deltas);
        static std::vector<uint8_t> live;
        live.clear();
        REQUIRE(gxcap::StartLiveMirror(&LiveAppend, &LiveEndNothing, &live));
        gxcap::PoolCreatedOrResized(pool.data(), 512);

        uint32_t seed     = 12345;
        auto     next     = [&] { return seed = seed * 1664525u + 1013904223u; };
        uint32_t batch[4] = { 3, 0, 3, 0 };
        for (int frame = 0; frame < 4; ++frame)
        {
            gxcap::SceneBegin(dev.data());
            for (int d = 0; d < 64; ++d)
            {
                // A few fields of the device and of the render states, as the client moves them between draws.
                for (int k = 0; k < 3; ++k)
                {
                    const uint32_t field = next() % 6;
                    if (field == 0) put32(dev, 0x1008 + (next() % 11) * 0x118 + 8 + (next() % 16) * 4, next());  // a matrix
                    if (field == 1) put32(dev, 0x1008 + (next() % 11) * 0x118, next() % 5);                       // a level
                    if (field == 2) put32(dev, 0x2790 + (next() % 14) * 0x10 + (next() % 4) * 4, next() % 8);     // an attribute
                    if (field == 3) put32(rs, (next() % cap::kRenderStates) * 0x18 + (next() % 3) * 4, next() % 4);
                    if (field == 4) put32(rs, (next() % cap::kRenderStates) * 0x18 + 0xC, next());  // not captured
                    if (field == 5) put32(dev, 0x2548 + (next() % 4) * 0x48 + (next() % 18) * 4, next());  // a light
                }
                // The object states stay null (no texture nor shader to read).
                for (uint32_t i = 0; i < cap::kRenderStates; ++i)
                    if (cap::IsObjectState(i)) put32(rs, i * 0x18, 0);
                // The client locks the buffer's 256 bytes and writes a few of them.
                const uint32_t index = (frame * 64 + d) % 2 ? 256u : 0u;
                put32(buf, 0x18, index);
                if (d % 5 != 4) backing[index + next() % 256] = static_cast<uint8_t>(next());
                gxcap::Locked(buf.data(), reinterpret_cast<const char*>(backing.data() + index));
                gxcap::Unlocking(buf.data());
                gxcap::Draw(dev.data(), batch, 0);
            }
            gxcap::Present(dev.data(), frame & 1);
        }
        gxcap::StopLiveMirror();
        gxcap::SetDeltas(true);
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);

        HostCopy host;
        host.Read(live);
        REQUIRE(host.pools.contains(reinterpret_cast<uint32_t>(pool.data())));
        CHECK(std::memcmp(host.pools[reinterpret_cast<uint32_t>(pool.data())].data(), backing.data(), 512) == 0);
        return host;
    }
} // namespace

TEST_CASE("GxCapture direct mode: the field deltas give the host what the blocks gave")
{
    const HostCopy blocks = DrawsThroughCapture(false);
    const HostCopy fields = DrawsThroughCapture(true);
    REQUIRE(blocks.atDraws.size() == 256);
    REQUIRE(fields.atDraws.size() == blocks.atDraws.size());
    for (size_t i = 0; i < blocks.atDraws.size(); ++i)
    {
        INFO("draw " << i);
        CHECK(fields.atDraws[i] == blocks.atDraws[i]);
    }
    // Without the deltas every write goes whole; with them, the writes over bytes the host holds go as patches.
    CHECK(blocks.patches == 0);
    CHECK(fields.patches > 200);
    CHECK(fields.patchRuns < fields.patches);  // a write of the same bytes is a patch of no run
}

TEST_CASE("Stream: a reader that does not hold the pool bytes refuses a DPAT")
{
    cap::Writer  w;
    const size_t s = w.Begin(cap::kChunkDataPatch);
    w.PutRecord(cap::DataRecord{ 1, 0, 16, 1, cap::kDataWritten });
    w.Put32(0);
    w.End(s);
    cap::StreamSink  plain;
    cap::StreamState st;
    cap::ChunkHeader ch{};
    std::memcpy(&ch, w.Bytes().data(), sizeof ch);
    bool        end = false;
    std::string err;
    CHECK_FALSE(cap::ReadChunk(ch, w.Bytes().data() + sizeof ch, st, plain, end, &err));
    CHECK(err.find("DPAT") != std::string::npos);

    // A run outside its range is refused.
    const uint8_t runs[12]  = { 12, 0, 0, 0, 8, 0, 0, 0, 1, 2, 3, 4 };
    uint8_t       range[16] = {};
    CHECK_FALSE(cap::ApplyDataPatch(cap::DataRecord{ 1, 0, 16, 1, 0 }, 1, runs, sizeof runs, range));
}

// The client's start calls DeviceSetFormat twice and the switch's DeviceSetFormat ends with SceneBegin: a scene begun
// again with no present between. The host must end the first frame with the same device state and render states as
// when the scene is begun once (the first scene's bytes must not be dropped while the capture takes them as sent, or
// the login screen is drawn black).
TEST_CASE("GxCapture direct mode: a scene begun again without a present keeps what it wrote")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    auto run = [](bool twice, HostBook& host) {
        std::vector<uint8_t> dev(0x3EA4, 0);
        auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
        auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
        writeF(0x174 + 8, 1080.0f);
        writeF(0x174 + 12, 1920.0f);
        write32(0x1B4, 1);
        write32(0xF68, 7);
        writeF(0xF70 + 4, 1.0f);
        writeF(0xF70 + 12, 1.0f);
        writeF(0xF70 + 20, 1.0f);
        std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
        for (uint32_t i = 0; i < cap::kRenderStates; ++i)
            if (!cap::IsObjectState(i)) std::memcpy(rs.data() + i * 0x18, &i, 4);  // every render state not zero
        write32(0x28F0, cap::kRenderStates);
        write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

        std::vector<uint8_t> bytes;
        auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
            auto* b = static_cast<std::vector<uint8_t>*>(u);
            b->insert(b->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            return true;
        };
        auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &bytes));
        gxcap::SceneBegin(dev.data());              // DeviceSetFormat, first call
        if (twice) gxcap::SceneBegin(dev.data());   // the second call, no present between
        gxcap::Clear(dev.data(), 1u, 0xFF000000u);
        gxcap::Present(dev.data(), 0);
        gxcap::StopLiveMirror();
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);
        cap::StreamState st;
        host.Read(bytes, st);
    };
    HostBook once, twice;
    run(false, once);
    run(true, twice);
    CHECK(std::memcmp(&once.state, &twice.state, sizeof once.state) == 0);
    CHECK(std::memcmp(once.states, twice.states, sizeof once.states) == 0);
    cap::DeviceState none{};
    CHECK(std::memcmp(&once.state, &none, sizeof none) != 0);  // the state did reach the host
}
