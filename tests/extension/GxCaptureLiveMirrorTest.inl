// Part of GxCaptureTest.cpp: direct mode into the live mirror (static pools, pools created during the
// session, keyframes).

TEST_CASE("GxCapture direct mode without D3D9 (static pools + LiveMirror slot)")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };

    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    write32(0xF68, 7);
    writeF(0xF70 + 4, 1.0f);
    writeF(0xF70 + 12, 1.0f);
    writeF(0xF70 + 20, 1.0f);

    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    // STATIC pool (usage = 0), which must be mirrored in direct mode (without D3D9).
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);

    std::vector<uint8_t> buf(0x20, 0);
    uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);

    const uint32_t bufAddr = reinterpret_cast<uint32_t>(buf.data());
    write32(0x2870, bufAddr);
    write32(0x28B4, bufAddr);

    struct LiveBuf {
        std::vector<uint8_t> bytes;
        uint32_t             lastFrame = 0;
    } live;

    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<LiveBuf*>(u);
        const auto* p = static_cast<const uint8_t*>(d);
        l->bytes.insert(l->bytes.end(), p, p + n);
        return true;
    };
    auto endFn = [](void* u, uint32_t f, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {
        static_cast<LiveBuf*>(u)->lastFrame = f;
    };

    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 10, 20, 30, 40, 50, 60, 70, 80, 90 };

    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 1); // slot = 1

    CHECK(live.lastFrame == 1);
    REQUIRE_FALSE(live.bytes.empty());

    struct DirectSink : cap::StreamSink {
        uint32_t slotSeen = 99;
        uint32_t dataBytes = 0;
        bool OnData(const cap::DataRecord& rec, const uint8_t* b) override {
            if (rec.known && b) dataBytes += rec.size;
            return true;
        }
        bool OnMirrorFrame(uint32_t, uint32_t, uint32_t, uint32_t slot, uint64_t) override {
            slotSeen = slot;
            return true;
        }
    } sink;

    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        REQUIRE(at + ch.size <= live.bytes.size());
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.bytes.data() + at, st, sink, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    CHECK(sink.slotSeen == 1);
    CHECK(sink.dataBytes == sizeof(verts)); // the 36 known bytes written into the static pool

    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
}

// In the switch (direct mode) a pool gets its CPU backing at its first lock (GxDeviceVk EnsurePoolBacking,
// which tells the capture PoolCreatedOrResized). The capture must keep the pool and the buffers it already sent to the
// host: a draw of the next frame on the same buffer must find it known.
TEST_CASE("GxCapture direct mode: a pool created during the session stays known to the host in the following frames")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));  // m_primVertexBuf

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};

    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 10, 20, 30, 40, 50, 60, 70, 80, 90 };

    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);  // the backing made at the first BufData, inside a frame
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    for (int frame = 2; frame <= 3; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
    }
    // A resize of the same pool (BufStream growing a stream pool), its content written again, then drawn.
    psize = 128;
    std::memcpy(pool.data() + 0x10, &psize, 4);
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);

    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    HostBook         host;
    cap::StreamState st;
    host.Read(live, st);
    REQUIRE(host.drawBufferKnown.size() == 5);
    for (size_t i = 0; i < host.drawBufferKnown.size(); ++i)
    {
        INFO("draw of frame " << i + 1);
        CHECK(host.drawBufferKnown[i] == 1);
    }
}

// Gx.Capture while the switch runs: a keyframe of the live stream is a .gxcap of its own (read from an empty
// state, its draw finds its buffer), and the live stream, read on, still works after it.
TEST_CASE("GxCapture direct mode: a keyframe of the live stream reads back on its own")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));

    const auto root = std::filesystem::temp_directory_path() / "wxl-host-gx-capture-keyframe";
    std::filesystem::remove_all(root);
    gxcap::SetCaptureRoot(root.wstring());

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    REQUIRE(gxcap::ArmLiveKeyframe());
    for (int frame = 2; frame <= 3; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), frame & 1);
    }
    CHECK(gxcap::LastKeyframe() == 2);
    const std::string file = gxcap::LastCaptureFile();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    gxcap::SetCaptureRoot(L"");

    // The live stream, read on: three draws, all with their buffer.
    {
        HostBook         host;
        cap::StreamState st;
        host.Read(live, st);
        REQUIRE(host.drawBufferKnown.size() == 3);
        for (int known : host.drawBufferKnown) CHECK(known == 1);
    }
    // The keyframe alone, from its file header on, as wxl-vulkan-gx-replay reads it.
    REQUIRE(std::filesystem::exists(file));
    std::vector<uint8_t> bytes(static_cast<size_t>(std::filesystem::file_size(file)));
    FILE* in = nullptr;
    REQUIRE(fopen_s(&in, file.c_str(), "rb") == 0);
    std::fread(bytes.data(), 1, bytes.size(), in);
    std::fclose(in);
    cap::FileHeader header{};
    REQUIRE(bytes.size() > sizeof header);
    std::memcpy(&header, bytes.data(), sizeof header);
    CHECK(header.magic == cap::kMagic);
    CHECK(header.width == 256);
    CHECK(header.height == 128);
    HostBook         alone;
    cap::StreamState st;
    alone.Read(std::vector<uint8_t>(bytes.begin() + header.headerSize, bytes.end()), st);
    REQUIRE(alone.drawBufferKnown.size() == 1);
    CHECK(alone.drawBufferKnown[0] == 1);
    std::filesystem::remove_all(root);
}

// A keyframe's bytes go to its file as they go into the stream (the frame passing 64 KiB is sent in parts during the
// frame): the file holds, after its header, exactly the bytes of that frame in the live stream. They are not kept in a
// vector until the frame's end: in the world a frame is 170 to 245 MiB, and the vector's growth would throw
// std::bad_alloc.
TEST_CASE("GxCapture direct mode: a keyframe sent in several writes is written as sent")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));
    constexpr uint32_t kBytes = 300u << 10;  // past kLiveFlushBytes (64 KiB) several times
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = kBytes;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = kBytes / 12, bsize = kBytes, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));
    std::vector<uint8_t> verts(kBytes);
    for (size_t i = 0; i < verts.size(); ++i) verts[i] = static_cast<uint8_t>(i * 7 + 3);

    const auto root = std::filesystem::temp_directory_path() / "wxl-host-gx-capture-keyframe";
    std::filesystem::remove_all(root);
    gxcap::SetCaptureRoot(root.wstring());

    struct Live
    {
        std::vector<uint8_t> bytes;
        uint32_t             writes = 0;
    } live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<Live*>(u);
        l->bytes.insert(l->bytes.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        ++l->writes;
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts.data(), kBytes, 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    REQUIRE(gxcap::ArmLiveKeyframe());
    const size_t   from   = live.bytes.size();
    const uint32_t writes = live.writes;
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);  // the keyframe sends the pool whole again: past 64 KiB, sent during the frame
    gxcap::Present(dev.data(), 1);
    const size_t to = live.bytes.size();
    CHECK(live.writes - writes >= 2);
    CHECK(gxcap::LastKeyframe() == 2);
    const std::string file = gxcap::LastCaptureFile();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    gxcap::SetCaptureRoot(L"");

    REQUIRE(std::filesystem::exists(file));
    std::vector<uint8_t> bytes(static_cast<size_t>(std::filesystem::file_size(file)));
    FILE* in = nullptr;
    REQUIRE(fopen_s(&in, file.c_str(), "rb") == 0);
    std::fread(bytes.data(), 1, bytes.size(), in);
    std::fclose(in);
    cap::FileHeader header{};
    REQUIRE(bytes.size() > sizeof header);
    std::memcpy(&header, bytes.data(), sizeof header);
    CHECK(header.magic == cap::kMagic);
    CHECK(header.width == 256);
    CHECK(header.height == 128);
    const std::vector<uint8_t> body(bytes.begin() + header.headerSize, bytes.end());
    const std::vector<uint8_t> sent(live.bytes.begin() + static_cast<std::ptrdiff_t>(from), live.bytes.begin() + static_cast<std::ptrdiff_t>(to));
    CHECK(body.size() > kBytes);
    CHECK(body == sent);
    HostBook         alone;
    cap::StreamState st;
    alone.Read(body, st);
    REQUIRE(alone.drawBufferKnown.size() == 1);
    CHECK(alone.drawBufferKnown[0] == 1);
    std::filesystem::remove_all(root);
}
