// Part of GxCaptureTest.cpp: render targets, a target drawn by its callback, and an atlas of small textures.

// A render target the client gave a callback (the glue scene's targets) goes to the host as a target (no
// texels, not unreadable) and its callback is not called; a texture of the same kind without the flag is read.
TEST_CASE("GxCapture direct mode: a render target is sent as a target, without reading its texels")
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

    auto makeTex = [](std::vector<uint8_t>& t, uint32_t flags) {
        t.assign(0x60, 0);
        const uint32_t w = 4, h = 4, fmt = 2, cb = reinterpret_cast<uint32_t>(&TexCallback);
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x28, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
        std::memcpy(t.data() + 0x34, &cb, 4);
    };
    std::vector<uint8_t> target, plain;
    makeTex(target, 0x281);  // m_renderTarget (bit 7), as the glue scene's 512x512 targets
    makeTex(plain, 0x201);

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    // Bit depth 32 for format 2 (Argb8888), block 1: what Pitch and Rows read.
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    g_rtCallbackCalls = 0;
    gxcap::Target(dev.data(), 0, target.data(), 0);
    CHECK(g_rtCallbackCalls == 0);
    const uint32_t plainAddr = reinterpret_cast<uint32_t>(plain.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &plainAddr, 4);
    gxcap::Draw(dev.data(), batch, 0);
    CHECK(g_rtCallbackCalls > 0);
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    TexBook          book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    const uint64_t targetId = reinterpret_cast<uint32_t>(target.data()), plainId = plainAddr;
    REQUIRE(book.records.contains(targetId));
    CHECK(book.records[targetId].unreadable == 0);
    CHECK(book.levels[targetId] == 0);
    REQUIRE(book.records.contains(plainId));
    CHECK(book.records[plainId].unreadable == 0);
    CHECK(book.levels[plainId] == 1);
}

// A render target drawn by its callback, as the indoor minimap's (CGMinimapFrame::MinimapTextureCallback 0x00581CD0:
// on Latch it binds the target, clears it to black and draws the tiles). D3D9 latches it at its update
// (CGxDeviceD3d::ITexUpload 0x006A2D80), so the switch must latch it too, or the host samples an image nothing has
// written.
namespace
{
    std::vector<uint32_t> g_minimapCommands;
    void*                 g_minimapDevice = nullptr;
    void*                 g_minimapTarget = nullptr;
    void __cdecl MinimapCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t*, const void**)
    {
        namespace gxcap = wxl::vulkan::extension::gx::capture;
        g_minimapCommands.push_back(command);
        if (command != 1) return;
        gxcap::Target(g_minimapDevice, 0, g_minimapTarget, 0);
        gxcap::Clear(g_minimapDevice, 1, 0xFF000000u);
        gxcap::TexUploadDirect(g_minimapDevice, g_minimapTarget);  // updated again from inside: not latched twice
        gxcap::Target(g_minimapDevice, 0, nullptr, 0);
    }
}

TEST_CASE("GxCapture direct mode: an updated render target runs its draw callback, as D3D9 does")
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

    std::vector<uint8_t> target(0x60, 0);
    const uint32_t w = 256, h = 256, fmt = 2, flags = 0x181, cb = reinterpret_cast<uint32_t>(&MinimapCallback);
    std::memcpy(target.data() + 0x14, &w, 4);
    std::memcpy(target.data() + 0x18, &h, 4);
    std::memcpy(target.data() + 0x24, &fmt, 4);
    std::memcpy(target.data() + 0x28, &fmt, 4);
    std::memcpy(target.data() + 0x2C, &flags, 4);  // m_renderTarget (bit 7)
    std::memcpy(target.data() + 0x34, &cb, 4);
    g_minimapDevice = dev.data();
    g_minimapTarget = target.data();

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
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

    gxcap::SceneBegin(dev.data());
    // Bound outside an update (the draws that sample it): its callback is not latched.
    g_minimapCommands.clear();
    const uint32_t targetAddr = reinterpret_cast<uint32_t>(target.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &targetAddr, 4);
    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::Draw(dev.data(), batch, 0);
    CHECK(g_minimapCommands.empty());
    // Its update (GxTexUpdate then the bind, slot 0): Lock, Latch for its one level, Unlock, as ITexUpload.
    gxcap::TexUploadDirect(dev.data(), target.data());
    CHECK(g_minimapCommands == std::vector<uint32_t>{ 0u, 1u, 2u });
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct Book : TexBook
    {
        std::vector<std::pair<uint64_t, uint32_t>> clears;  ///< (target at the clear, color)
        uint64_t                                   current = 0;
        bool OnTarget(uint32_t buffer, uint32_t, uint64_t id) override
        {
            if (buffer == 0) current = id;
            return true;
        }
        bool OnClear(uint32_t, uint32_t argb) override
        {
            clears.push_back({ current, argb });
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(book.records.contains(targetAddr));
    CHECK(book.records[targetAddr].unreadable == 0);
    CHECK(book.levels[targetAddr] == 0);
    REQUIRE(book.clears.size() == 1);
    CHECK(book.clears[0].first == targetAddr);
    CHECK(book.clears[0].second == 0xFF000000u);
}

// An atlas of small textures (CGxTexFlags::m_bit15): its callback gives the tile being updated, with the
// tile's stride, at CGxTex::m_updateRect, and a stride of 0 on one texel outside an update. What the host gets is the
// whole level with the tile in its place, and nothing read past the single texel.
namespace
{
    bool     g_atlasUpdating = false;
    uint32_t g_tile[16];
    uint32_t g_single = 0xDEADBEEF;
    int  g_atlasCalls = 0, g_atlasCallsOutside = 0;
    void __cdecl AtlasCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t* stride, const void** texels)
    {
        ++g_atlasCalls;
        if (!g_atlasUpdating) ++g_atlasCallsOutside;  // ResolveMipLevel marks the atlas dirty then
        if (command != 1) return;
        if (!g_atlasUpdating)
        {
            *stride = 0;
            *texels = &g_single;
            return;
        }
        *stride = 16;  // the tile's width (4 texels of 4 bytes), as ResolveMipLevel gives it
        *texels = g_tile;
    }
}

TEST_CASE("GxCapture direct mode: an atlas receives the tile in its place")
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

    std::vector<uint8_t> atlas(0x60, 0);
    const uint32_t w = 8, h = 8, fmt = 2, flags = 0x8201, cb = reinterpret_cast<uint32_t>(&AtlasCallback);
    const int32_t  rect[4] = { 4, 4, 8, 8 };  // minY, minX, maxY, maxX: the bottom right tile
    std::memcpy(atlas.data(), rect, sizeof rect);
    std::memcpy(atlas.data() + 0x14, &w, 4);
    std::memcpy(atlas.data() + 0x18, &h, 4);
    std::memcpy(atlas.data() + 0x24, &fmt, 4);
    std::memcpy(atlas.data() + 0x28, &fmt, 4);
    std::memcpy(atlas.data() + 0x2C, &flags, 4);
    std::memcpy(atlas.data() + 0x34, &cb, 4);
    for (auto& t : g_tile) t = 0xFF00FF00;

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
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

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    g_atlasUpdating = true;
    gxcap::TexUploadDirect(dev.data(), atlas.data());
    g_atlasUpdating = false;
    const uint32_t atlasAddr = reinterpret_cast<uint32_t>(atlas.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &atlasAddr, 4);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    // Two more frames binding the atlas: its callback must not be latched again outside an update.
    g_atlasCallsOutside = 0;
    for (int frame = 0; frame < 2; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
    }
    CHECK(g_atlasCallsOutside == 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct LevelBook : cap::StreamSink
    {
        std::vector<uint32_t> texels;
        bool OnTexture(const cap::TextureRecord&, const std::vector<cap::TextureLevelView>& l) override
        {
            if (!l.empty()) texels.assign(reinterpret_cast<const uint32_t*>(l[0].bytes), reinterpret_cast<const uint32_t*>(l[0].bytes) + l[0].header.size / 4);
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(book.texels.size() == 64);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
        {
            INFO("texel " << x << "," << y);
            CHECK(book.texels[y * 8 + x] == ((x >= 4 && y >= 4) ? 0xFF00FF00u : 0u));
        }
}
