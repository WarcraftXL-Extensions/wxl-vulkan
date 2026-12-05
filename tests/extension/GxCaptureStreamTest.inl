// Part of GxCaptureTest.cpp: what goes into the stream and in which order (texels from their block, native
// passes, the frame block and the entries named by a string).

// A texture's texels written once, from the callback into the block they are sent from; a level of 32 KiB or more
// goes from that block straight into the stream. The host reads the same chunks as if the whole chunk went through
// the writer: every level's texels in place (a callback stride wider than the packed rows), the chunk's
// padding (16-bit texels, an odd width), the chunks around it in order, and the bytes counted as texture bytes.
namespace
{
    constexpr uint32_t kBigW = 257, kBigH = 257, kBigStride = 520;  // 16-bit texels: 514 bytes a row, packed
    std::vector<uint8_t> g_bigMip0, g_bigMip1;
    uint8_t              g_bigSeed = 0;
    uint8_t BigTexel(uint32_t mip, uint32_t row, uint32_t col) { return static_cast<uint8_t>(row * 7u + col * 13u + mip * 31u + g_bigSeed); }
    void    FillBig()
    {
        g_bigMip0.assign(static_cast<size_t>(kBigStride) * kBigH, 0xCD);  // the stride's tail is not the texture's
        for (uint32_t r = 0; r < kBigH; ++r)
            for (uint32_t c = 0; c < kBigW * 2; ++c) g_bigMip0[r * kBigStride + c] = BigTexel(0, r, c);
        g_bigMip1.resize(256u * 128u);
        for (uint32_t r = 0; r < 128; ++r)
            for (uint32_t c = 0; c < 256; ++c) g_bigMip1[r * 256 + c] = BigTexel(1, r, c);
    }
    void __cdecl BigCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t mip, void*, uint32_t* stride, const void** texels)
    {
        if (command != 1) return;
        *stride = mip == 0 ? kBigStride : 256u;
        *texels = mip == 0 ? g_bigMip0.data() : g_bigMip1.data();
    }
    void BigMipRange(const void* texture, uint32_t* w, uint32_t* h, uint32_t* baseMip, uint32_t* mipEnd)
    {
        std::memcpy(w, static_cast<const uint8_t*>(texture) + 0x14, 4);
        std::memcpy(h, static_cast<const uint8_t*>(texture) + 0x18, 4);
        *baseMip = 0;
        *mipEnd  = (*w == kBigW) ? 2u : 1u;
    }
}

TEST_CASE("GxCapture direct mode: texels leave from their block, large levels go straight into the stream")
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

    auto makeTex = [](std::vector<uint8_t>& t, uint32_t w, uint32_t h, uint32_t fmt, uint32_t cb) {
        t.assign(0x60, 0);
        const uint32_t flags = 0x201;
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x28, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
        std::memcpy(t.data() + 0x34, &cb, 4);
    };
    std::vector<uint8_t> big, small;
    makeTex(big, kBigW, kBigH, 3, reinterpret_cast<uint32_t>(&BigCallback));  // format 3: 16 bits a texel
    makeTex(small, 4, 4, 2, reinterpret_cast<uint32_t>(&TexCallback));
    const uint32_t bigAddr = reinterpret_cast<uint32_t>(big.data()), smallAddr = reinterpret_cast<uint32_t>(small.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &bigAddr, 4);
    std::memcpy(rs.data() + (cap::kFirstTextureState + 1) * 0x18, &smallAddr, 4);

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
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes, &BigMipRange };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    gxcap::TakeFrameCosts();
    (void)gxcap::TakeUploadsByCallback();

    // Frame 1: the big texture updated (kept until its bind), the small one read at its bind. Frame 2: the big one
    // updated twice before its bind (the first block given back), with other texels.
    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint64_t textureBytes = 0;
    for (int frame = 0; frame < 2; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        g_bigSeed = static_cast<uint8_t>(frame * 50);
        FillBig();
        gxcap::TexUploadDirect(dev.data(), big.data());
        if (frame == 1)
        {
            g_bigSeed = 99;
            FillBig();
            gxcap::TexUploadDirect(dev.data(), big.data());
        }
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
        textureBytes += gxcap::TakeFrameCosts().textureBytes;
    }
    const std::string texels = gxcap::TakeUploadsByCallback();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    INFO(texels);
    CHECK(texels.find("MiB straight from their block") != std::string::npos);
    CHECK(texels.find("of which 0.0 MiB straight") == std::string::npos);

    struct Book : cap::StreamSink
    {
        std::vector<std::pair<cap::TextureRecord, std::vector<std::vector<uint8_t>>>> textures;
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>& l) override
        {
            std::vector<std::vector<uint8_t>> levels;
            for (const auto& v : l) levels.emplace_back(v.bytes, v.bytes + v.header.size);
            textures.push_back({ r, std::move(levels) });
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at = 0, tex = 0, draws = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        if (ch.id == cap::kChunkTexture) tex += sizeof ch + ((ch.size + 3u) & ~3u);
        if (ch.id == cap::kChunkDraw) ++draws;
        at += sizeof ch;
        INFO("chunk " << ch.id << " at " << at);
        REQUIRE(at + ch.size <= live.size());
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    CHECK(at == live.size());
    CHECK(draws == 4);
    CHECK(textureBytes == tex);
    // Frame 1: big then small (stage order); frame 2: big only (the small one is still with the host).
    REQUIRE(book.textures.size() == 3);
    for (size_t i : { size_t(0), size_t(2) })
    {
        const auto& entry  = book.textures[i];
        const auto& levels = entry.second;
        CHECK(entry.first.id == bigAddr);
        CHECK(entry.first.format == 3);
        REQUIRE(entry.first.levels == 2);
        REQUIRE(levels.size() == 2);
        REQUIRE(levels[0].size() == kBigW * 2u * kBigH);
        REQUIRE(levels[1].size() == 256u * 128u);
        g_bigSeed = i == 0 ? 0 : 99;
        bool same = true;
        for (uint32_t r = 0; r < kBigH && same; ++r)
            for (uint32_t c = 0; c < kBigW * 2; ++c) same = same && levels[0][r * kBigW * 2 + c] == BigTexel(0, r, c);
        for (uint32_t r = 0; r < 128 && same; ++r)
            for (uint32_t c = 0; c < 256; ++c) same = same && levels[1][r * 256 + c] == BigTexel(1, r, c);
        CHECK(same);
    }
    CHECK(book.textures[1].first.id == smallAddr);
    REQUIRE(book.textures[1].second.size() == 1);
    CHECK(book.textures[1].second[0].size() == 64);
}

// A native pass asked for through wxl.gxnative goes into the live stream at the point of the call, after the
// draw before it and after the textures it reads and writes (sent as a draw sends its own), and nothing is written when
// it is refused.
TEST_CASE("GxCapture direct mode: a native pass goes into the stream in its place, after its textures")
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
    std::vector<uint8_t> lut, target;
    makeTex(lut, 0x201);
    makeTex(target, 0x281);  // a render target (bit 7)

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

    const float          params[4] = { 1.0f, 0.5f, 0.25f, 0.0f };
    gxcap::NativeInputRef input{ cap::kNativeInputGxTexture, cap::kNativeSamplerLinearClamp, lut.data() };
    const char*          why = nullptr;

    // Not the switch's live stream: refused.
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK(std::string(why) == "not the switch's live stream");

    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK(std::string(why).starts_with("outside a frame"));
    (void)gxcap::TakeNativePassCounts();

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    const size_t beforeBad = live.size();
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "../grade", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", params, sizeof params, &input, 1, nullptr, lut.data(), why));
    CHECK(std::string(why) == "target not a render target (CGxTexFlags bit 7)");
    CHECK(live.size() == beforeBad);
    REQUIRE_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-test/dummy", params, sizeof params, &input, 1, nullptr,
                                      target.data(), why),
                    (why ? why : ""));
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    const auto counts = gxcap::TakeNativePassCounts();
    CHECK(counts.written == 1);
    CHECK(counts.refused == 2);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    // The order the host reads: draw, the pass's textures, the pass, the next draw.
    struct Order final : cap::StreamSink
    {
        std::vector<std::string> seen;
        cap::NativePassRecord    record{};
        cap::NativePassInput     input{};
        std::vector<uint8_t>     params;
        std::string              name;
        bool OnDraw(const cap::DrawRecord&) override { seen.push_back("draw"); return true; }
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>&) override
        {
            seen.push_back("tex " + std::to_string(r.id));
            return true;
        }
        bool OnNativePass(const cap::NativePassView& v) override
        {
            seen.push_back("pass");
            record = v.record;
            input  = v.inputs[0];
            params.assign(v.params, v.params + v.record.paramBytes);
            name = std::string(v.name);
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view why) override
        {
            seen.push_back("refused " + std::string(why));
            return true;
        }
    } order;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, order, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    const std::string lutId = std::to_string(reinterpret_cast<uint32_t>(lut.data()));
    const std::string rtId  = std::to_string(reinterpret_cast<uint32_t>(target.data()));
    const std::vector<std::string> expected = { "draw", "tex " + lutId, "tex " + rtId, "pass", "draw" };
    CHECK(order.seen == expected);
    CHECK(order.name == "wxl-test/dummy");
    CHECK(order.record.flags == cap::kNativePassReadsScene);
    CHECK(order.record.target == reinterpret_cast<uint32_t>(target.data()));
    CHECK(order.input.id == reinterpret_cast<uint32_t>(lut.data()));
    REQUIRE(order.params.size() == sizeof params);
    CHECK(std::memcmp(order.params.data(), params, sizeof params) == 0);
}

TEST_CASE("GxCapture direct mode: the frame block and the entries named by a string go into the stream")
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
    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};

    cap::NativeFrameRecord frame{};
    frame.abi     = cap::kNativeFrameAbi;
    frame.event   = cap::kNativeFrameWorldBegin;
    frame.flags   = cap::kNativeFrameWorld;
    frame.seconds = 3601.5;
    frame.view[0] = frame.view[5] = frame.view[10] = frame.view[15] = 1.0f;
    frame.projection[0] = frame.projection[5] = frame.projection[11] = 1.0f;
    frame.projection[10] = 1.000286f;
    frame.projection[14] = -0.2001f;
    const float viewport[6] = { 0, 1, 0, 1, 0, 0.94f };
    std::memcpy(frame.viewport, viewport, sizeof viewport);

    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    const char* why = nullptr;
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    REQUIRE_MESSAGE(gxcap::NativeFrame(&frame, sizeof frame, why), (why ? why : ""));
    cap::NativeFrameRecord bad = frame;
    bad.viewport[5] = 2.0f;
    CHECK_FALSE(gxcap::NativeFrame(&bad, sizeof bad, why));
    gxcap::NativeInputRef inputs[3];
    inputs[0] = { cap::kNativeInputFile, cap::kNativeSamplerLinearWrap, nullptr, 0, "world/maps/2863/2863_mist_ground.ktx2" };
    inputs[1] = { cap::kNativeInputSharedVolume, cap::kNativeSamplerStorage, nullptr, 0x1234u, "wxl-modern-adt:2" };
    inputs[2] = { cap::kNativeInputFile, cap::kNativeSamplerLinearWrap, nullptr, 0, "World/Bad.ktx2" };
    const int32_t one[4] = { 1, 1, 1, 0 };
    CHECK_FALSE(gxcap::NativePass(dev.data(), cap::kNativePassCompute, "wxl-mist/inject", nullptr, 0, inputs, 3, one,
                                  nullptr, why));
    CHECK(std::string(why) == "a file's path not made of segments of a-z 0-9 . _ - split by '/'");
    const int32_t groups[4] = { 4, 2, 1, 0 };
    REQUIRE_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassCompute | cap::kNativePassLinearDepth, "wxl-mist/inject", nullptr, 0, inputs, 2, groups,
                                      nullptr, why),
                    (why ? why : ""));
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct Seen final : cap::StreamSink
    {
        std::vector<cap::NativeFrameRecord> frames;
        std::vector<std::string>            strings;
        cap::NativePassView                 pass{};
        uint64_t                            sharedId = 0;
        uint32_t                            passes = 0;
        bool OnNativeFrame(const cap::NativeFrameRecord& f) override
        {
            frames.push_back(f);
            return true;
        }
        bool OnNativePass(const cap::NativePassView& v) override
        {
            ++passes;
            for (uint32_t i = 0; i < v.record.inputCount; ++i) strings.emplace_back(v.strings[i]);
            sharedId = v.inputs[1].id;
            return true;
        }
    } seen;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, seen, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(seen.frames.size() == 1);
    CHECK(seen.frames[0].seconds == 3601.5);
    CHECK(seen.frames[0].viewport[5] == 0.94f);
    CHECK(seen.passes == 1);
    REQUIRE(seen.strings.size() == 2);
    CHECK(seen.strings[0] == "world/maps/2863/2863_mist_ground.ktx2");
    CHECK(seen.strings[1] == "wxl-modern-adt:2");
    CHECK((seen.sharedId >> 32) == 0x1234u);
}
