// Part of M2StateSyncGpuTest.cpp: the M2SV and M2AN chunks round-trip and their validation.

TEST_CASE("NativeM2 protocol M2SV and M2AN round-trip and validation") {
    Writer w;

    NativeM2SubmeshVisRecord visRecs[2] = {};
    visRecs[0].slotId  = 5u;
    visRecs[0].flags   = 0u;
    visRecs[0].mask[0] = 0x0000000000000005ull;
    visRecs[0].mask[1] = 0x8000000000000001ull;
    visRecs[0].mask[2] = 0x0000000000000004ull;
    visRecs[0].mask[3] = 0xFFFFFFFFFFFFFFFFull;
    visRecs[1].slotId  = 9u;
    visRecs[1].flags   = kNativeM2SubmeshVisAllVisible;
    visRecs[1].mask[0] = ~0ull;
    visRecs[1].mask[1] = ~0ull;
    visRecs[1].mask[2] = ~0ull;
    visRecs[1].mask[3] = ~0ull;
    WriteNativeM2SubmeshVis(w, visRecs, 2u);

    NativeM2AnimRecord animRecs[2] = {};
    animRecs[0].slotId       = 5u;
    animRecs[0].seqIndex     = 12u;
    animRecs[0].prevSeqIndex = 3u;
    animRecs[0].timeMs       = 450u;
    animRecs[0].prevTimeMs   = 900u;
    animRecs[0].blendWeight  = 0.35f;
    animRecs[0].flags        = kNativeM2AnimUseCustomTime | kNativeM2AnimHasBlend;
    animRecs[1].slotId       = 9u;
    animRecs[1].flags        = kNativeM2AnimClear;
    WriteNativeM2Anim(w, animRecs, 2u);

    struct TestSink final : StreamSink {
        std::vector<NativeM2SubmeshVisRecord> vis;
        std::vector<NativeM2AnimRecord>       anim;
        uint32_t                              refused = 0u;

        bool OnNativeM2SubmeshVis(const NativeM2SubmeshVisRecord* recs, uint32_t count) override {
            vis.insert(vis.end(), recs, recs + count);
            return true;
        }
        bool OnNativeM2Anim(const NativeM2AnimRecord* recs, uint32_t count) override {
            anim.insert(anim.end(), recs, recs + count);
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    StreamState st;
    const auto& bytes = w.Bytes();
    size_t      at    = 0u;
    while (at < bytes.size()) {
        ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    REQUIRE(sink.vis.size() == 2u);
    CHECK(sink.vis[0].slotId == 5u);
    CHECK(sink.vis[0].mask[0] == 0x5ull);
    CHECK(sink.vis[0].mask[1] == 0x8000000000000001ull);
    CHECK(sink.vis[0].mask[2] == 0x4ull);
    CHECK(sink.vis[0].mask[3] == 0xFFFFFFFFFFFFFFFFull);
    CHECK(sink.vis[1].flags == kNativeM2SubmeshVisAllVisible);

    REQUIRE(sink.anim.size() == 2u);
    CHECK(sink.anim[0].slotId == 5u);
    CHECK(sink.anim[0].seqIndex == 12u);
    CHECK(sink.anim[0].prevSeqIndex == 3u);
    CHECK(sink.anim[0].timeMs == 450u);
    CHECK(sink.anim[0].prevTimeMs == 900u);
    CHECK(sink.anim[0].blendWeight == doctest::Approx(0.35f));
    CHECK(sink.anim[1].flags == kNativeM2AnimClear);

    // Reject unknown flags on M2SV and M2AN.
    NativeM2SubmeshVisRecord badVis{};
    badVis.flags = 0x80u;
    Writer badW;
    WriteNativeM2SubmeshVis(badW, &badVis, 1u);
    const NativeM2SubmeshVisRecord* outVis = nullptr;
    uint32_t                        cnt    = 0u;
    const char*                     why    = nullptr;
    ChunkHeader                     ch{};
    std::memcpy(&ch, badW.Bytes().data(), sizeof(ch));
    CHECK(!DecodeNativeM2SubmeshVis(badW.Bytes().data() + sizeof(ch), ch.size, outVis, cnt, why));
    CHECK(why != nullptr);
}
