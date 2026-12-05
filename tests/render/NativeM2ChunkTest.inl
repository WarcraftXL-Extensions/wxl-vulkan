// Part of GxReplayTest.cpp: the NativeM2 chunks written and read back through ReadChunk.

TEST_CASE("NativeM2 M2SV and M2AN chunks round-trip through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2SubmeshVisRecord vis{};
    vis.slotId  = 42u;
    vis.flags   = 0u;
    vis.mask[0] = 0x0F0F0F0F0F0F0F0Full;
    vis.mask[1] = 0x0000000000000003ull;
    vis.mask[2] = 0xAAAAAAAAAAAAAAAAull;
    vis.mask[3] = 0x5555555555555555ull;
    cap::WriteNativeM2SubmeshVis(w, &vis, 1u);

    cap::NativeM2AnimRecord anim{};
    anim.slotId       = 42u;
    anim.seqIndex     = 7u;
    anim.prevSeqIndex = 0u;
    anim.timeMs       = 320u;
    anim.prevTimeMs   = 110u;
    anim.blendWeight  = 0.25f;
    anim.flags        = cap::kNativeM2AnimUseCustomTime | cap::kNativeM2AnimHasBlend;
    cap::WriteNativeM2Anim(w, &anim, 1u);

    struct Sink final : cap::StreamSink {
        uint32_t visCount  = 0u;
        uint32_t animCount = 0u;
        uint32_t refused   = 0u;
        cap::NativeM2SubmeshVisRecord lastVis{};
        cap::NativeM2AnimRecord       lastAnim{};

        bool OnNativeM2SubmeshVis(const cap::NativeM2SubmeshVisRecord* recs, uint32_t count) override {
            visCount += count;
            if (count > 0u) lastVis = recs[0];
            return true;
        }
        bool OnNativeM2Anim(const cap::NativeM2AnimRecord* recs, uint32_t count) override {
            animCount += count;
            if (count > 0u) lastAnim = recs[0];
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    CHECK(sink.visCount == 1u);
    CHECK(sink.lastVis.slotId == 42u);
    CHECK(sink.lastVis.mask[0] == 0x0F0F0F0F0F0F0F0Full);
    CHECK(sink.lastVis.mask[1] == 0x3ull);
    CHECK(sink.lastVis.mask[2] == 0xAAAAAAAAAAAAAAAAull);
    CHECK(sink.lastVis.mask[3] == 0x5555555555555555ull);
    CHECK(sink.animCount == 1u);
    CHECK(sink.lastAnim.slotId == 42u);
    CHECK(sink.lastAnim.seqIndex == 7u);
    CHECK(sink.lastAnim.timeMs == 320u);
    CHECK(sink.lastAnim.blendWeight == doctest::Approx(0.25f));
}

TEST_CASE("NativeM2 M2IN fadeAlpha and M2DR transparent pass flags round-trip through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2InstanceRecord inst{};
    inst.slotId       = 7u;
    inst.flags        = cap::kNativeM2InstActive | cap::kNativeM2InstHasDiffuseScale | cap::kNativeM2InstHasFadeAlpha;
    inst.diffuseScale = 200u;
    inst.fadeAlpha    = 128u;
    inst.modelKey     = 0x123456789ABCDEF0ull;
    cap::WriteNativeM2Instances(w, &inst, 1u);

    cap::NativeM2DrawHeader hdr{};
    hdr.flags      = cap::kNativeM2DrawTransparent | cap::kNativeM2DrawHasAnimTime;
    hdr.wordCount  = 1u;
    hdr.animTimeMs = 12345u;
    const uint64_t visBits[1] = { 1ull << 7u };
    cap::WriteNativeM2Draw(w, hdr, visBits);

    struct Sink final : cap::StreamSink {
        cap::NativeM2InstanceRecord lastInst{};
        cap::NativeM2DrawHeader     lastDraw{};
        uint64_t                    lastBits  = 0ull;
        uint32_t                    instCount = 0u;
        uint32_t                    drawCount = 0u;
        uint32_t                    refused   = 0u;

        bool OnNativeM2Instances(const cap::NativeM2InstanceRecord* recs, uint32_t count) override {
            instCount += count;
            if (count > 0u) lastInst = recs[0];
            return true;
        }
        bool OnNativeM2Draw(const cap::NativeM2DrawHeader& h, const uint64_t* bits) override {
            ++drawCount;
            lastDraw = h;
            if (h.wordCount > 0u && bits) lastBits = bits[0];
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    CHECK(sink.instCount == 1u);
    CHECK(sink.lastInst.slotId == 7u);
    CHECK(sink.lastInst.fadeAlpha == 128u);
    CHECK((sink.lastInst.flags & cap::kNativeM2InstHasFadeAlpha) != 0u);
    CHECK(sink.drawCount == 1u);
    CHECK((sink.lastDraw.flags & cap::kNativeM2DrawTransparent) != 0u);
    CHECK(sink.lastDraw.animTimeMs == 12345u);
    CHECK(sink.lastBits == (1ull << 7u));
}

TEST_CASE("NativeM2 M2MT custom model tint chunk round-trips through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2ModelTintRecord recs[2]{};
    recs[0].slotId      = 19u;
    recs[0].flags       = 0u;
    recs[0].diffuse[0]  = 0.83f;
    recs[0].diffuse[1]  = 0.80f;
    recs[0].diffuse[2]  = 0.11f;
    recs[0].emissive[0] = 0.20f;
    recs[0].emissive[1] = 0.10f;
    recs[0].emissive[2] = 0.00f;

    recs[1].slotId     = 20u;
    recs[1].flags      = cap::kNativeM2TintClear;
    recs[1].diffuse[0] = recs[1].diffuse[1] = recs[1].diffuse[2] = 1.0f;
    cap::WriteNativeM2ModelTint(w, recs, 2u);

    struct Sink final : cap::StreamSink {
        std::vector<cap::NativeM2ModelTintRecord> received;
        uint32_t                                  refused = 0u;

        bool OnNativeM2ModelTint(const cap::NativeM2ModelTintRecord* r, uint32_t count) override {
            received.insert(received.end(), r, r + count);
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    REQUIRE(sink.received.size() == 2u);
    CHECK(sink.received[0].slotId == 19u);
    CHECK(sink.received[0].flags == 0u);
    CHECK(sink.received[0].diffuse[0] == doctest::Approx(0.83f));
    CHECK(sink.received[0].diffuse[1] == doctest::Approx(0.80f));
    CHECK(sink.received[0].diffuse[2] == doctest::Approx(0.11f));
    CHECK(sink.received[0].emissive[0] == doctest::Approx(0.20f));
    CHECK(sink.received[0].emissive[1] == doctest::Approx(0.10f));
    CHECK(sink.received[0].emissive[2] == doctest::Approx(0.00f));
    CHECK(sink.received[1].slotId == 20u);
    CHECK(sink.received[1].flags == cap::kNativeM2TintClear);
}
