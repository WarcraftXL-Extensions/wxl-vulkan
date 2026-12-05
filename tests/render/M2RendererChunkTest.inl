// Part of M2RendererGpuTest.cpp: the M2MD, M2IN, M2DR and M2CL chunks round-trip and the C44Matrix packing.

TEST_CASE("NativeM2 protocol M2MD/M2IN/M2DR/M2CL round-trip and C44Matrix packing") {
    Writer w;
    const std::string_view skins[1] = { "World\\Tree0100.skin" };
    const std::string_view texs[2]  = { "Textures\\Bark.blp", "Textures\\Leaf.blp" };
    WriteNativeM2Model(w, 0x1122334455667788ull, "World\\Tree01.m2", skins, 1u, texs, 2u);

    float c44[16] = {};
    MakeTranslationScaleC44(10.0f, -20.0f, 30.0f, 2.0f, 3.0f, 4.0f, c44);
    NativeM2InstanceRecord rec{};
    rec.slotId       = 7u;
    rec.lodLevel     = 0u;
    rec.flags        = kNativeM2InstActive | kNativeM2InstHasDiffuseScale;
    rec.diffuseScale = 192u;
    rec.modelKey     = 0x1122334455667788ull;
    PackNativeM2Matrix(c44, rec);

    // Verify row-vector transform equivalence: local (1, 2, 3) * c44 == (1*2+10, 2*3-20, 3*4+30) == (12, -14, 42).
    const float lx = 1.0f, ly = 2.0f, lz = 3.0f;
    CHECK(rec.worldRow0[0] * lx + rec.worldRow0[1] * ly + rec.worldRow0[2] * lz + rec.worldRow0[3] == doctest::Approx(12.0f));
    CHECK(rec.worldRow1[0] * lx + rec.worldRow1[1] * ly + rec.worldRow1[2] * lz + rec.worldRow1[3] == doctest::Approx(-14.0f));
    CHECK(rec.worldRow2[0] * lx + rec.worldRow2[1] * ly + rec.worldRow2[2] * lz + rec.worldRow2[3] == doctest::Approx(42.0f));

    WriteNativeM2Instances(w, &rec, 1u);
    const uint64_t bits[1] = { 1ull << 7u };
    NativeM2DrawHeader drawHdr{};
    drawHdr.flags         = kNativeM2DrawIndoor | kNativeM2DrawHasLighting | kNativeM2DrawViewSpaceSun |
                            kNativeM2DrawHasFog | kNativeM2DrawHasAnimTime;
    drawHdr.wordCount     = 1u;
    drawHdr.animTimeMs    = 123456u;
    drawHdr.sunDir[0]     = 0.0f; drawHdr.sunDir[1]     = -0.6f; drawHdr.sunDir[2]     = -0.8f;
    drawHdr.sunDiffuse[0] = 0.7f; drawHdr.sunDiffuse[1] = 0.75f; drawHdr.sunDiffuse[2] = 0.8f;
    drawHdr.sunAmbient[0] = 0.4f; drawHdr.sunAmbient[1] = 0.45f; drawHdr.sunAmbient[2] = 0.5f;
    drawHdr.fogStart      = 10.0f;
    drawHdr.fogEnd        = 300.0f;
    drawHdr.fogDensity    = 1.25f;
    drawHdr.fogColor[0]   = 0.3f; drawHdr.fogColor[1] = 0.4f; drawHdr.fogColor[2] = 0.5f;
    WriteNativeM2Draw(w, drawHdr, bits);
    WriteNativeM2Clear(w);

    struct TestSink final : StreamSink {
        uint32_t models = 0u, instances = 0u, draws = 0u, clears = 0u, refused = 0u;
        uint64_t lastKey = 0u, lastMask = 0u;
        uint32_t lastSlot = 0u, lastDrawFlags = 0u;
        uint8_t  lastDiffScale = 0u;
        NativeM2DrawHeader lastDrawHdr{};
        std::string lastPath, lastSkin, lastTex1;

        bool OnNativeM2Model(const NativeM2ModelView& m) override {
            ++models;
            lastKey  = m.header.modelKey;
            lastPath = std::string(m.m2Path);
            if (m.header.skinCount > 0u) lastSkin = std::string(m.skinPaths[0]);
            if (m.header.textureCount > 1u) lastTex1 = std::string(m.texturePaths[1]);
            return true;
        }
        bool OnNativeM2Instances(const NativeM2InstanceRecord* recs, uint32_t count) override {
            instances += count;
            if (count > 0u) {
                lastSlot      = recs[0].slotId;
                lastDiffScale = recs[0].diffuseScale;
            }
            return true;
        }
        bool OnNativeM2Draw(const NativeM2DrawHeader& hdr, const uint64_t* visibleBits) override {
            ++draws;
            lastDrawFlags = hdr.flags;
            lastDrawHdr   = hdr;
            if (hdr.wordCount > 0u && visibleBits) lastMask = visibleBits[0];
            return true;
        }
        bool OnNativeM2Clear() override {
            ++clears;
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

    CHECK(sink.models == 1u);
    CHECK(sink.lastKey == 0x1122334455667788ull);
    CHECK(sink.lastPath == "World\\Tree01.m2");
    CHECK(sink.lastSkin == "World\\Tree0100.skin");
    CHECK(sink.lastTex1 == "Textures\\Leaf.blp");
    CHECK(sink.instances == 1u);
    CHECK(sink.lastSlot == 7u);
    CHECK(sink.lastDiffScale == 192u);
    CHECK(sink.draws == 1u);
    CHECK(sink.lastDrawFlags == drawHdr.flags);
    CHECK(sink.lastDrawHdr.animTimeMs == 123456u);
    CHECK(sink.lastDrawHdr.sunAmbient[1] == doctest::Approx(0.45f));
    CHECK(sink.lastDrawHdr.sunDir[2] == doctest::Approx(-0.8f));
    CHECK(sink.lastDrawHdr.fogEnd == doctest::Approx(300.0f));
    CHECK(sink.lastMask == (1ull << 7u));
    CHECK(sink.clears == 1u);
    CHECK(sink.refused == 0u);
}
