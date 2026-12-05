// Part of M2CharacterGpuTest.cpp: the M2TX, M2SB and M2BO chunks round-trip and their validation.

TEST_CASE("NativeM2 protocol M2TX, M2SB, and M2BO round-trip and validation") {
    Writer w;

    NativeM2TexOverrideView texViews[3] = {};
    texViews[0].slotId   = 10u;
    texViews[0].texIndex = 1u;
    texViews[0].kind     = kNativeM2TexOverrideGxTexId;
    texViews[0].gxTexId  = 0x12345678ull;
    texViews[1].slotId   = 10u;
    texViews[1].texIndex = 2u;
    texViews[1].kind     = kNativeM2TexOverrideBlpPath;
    texViews[1].blpPath  = "creature\\wolf\\wolfskin.blp";
    texViews[2].slotId   = 11u;
    texViews[2].kind     = kNativeM2TexOverrideClear;
    WriteNativeM2TexOverrides(w, texViews, 3u);

    NativeM2SplitAnimRecord splitRecs[2] = {};
    splitRecs[0].slotId           = 10u;
    splitRecs[0].flags            = kNativeM2SplitHasUpper | kNativeM2SplitUpperHasBlend;
    splitRecs[0].upperSeqIndex    = 7u;
    splitRecs[0].upperPrevSeqIndex = 2u;
    splitRecs[0].upperTimeMs      = 320u;
    splitRecs[0].upperPrevTimeMs  = 640u;
    splitRecs[0].upperBlendWeight = 0.25f;
    splitRecs[0].upperBoneMask[0] = 0x0000FFFF00000000ull;
    splitRecs[0].upperBoneMask[1] = 0x00000000000000FFull;
    splitRecs[1].slotId           = 12u;
    splitRecs[1].flags            = kNativeM2SplitFollowParent;
    splitRecs[1].followParentSlot = 10u;
    WriteNativeM2SplitAnim(w, splitRecs, 2u);

    NativeM2BoneOverrideEntry boEntries[2] = {};
    boEntries[0].boneIndex = 5u;
    boEntries[0].flags     = 0u;
    const float matA[16]   = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1.5f, -2.0f, 3.25f, 1.0f };
    PackNativeM2BoneMatrix(matA, boEntries[0]);
    boEntries[1].boneIndex = 9u;
    boEntries[1].flags     = kNativeM2BoneOverrideReplace;
    PackNativeM2BoneMatrix(matA, boEntries[1]);
    WriteNativeM2BoneOverrides(w, 10u, boEntries, 2u);
    WriteNativeM2BoneOverrides(w, 11u, nullptr, 0u); // clear

    struct TestSink final : StreamSink {
        struct OwnedTex {
            uint32_t    slotId   = 0u;
            uint16_t    texIndex = 0u;
            uint8_t     kind     = 0u;
            uint64_t    gxTexId  = 0u;
            std::string blpPath;
        };
        std::vector<OwnedTex>                  tex;
        std::vector<NativeM2SplitAnimRecord>   split;
        std::vector<std::pair<uint32_t, std::vector<NativeM2BoneOverrideEntry>>> boneOv;
        uint32_t                               refused = 0u;

        bool OnNativeM2TexOverrides(const NativeM2TexOverrideView* entries, uint32_t count) override {
            for (uint32_t i = 0u; i < count; ++i) {
                tex.push_back({ entries[i].slotId, entries[i].texIndex, entries[i].kind,
                                entries[i].gxTexId, std::string(entries[i].blpPath) });
            }
            return true;
        }
        bool OnNativeM2SplitAnim(const NativeM2SplitAnimRecord* recs, uint32_t count) override {
            split.insert(split.end(), recs, recs + count);
            return true;
        }
        bool OnNativeM2BoneOverrides(uint32_t slotId, const NativeM2BoneOverrideEntry* entries, uint32_t count) override {
            boneOv.emplace_back(slotId, std::vector<NativeM2BoneOverrideEntry>(entries, entries + count));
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
    REQUIRE(sink.tex.size() == 3u);
    CHECK(sink.tex[0].slotId == 10u);
    CHECK(sink.tex[0].kind == kNativeM2TexOverrideGxTexId);
    CHECK(sink.tex[0].gxTexId == 0x12345678ull);
    CHECK(sink.tex[1].kind == kNativeM2TexOverrideBlpPath);
    CHECK(sink.tex[1].blpPath == "creature\\wolf\\wolfskin.blp");
    CHECK(sink.tex[2].kind == kNativeM2TexOverrideClear);

    REQUIRE(sink.split.size() == 2u);
    CHECK(sink.split[0].upperSeqIndex == 7u);
    CHECK(sink.split[0].upperBlendWeight == doctest::Approx(0.25f));
    CHECK(sink.split[0].upperBoneMask[0] == 0x0000FFFF00000000ull);
    CHECK(sink.split[1].followParentSlot == 10u);

    REQUIRE(sink.boneOv.size() == 2u);
    CHECK(sink.boneOv[0].first == 10u);
    REQUIRE(sink.boneOv[0].second.size() == 2u);
    CHECK(sink.boneOv[0].second[0].boneIndex == 5u);
    CHECK(sink.boneOv[0].second[0].row0[3] == doctest::Approx(1.5f));
    CHECK(sink.boneOv[0].second[1].flags == kNativeM2BoneOverrideReplace);
    CHECK(sink.boneOv[1].first == 11u);
    CHECK(sink.boneOv[1].second.empty());

    // Reject unknown flags on M2SB and invalid kind on M2TX.
    NativeM2SplitAnimRecord badSplit{};
    badSplit.flags = 0x80u;
    Writer badW;
    WriteNativeM2SplitAnim(badW, &badSplit, 1u);
    ChunkHeader ch{};
    std::memcpy(&ch, badW.Bytes().data(), sizeof(ch));
    const NativeM2SplitAnimRecord* outS = nullptr;
    uint32_t                       cnt  = 0u;
    const char*                    why  = nullptr;
    CHECK(!DecodeNativeM2SplitAnim(badW.Bytes().data() + sizeof(ch), ch.size, outS, cnt, why));
    CHECK(why != nullptr);

    NativeM2TexOverrideView badTex{};
    badTex.kind = 99u;
    Writer badTW;
    WriteNativeM2TexOverrides(badTW, &badTex, 1u);
    std::memcpy(&ch, badTW.Bytes().data(), sizeof(ch));
    std::vector<NativeM2TexOverrideView> outT;
    why = nullptr;
    CHECK(!DecodeNativeM2TexOverrides(badTW.Bytes().data() + sizeof(ch), ch.size, outT, why));
    CHECK(why != nullptr);
}
