// Unit tests for the wxl::vulkan::m2 M2 / MD21 / SKIN / SKEL / .anim parser on synthetic files. The game data
// benchmark is in M2AssetGameDataTest.cpp.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "M2AssetFixtures.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace wxl::vulkan::m2;
using namespace wxl::vulkan::m2::test;

TEST_CASE("M2Asset parses synthetic WotLK MD20 v264 + SKIN") {
    const auto md20Bytes = BuildSyntheticMd20V264();
    M2ModelData model;
    std::string err;
    REQUIRE_MESSAGE(ParseM2(md20Bytes, model, err), err);

    CHECK(model.version == 264u);
    CHECK(!model.isChunkedMd21);
    CHECK(model.name == "TestWotlkModel");
    CHECK(model.globalFlags == M2GlobalFlags::UseTextureCombinerCombo);
    CHECK(model.numSkinProfiles == 1u);
    CHECK(model.boundingBoxMin[0] == doctest::Approx(-1.0f));
    CHECK(model.boundingBoxMax[2] == doctest::Approx(3.0f));
    CHECK(model.boundingSphereRadius == doctest::Approx(3.75f));

    REQUIRE(model.vertices.size() == 4u);
    CHECK(model.vertices[3].pos[0] == doctest::Approx(3.0f));
    CHECK(model.vertices[3].boneWeights[0] == 255u);
    CHECK(model.vertices[3].uv0[0] == doctest::Approx(1.0f));

    REQUIRE(model.materials.size() == 2u);
    CHECK(model.materials[0].flags == 0x04u);
    CHECK(model.materials[1].blendMode == 1u);

    REQUIRE(model.textures.size() == 2u);
    CHECK(model.textures[0].type == 0u);
    CHECK(model.textures[0].filename == "Textures\\TestRock.blp");
    CHECK(model.textures[1].type == 1u);

    REQUIRE(model.texCombinerCombos.size() == 1u);
    CHECK(model.texCombinerCombos[0] == 0x0003u);
    REQUIRE(model.texUnitLookup.size() == 2u);
    CHECK(model.texUnitLookup[1] == -1);

    REQUIRE(model.globalSequences.size() == 1u);
    CHECK(model.globalSequences[0] == 1200u);
    REQUIRE(model.sequences.size() == 3u);
    REQUIRE(model.bones.size() == 2u);
    CHECK(model.bones[0].parentBone == -1);
    CHECK(model.bones[1].parentBone == 0);
    CHECK(model.bones[0].pivot[1] == doctest::Approx(0.50f));

    // Verify bone 0 translation track: seq 0 inline, seq 1 external, seq 2 alias skipped cleanly!
    const M2TrackHeader& tr = model.bones[0].translation;
    REQUIRE(tr.seqRangeCount == 3u);
    const M2TrackSeqRange& r0 = model.tracks.seqRanges[tr.seqRangeOffset + 0u];
    const M2TrackSeqRange& r1 = model.tracks.seqRanges[tr.seqRangeOffset + 1u];
    const M2TrackSeqRange& r2 = model.tracks.seqRanges[tr.seqRangeOffset + 2u];
    CHECK(r0.isExternal == 0u);
    REQUIRE(r0.timeCount == 2u);
    REQUIRE(r0.valueCount == 2u);
    CHECK(model.tracks.timestamps[r0.timeOffset + 1u] == 1000u);
    CHECK(model.tracks.vec3Values[r0.valueOffset + 1u].z == doctest::Approx(6.0f));
    CHECK(r1.isExternal == 1u);
    CHECK(r1.rawTimeFileOffset == 0x1234u);
    CHECK(r1.rawValueFileOffset == 0x2345u);
    CHECK(r2.timeCount == 0u);
    CHECK(r2.valueCount == 0u);

    // Verify texTransform C4Quaternion
    REQUIRE(model.texTransforms.size() == 1u);
    const M2TrackHeader& qr = model.texTransforms[0].rotation;
    CHECK(qr.globalSequence == 0);
    REQUIRE(qr.seqRangeCount == 1u);
    const M2TrackSeqRange& qr0 = model.tracks.seqRanges[qr.seqRangeOffset];
    REQUIRE(qr0.valueCount == 1u);
    CHECK(model.tracks.quatValues[qr0.valueOffset].w == doctest::Approx(0.70710678f));

    // SKIN
    M2Submesh sm{};
    sm.geosetId    = 101u;
    sm.vertexStart = 0u;
    sm.vertexCount = 4u;
    sm.indexStart  = 0u;
    sm.indexCount  = 6u;
    M2Batch bt{};
    bt.submeshIndex  = 0u;
    bt.materialIndex = 1u;
    bt.textureCount  = 1u;
    const auto skinBytes = BuildSyntheticSkin({ 0u, 1u, 2u, 3u }, { 0u, 1u, 2u, 2u, 1u, 3u }, { sm }, { bt }, 64u);

    M2SkinData skin;
    REQUIRE_MESSAGE(ParseM2Skin(skinBytes, static_cast<uint32_t>(model.vertices.size()), skin, err), err);
    CHECK(!skin.usedWideIndices);
    CHECK(!skin.usedWideVertices);
    CHECK(skin.boneCountMax == 64u);
    REQUIRE(skin.indices.size() == 6u);
    CHECK(skin.indices[5] == 3u);
    REQUIRE(skin.submeshes.size() == 1u);
    CHECK(skin.submeshes[0].geosetId == 101u);
    REQUIRE(skin.batches.size() == 1u);
    CHECK(skin.batches[0].materialIndex == 1u);
}

TEST_CASE("M2Asset parses retail MD21 v272 + wide 32-bit SKIN + SKEL parent merge + chunked ANIM") {
    // Wrap synthetic MD20 inside MD21 container with SFID, TXID, SKID, AFID, BFID, LDV1, PFDC.
    auto md20 = BuildSyntheticMd20V264();
    const uint32_t v272 = 272u;
    std::memcpy(md20.data() + 4u, &v272, 4u);

    BinWriter md21;
    md21.AppendChunk(kTagMD21, md20);

    const uint32_t sfidVals[3] = { 10001u, 10002u, 10003u }; // 1 base + 2 LODs
    md21.AppendChunk(kTagSFID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sfidVals), sizeof(sfidVals)));

    const uint32_t txidVals[2] = { 20001u, 0u };
    md21.AppendChunk(kTagTXID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(txidVals), sizeof(txidVals)));

    const uint32_t skidVal = 30001u;
    md21.AppendChunk(kTagSKID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&skidVal), 4u));

    BinWriter afid;
    afid.Append<uint16_t>(4u);
    afid.Append<uint16_t>(0u);
    afid.Append<uint32_t>(40001u);
    md21.AppendChunk(kTagAFID, afid.buf);

    const uint32_t bfidVals[2] = { 50001u, 50002u };
    md21.AppendChunk(kTagBFID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bfidVals), sizeof(bfidVals)));

    BinWriter ldv1;
    ldv1.Append<uint16_t>(4u);
    ldv1.Append<uint16_t>(3u);
    ldv1.Append<float>(200.0f);
    ldv1.Append<uint8_t>(0u);
    ldv1.Append<uint8_t>(1u);
    ldv1.Append<uint8_t>(2u);
    ldv1.Append<uint8_t>(3u);
    ldv1.Append<uint32_t>(0u);
    md21.AppendChunk(kTagLDV1, ldv1.buf);

    const uint8_t pfdcRaw[6] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02 };
    md21.AppendChunk(kTagPFDC, pfdcRaw);

    M2ModelData model;
    std::string err;
    REQUIRE_MESSAGE(ParseM2(md21.buf, model, err), err);
    CHECK(model.isChunkedMd21);
    CHECK(model.version == 272u);
    REQUIRE(model.skinFileIds.size() == 1u);
    CHECK(model.skinFileIds[0] == 10001u);
    REQUIRE(model.lodSkinFileIds.size() == 2u);
    CHECK(model.lodSkinFileIds[1] == 10003u);
    REQUIRE(model.textures.size() == 2u);
    CHECK(model.textures[0].fileDataId == 20001u);
    CHECK(model.skeletonFileId == 30001u);
    REQUIRE(model.animFileIds.size() == 1u);
    CHECK(model.animFileIds[0].fileDataId == 40001u);
    REQUIRE(model.boneFileIds.size() == 2u);
    CHECK(model.lodConfig.present);
    CHECK(model.lodConfig.lodCount == 3u);
    REQUIRE(model.pfdcBytes.size() == 6u);
    CHECK(model.pfdcBytes[0] == 0xDEu);

    // Wide 32-bit SKIN triangle start (level = 1 -> +65536).
    {
        std::vector<uint16_t> verts = { 0u, 1u, 2u, 3u };
        std::vector<uint16_t> tris(65548u + 3u, 0u);
        tris[0] = 0u; tris[1] = 1u; tris[2] = 2u;
        tris[65548u + 0u] = 1u; tris[65548u + 1u] = 2u; tris[65548u + 2u] = 3u;

        M2Submesh sm0{};
        sm0.geosetId = 0u; sm0.level = 0u; sm0.vertexStart = 0u; sm0.vertexCount = 4u; sm0.indexStart = 0u; sm0.indexCount = 3u;
        M2Submesh sm1{};
        sm1.geosetId = 1u; sm1.level = 1u; sm1.vertexStart = 0u; sm1.vertexCount = 4u; sm1.indexStart = 12u; sm1.indexCount = 3u;

        const auto wideSkinBytes = BuildSyntheticSkin(verts, tris, { sm0, sm1 }, {});
        M2SkinData wideSkin;
        REQUIRE_MESSAGE(ParseM2Skin(wideSkinBytes, 4u, wideSkin, err), err);
        CHECK(wideSkin.usedWideIndices);
        REQUIRE(wideSkin.indices.size() == 6u);
        CHECK(wideSkin.submeshes[1].indexStart == 3u);
        CHECK(wideSkin.indices[3] == 1u);
        CHECK(wideSkin.indices[4] == 2u);
        CHECK(wideSkin.indices[5] == 3u);
    }

    // Wide vertex SKIN (> 65535 skin vertices across 2 submeshes straddling 65536).
    {
        constexpr uint32_t kTotalVerts = 70000u;
        std::vector<uint16_t> verts(kTotalVerts);
        for (uint32_t i = 0u; i < kTotalVerts; ++i) {
            verts[i] = static_cast<uint16_t>(i & 0xFFFFu);
        }
        std::vector<uint16_t> tris = {
            0u, 1u, 2u,
            static_cast<uint16_t>(66000u & 0xFFFFu),
            static_cast<uint16_t>(66001u & 0xFFFFu),
            static_cast<uint16_t>(69999u & 0xFFFFu),
        };
        M2Submesh sm0{};
        sm0.vertexStart = 0u; sm0.vertexCount = 40000u; sm0.indexStart = 0u; sm0.indexCount = 3u;
        M2Submesh sm1{};
        sm1.vertexStart = 40000u; sm1.vertexCount = 30000u; sm1.indexStart = 3u; sm1.indexCount = 3u;

        const auto wideVertSkinBytes = BuildSyntheticSkin(verts, tris, { sm0, sm1 }, {});
        M2SkinData wideVertSkin;
        REQUIRE_MESSAGE(ParseM2Skin(wideVertSkinBytes, kTotalVerts, wideVertSkin, err), err);
        CHECK(wideVertSkin.usedWideVertices);
        REQUIRE(wideVertSkin.indices.size() == 6u);
        CHECK(wideVertSkin.indices[3] == 66000u);
        CHECK(wideVertSkin.indices[4] == 66001u);
        CHECK(wideVertSkin.indices[5] == 69999u);
    }

    // LOD SKIN vertexOffset (+0x2C)
    {
        M2Submesh sm{};
        sm.vertexStart = 0u; sm.vertexCount = 3u; sm.indexStart = 0u; sm.indexCount = 3u;
        const auto lodSkinBytes = BuildSyntheticSkin({ 0u, 1u, 2u }, { 0u, 1u, 2u }, { sm }, {}, 100u);
        M2SkinData lodSkin;
        REQUIRE_MESSAGE(ParseM2Skin(lodSkinBytes, 105u, lodSkin, err, true), err);
        CHECK(lodSkin.vertexOffset == 100u);
        REQUIRE(lodSkin.indices.size() == 3u);
        CHECK(lodSkin.indices[0] == 100u);
        CHECK(lodSkin.indices[2] == 102u);
    }

    // SKEL + SKPD parent merge (with swapped bone order by boneNameCRC and alias-of-own sequence)
    {
        M2Sequence pStand{}; pStand.id = 0u; pStand.duration = 2000u; pStand.flags = M2SequenceFlags::InlineData; pStand.aliasNext = 2u;
        M2Sequence pWalk{};  pWalk.id  = 4u; pWalk.duration  = 1000u; pWalk.flags  = M2SequenceFlags::InlineData; pWalk.aliasNext  = 1u;
        M2Sequence pAlias{}; pAlias.id = 99u; pAlias.duration = 2000u; pAlias.flags = M2SequenceFlags::InlineData | M2SequenceFlags::IsAlias; pAlias.aliasNext = 0u;

        const auto parentBytes = BuildSyntheticSkel(
            "ParentSkel", 0u,
            { 0xAAA1u, 0xBBB2u, 0xCCC3u },
            { -1, 0, 0 },
            { pStand, pWalk, pAlias },
            { 0, 1, 2 },
            10.0f, 20.0f,
            { { 4u, 0u, 77001u } });

        M2Sequence cStand{}; cStand.id = 0u; cStand.duration = 2500u; cStand.flags = M2SequenceFlags::InlineData; cStand.aliasNext = 0u;
        // Swap bone 1 and bone 2 in child to verify boneNameCRC matching!
        const auto childBytes = BuildSyntheticSkel(
            "ChildSkel", 30002u,
            { 0xAAA1u, 0xCCC3u, 0xBBB2u },
            { -1, 0, 0 },
            { cStand },
            { 0 },
            99.0f, 0.0f,
            { { 0u, 0u, 88001u } });

        M2SkeletonData parentSkel, childSkel;
        REQUIRE_MESSAGE(ParseM2Skel(parentBytes, parentSkel, err), err);
        REQUIRE_MESSAGE(ParseM2Skel(childBytes, childSkel, err), err);
        CHECK(childSkel.parentSkeletonId == 30002u);

        REQUIRE_MESSAGE(MergeParentSkel(childSkel, parentSkel, &err), err);
        CHECK(childSkel.ownSequenceCount == 1u);
        REQUIRE(childSkel.sequences.size() == 3u);
        CHECK(childSkel.sequences[0].id == 0u);
        CHECK(childSkel.sequences[0].duration == 2500u); // child's Stand kept
        CHECK(childSkel.sequences[1].id == 4u);
        CHECK(childSkel.sequences[1].fromParentSkel == 1u);
        CHECK(childSkel.sequences[2].id == 99u);
        CHECK(childSkel.sequences[2].duration == 2500u); // parent's alias of Stand now plays child's Stand!

        // Check merged bone 0 translation track: seq 0 -> 99.0f (child), seq 1 -> 20.0f (parent), seq 2 -> 99.0f (alias of child)
        const M2TrackHeader& tr = childSkel.bones[0].translation;
        REQUIRE(tr.seqRangeCount == 3u);
        const auto& r0 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 0u];
        const auto& r1 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 1u];
        const auto& r2 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 2u];
        CHECK(childSkel.tracks.vec3Values[r0.valueOffset].x == doctest::Approx(99.0f));
        CHECK(childSkel.tracks.vec3Values[r1.valueOffset].x == doctest::Approx(20.0f));
        CHECK(childSkel.tracks.vec3Values[r2.valueOffset].x == doctest::Approx(99.0f));
        REQUIRE(childSkel.parentAnimFileIds.size() == 1u);
        CHECK(childSkel.parentAnimFileIds[0].fileDataId == 77001u);
    }

    // ANIM: raw stock + chunked AFM2 / AFSB / AFSA
    {
        const uint8_t rawAnim[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        M2AnimData aRaw;
        REQUIRE_MESSAGE(ParseM2Anim(rawAnim, aRaw, err), err);
        CHECK(!aRaw.isChunked);
        CHECK(aRaw.ModelSection().size() == 12u);
        CHECK(aRaw.BoneSection().size() == 12u);

        BinWriter cw;
        const uint8_t mBytes[4] = { 0x11, 0x22, 0x33, 0x44 };
        const uint8_t bBytes[6] = { 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA };
        cw.AppendChunk(kTagAFM2, mBytes);
        cw.AppendChunk(kTagAFSB, bBytes);

        M2AnimData aChunked;
        REQUIRE_MESSAGE(ParseM2Anim(cw.buf, aChunked, err), err);
        CHECK(aChunked.isChunked);
        CHECK(aChunked.hasDistinctBones);
        CHECK(!aChunked.hasDistinctAttachments);
        CHECK(aChunked.ModelSection().size() == 4u);
        CHECK(aChunked.BoneSection().size() == 6u);
        CHECK(aChunked.AttachmentSection().size() == 4u); // falls back to AFM2
    }
}

TEST_CASE("M2Asset rejects hostile, truncated, and OOB inputs cleanly") {
    M2ModelData model;
    M2SkinData skin;
    M2SkeletonData skel;
    M2AnimData anim;
    std::string err;

    // Empty & tiny buffers
    CHECK(!ParseM2({}, model, err));
    CHECK(!err.empty());
    CHECK(!ParseM2Skin({}, 10u, skin, err));
    CHECK(!ParseM2Skel({}, skel, err));
    CHECK(!ParseM2Anim({}, anim, err));

    // Bad magic
    const uint8_t badMagic[16] = { 'B', 'A', 'D', '!', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    CHECK(!ParseM2(badMagic, model, err));
    CHECK(!ParseM2Skin(badMagic, 10u, skin, err));
    CHECK(!ParseM2Skel(badMagic, skel, err));

    // Truncated MD21 chunk size overflow (0xFFFFFFFF)
    {
        BinWriter w;
        w.Append<uint32_t>(kTagMD21);
        w.Append<uint32_t>(0xFFFFFFFFu);
        w.Append<uint32_t>(0u);
        CHECK(!ParseM2(w.buf, model, err));
    }

    // MD20 with integer-overflow vertex count (0x7FFFFFFF)
    {
        auto m = BuildSyntheticMd20V264();
        const uint32_t huge = 0x7FFFFFFFu;
        std::memcpy(m.data() + 0x3Cu, &huge, 4u);
        CHECK(!ParseM2(m, model, err));
    }

    // MD20 with OOB inline keyframe offset
    {
        auto m = BuildSyntheticMd20V264();
        // Corrupt bone 0's inline sequence 0 timestamp offset past EOF
        uint32_t boneOff = 0u;
        std::memcpy(&boneOff, m.data() + 0x30u, 4u);
        uint32_t tsTabOff = 0u;
        std::memcpy(&tsTabOff, m.data() + boneOff + 0x18u, 4u);
        const uint32_t badOff = 0x00F00000u;
        std::memcpy(m.data() + tsTabOff + 4u, &badOff, 4u);
        CHECK(!ParseM2(m, model, err));
    }

    // SKIN referencing model vertex >= modelVertexCount
    {
        M2Submesh sm{};
        sm.vertexStart = 0u; sm.vertexCount = 3u; sm.indexStart = 0u; sm.indexCount = 3u;
        const auto s = BuildSyntheticSkin({ 0u, 1u, 999u }, { 0u, 1u, 2u }, { sm }, {});
        CHECK(!ParseM2Skin(s, 10u, skin, err));
    }

    // Truncated chunked .anim
    {
        BinWriter w;
        w.Append<uint32_t>(kTagAFM2);
        w.Append<uint32_t>(500u);
        w.Append<uint32_t>(0u);
        CHECK(!ParseM2Anim(w.buf, anim, err));
    }
}
