/// Vulkan 1.3 GPU and protocol tests for replaceable textures, Follow collections, FaceBones, and PFDC physics.

#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace wxl::vulkan::m2;
using namespace wxl::host::capture;
using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::m2;

namespace {

    struct CharLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void CharLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<CharLogCounters*>(user);
        c->errors += (level == LogLevel::Error) ? 1u : 0u;
        c->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* pfx = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", pfx, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    struct BinWriter {
        std::vector<uint8_t> buf;

        void Align(size_t a) {
            while (buf.size() % a != 0u) buf.push_back(0u);
        }
        size_t Reserve(size_t n) {
            const size_t at = buf.size();
            buf.resize(at + n, 0u);
            return at;
        }
        template <typename T>
        void PutAt(size_t at, const T& v) {
            std::memcpy(buf.data() + at, &v, sizeof(T));
        }
        template <typename T>
        size_t Append(const T& v) {
            const size_t at = Reserve(sizeof(T));
            PutAt(at, v);
            return at;
        }
        size_t AppendBytes(const void* data, size_t n) {
            const size_t at = Reserve(n);
            if (n > 0u) std::memcpy(buf.data() + at, data, n);
            return at;
        }
        void PatchArray(size_t at, uint32_t count, uint32_t offset) {
            PutAt<uint32_t>(at, count);
            PutAt<uint32_t>(at + 4u, offset);
        }
        void AppendChunk(uint32_t tag, std::span<const uint8_t> payload) {
            Append<uint32_t>(tag);
            Append<uint32_t>(static_cast<uint32_t>(payload.size()));
            AppendBytes(payload.data(), payload.size());
        }
    };

    std::vector<uint8_t> MakeSolidBlp2(uint8_t r, uint8_t g, uint8_t b) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u);
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u;
        blp.buf[0x09u] = 8u;
        blp.PutAt<uint32_t>(0x0Cu, 8u);
        blp.PutAt<uint32_t>(0x10u, 8u);
        const size_t off = blp.Reserve(8u * 8u * 4u);
        for (size_t i = 0u; i < 64u; ++i) {
            blp.buf[off + i * 4u + 0u] = b;
            blp.buf[off + i * 4u + 1u] = g;
            blp.buf[off + i * 4u + 2u] = r;
            blp.buf[off + i * 4u + 3u] = 255u;
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, 8u * 8u * 4u);
        return blp.buf;
    }

    std::vector<uint8_t> BuildSingleQuadSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const uint16_t vLut[4] = { 0u, 1u, 2u, 3u };
        const uint16_t tris[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t   vOff    = w.AppendBytes(vLut, sizeof(vLut));
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));
        const size_t iOff = w.AppendBytes(tris, sizeof(tris));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));
        const size_t bOff = w.Reserve(4u * 4u);
        w.PatchArray(0x14u, 4u, static_cast<uint32_t>(bOff));
        w.Align(4u);
        const size_t smOff = w.Reserve(0x30u);
        w.PutAt<uint16_t>(smOff + 0x06u, 4u);
        w.PutAt<uint16_t>(smOff + 0x0Au, 6u);
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(smOff));
        const size_t btOff = w.Reserve(0x18u);
        w.PutAt<uint16_t>(btOff + 0x08u, 0xFFFFu);
        w.PutAt<uint16_t>(btOff + 0x0Eu, 1u);
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(btOff));
        return w.buf;
    }

    /// Builds an MD20 quad whose sole texture is replaceable (type = 11, empty filename).
    std::vector<uint8_t> BuildReplaceableQuadM2() {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u);
        w.PutAt<float>(0xA0u, -1.0f); w.PutAt<float>(0xA4u, -1.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  1.0f); w.PutAt<float>(0xB0u,  1.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  2.0f);

        M2Vertex verts[4] = {};
        const float q[4][2] = { { -0.4f, -0.4f }, { 0.4f, -0.4f }, { 0.4f, 0.4f }, { -0.4f, 0.4f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0]    = q[i][0];
            verts[i].pos[1]    = q[i][1];
            verts[i].normal[2] = 1.0f;
            verts[i].uv0[0]    = 0.5f;
            verts[i].uv0[1]    = 0.5f;
        }
        w.Align(4u);
        const size_t vOff = w.AppendBytes(verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0x00u, 0x05u); // Unlit | TwoSided
        w.PutAt<uint16_t>(matOff + 0x02u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // M2Texture: type = 11 (creature skin 1), flags = 3 (WrapX | WrapY), empty filename.
        const size_t texOff = w.Reserve(0x10u);
        w.PutAt<uint32_t>(texOff + 0x00u, 11u);
        w.PutAt<uint32_t>(texOff + 0x04u, 3u);
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0  = 0u;
        const size_t   tlOff = w.AppendBytes(&lut0, 2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = w.AppendBytes(&tu0, 2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));
        return w.buf;
    }

    /// Builds a 2-bone skinned MD21 model with configurable bone CRCs, physics flag, and optional PFDC chunk.
    std::vector<uint8_t> BuildRiggedQuadMd21(const std::string& texFile,
                                             uint8_t skinnedBoneIndex,
                                             uint32_t bone0Crc,
                                             uint32_t bone1Crc,
                                             bool bone1Physics,
                                             float bone0PivotY,
                                             float bone1PivotY,
                                             float quadCenterY,
                                             bool attachPfdc) {
        BinWriter md20;
        md20.Reserve(0x138u);
        md20.PutAt<uint32_t>(0x00u, kTagMD20);
        md20.PutAt<uint32_t>(0x04u, 272u);
        md20.PutAt<uint32_t>(0x44u, 1u);
        md20.PutAt<float>(0xA0u, -3.0f); md20.PutAt<float>(0xA4u, -3.0f); md20.PutAt<float>(0xA8u, -3.0f);
        md20.PutAt<float>(0xACu,  3.0f); md20.PutAt<float>(0xB0u,  3.0f); md20.PutAt<float>(0xB4u,  3.0f);
        md20.PutAt<float>(0xB8u,  5.0f);

        // 1 sequence (inline, duration 1000 ms)
        const size_t seqOff = md20.Reserve(0x40u);
        md20.PutAt<uint32_t>(seqOff + 0x04u, 1000u);
        md20.PutAt<uint32_t>(seqOff + 0x0Cu, M2SequenceFlags::InlineData);
        md20.PutAt<uint16_t>(seqOff + 0x3Cu, 0xFFFFu);
        md20.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(seqOff));

        // 2 bones (0x58 bytes each): bone 0 root, bone 1 child of 0.
        const size_t boneOff = md20.Reserve(2u * 0x58u);
        // Bone 0
        md20.PutAt<int32_t>(boneOff + 0x00u, -1);
        md20.PutAt<uint32_t>(boneOff + 0x04u, M2BoneFlags::Transformed);
        md20.PutAt<int16_t>(boneOff + 0x08u, -1);
        md20.PutAt<uint32_t>(boneOff + 0x0Cu, bone0Crc);
        md20.PutAt<int16_t>(boneOff + 0x12u, -1);
        md20.PutAt<int16_t>(boneOff + 0x26u, -1);
        md20.PutAt<int16_t>(boneOff + 0x3Au, -1);
        md20.PutAt<float>(boneOff + 0x50u, bone0PivotY);

        // Bone 1 (0x400 = M2BoneFlag::Physics)
        const size_t b1 = boneOff + 0x58u;
        md20.PutAt<int32_t>(b1 + 0x00u, -1);
        md20.PutAt<uint32_t>(b1 + 0x04u, M2BoneFlags::Transformed | (bone1Physics ? 0x400u : 0u));
        md20.PutAt<int16_t>(b1 + 0x08u, 0);
        md20.PutAt<uint32_t>(b1 + 0x0Cu, bone1Crc);
        md20.PutAt<int16_t>(b1 + 0x12u, -1);
        md20.PutAt<int16_t>(b1 + 0x26u, -1);
        md20.PutAt<int16_t>(b1 + 0x3Au, -1);
        md20.PutAt<float>(b1 + 0x50u, bone1PivotY);
        md20.PatchArray(0x2Cu, 2u, static_cast<uint32_t>(boneOff));

        // 4 vertices skinned to skinnedBoneIndex
        M2Vertex verts[4] = {};
        const float q[4][2] = { { -0.28f, -0.28f }, { 0.28f, -0.28f }, { 0.28f, 0.28f }, { -0.28f, 0.28f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0]         = q[i][0];
            verts[i].pos[1]         = q[i][1] + quadCenterY;
            verts[i].boneWeights[0] = 255u;
            verts[i].boneIndices[0] = skinnedBoneIndex;
            verts[i].normal[2]      = 1.0f;
            verts[i].uv0[0]         = 0.5f;
            verts[i].uv0[1]         = 0.5f;
        }
        md20.Align(4u);
        const size_t vOff = md20.AppendBytes(verts, sizeof(verts));
        md20.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        const size_t matOff = md20.Reserve(4u);
        md20.PutAt<uint16_t>(matOff + 0x00u, 0x05u);
        md20.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        const size_t fnOff = md20.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        md20.Align(4u);
        const size_t texOff = md20.Reserve(0x10u);
        md20.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(fnOff));
        md20.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0  = 0u;
        const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
        md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = md20.AppendBytes(&tu0, 2u);
        md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        BinWriter file;
        file.AppendChunk(kTagMD21, md20.buf);

        if (attachPfdc) {
            BinWriter pfdc;
            auto pushSub = [&](const char tag[4], const void* payload, uint32_t sz) {
                pfdc.AppendBytes(tag, 4u);
                pfdc.Append<uint32_t>(sz);
                if (sz > 0u) pfdc.AppendBytes(payload, sz);
            };
            const uint32_t ver = 1u;
            pushSub("SYHP", &ver, 4u);
            uint8_t        body[28] = {};
            const uint16_t bIdx     = 1u;
            const float    mass     = 1.5f;
            const float    drag     = 0.05f;
            std::memcpy(body + 2u, &bIdx, 2u);
            std::memcpy(body + 16u, &mass, 4u);
            std::memcpy(body + 20u, &drag, 4u);
            pushSub("4YDB", body, sizeof(body));
            uint16_t join[4] = { 0u, 0u, 0u, 0u };
            pushSub("NIOJ", join, sizeof(join));
            uint8_t     shj[28] = {};
            const float coneRad = 1.0f;
            std::memcpy(shj + 24u, &coneRad, 4u);
            pushSub("2JHS", shj, sizeof(shj));
            file.AppendChunk(kTagPFDC, pfdc.buf);
        }

        return file.buf;
    }

    void BarrierImg(const VolkDeviceTable& vk,
                    VkCommandBuffer cmd,
                    VkImage img,
                    VkImageAspectFlags aspect,
                    VkImageLayout oldL,
                    VkImageLayout newL,
                    VkPipelineStageFlags2 srcS,
                    VkAccessFlags2 srcA,
                    VkPipelineStageFlags2 dstS,
                    VkAccessFlags2 dstA) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = srcS; b.srcAccessMask = srcA; b.dstStageMask = dstS; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL; b.image = img;
        b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u; dep.pImageMemoryBarriers = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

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

TEST_CASE("M2Renderer GPU per-instance replaceable textures (live GX ID + async BLP) in single indirect draw") {
    CharLogCounters logs;
    const Logger    log(CharLogPrint, &logs);
    ProbeOptions    probeOpt;
    probeOpt.validation = true;

    auto contextRes = Context::Create(probeOpt, log);
    if (!contextRes) {
        MESSAGE("Vulkan 1.3 GPU unavailable: " << contextRes.Failure().what);
        return;
    }
    Context&        context   = *contextRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device&    device    = context.Device();
    rhi::Allocator& allocator = context.Allocator();
    const auto&     vk        = device.Vk();

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Creature\\SkinGreen.blp")]  = MakeSolidBlp2(20u, 230u, 30u);
    vfs[NormalizeM2Path("Creature\\ReplQuad.m2")]     = BuildReplaceableQuadM2();
    vfs[NormalizeM2Path("Creature\\ReplQuad00.skin")] = BuildSingleQuadSkin();

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads = 1u;
    cacheDesc.readFile      = [&vfs](const std::string& p, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(p));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };

    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    M2Renderer   renderer(device, allocator, bindless, cache, &frames);

    const uint64_t modelKey = cache.RequestModel({ 0u, "Creature\\ReplQuad.m2", {}, {}, {} });
    const auto     dl       = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 1u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 1u);

    // Create two synthetic live GX textures (solid blue and solid red) registered in Bindless.
    auto makeSolidLiveTex = [&](float r, float g, float b, rhi::Image& outImg, VkImageView& outView, uint32_t& outSlot) {
        rhi::ImageDesc d;
        d.format = VK_FORMAT_R8G8B8A8_UNORM;
        d.width  = 4u;
        d.height = 4u;
        d.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        d.name   = "live-gx-tex";
        auto res = allocator.CreateImage(d);
        REQUIRE(static_cast<bool>(res));
        outImg = res.Value();

        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = outImg.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = d.format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        REQUIRE(vk.vkCreateImageView(device.Handle(), &iv, nullptr, &outView) == VK_SUCCESS);

        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        BarrierImg(vk, slot->commands, outImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue       cv    = { { r, g, b, 1.0f } };
        const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vk.vkCmdClearColorImage(slot->commands, outImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &range);
        BarrierImg(vk, slot->commands, outImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        outSlot = bindless.AddImage(outView);
        REQUIRE(outSlot != core::kNoSlot);
    };

    rhi::Image  blueImg{}, redImg{};
    VkImageView blueView = VK_NULL_HANDLE, redView = VK_NULL_HANDLE;
    uint32_t    blueSlot = core::kNoSlot, redSlot = core::kNoSlot;
    makeSolidLiveTex(0.05f, 0.10f, 0.95f, blueImg, blueView, blueSlot);
    makeSolidLiveTex(0.95f, 0.08f, 0.08f, redImg, redView, redSlot);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2char-color";
    auto cRes    = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cRes));
    rhi::Image cImg = cRes.Value();

    VkImageViewCreateInfo civ = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    civ.image = cImg.handle; civ.viewType = VK_IMAGE_VIEW_TYPE_2D; civ.format = cDesc.format;
    civ.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    VkImageView cView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &civ, nullptr, &cView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use   = rhi::MemoryUse::GpuToCpu;
    rbDesc.name  = "m2char-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    // Two instances of the SAME model side-by-side: slot 0 at x=-0.9 (px 17), slot 1 at x=+0.9 (px 46).
    float leftMat[16]  = { 1,0,0,0, 0,1,0,0, 0,0,1,0, -0.9f,0,2,1 };
    float rightMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0,  0.9f,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = modelKey;
    PackNativeM2Matrix(leftMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = modelKey;
    PackNativeM2Matrix(rightMat, insts[1]);
    renderer.UpsertInstances(insts);

    // Slot 0 uses live GX texture ID 777; slot 1 uses async file-backed BLP Creature\SkinGreen.blp.
    renderer.SetInstanceGxTexOverride(0u, 0u, 777ull);
    renderer.SetInstanceBlpTexOverride(1u, 0u, "Creature\\SkinGreen.blp");

    // Flush once the worker finishes decoding both the model and the standalone BLP texture.
    const uint64_t greenKey = HashM2Path(NormalizeM2Path("Creature\\SkinGreen.blp"));
    uint32_t       totalModelsUploaded = 0u;
    uint32_t       totalTexUploaded    = 0u;
    const auto     blpDl               = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((totalModelsUploaded < 1u || cache.GetTextureSlot(greenKey) == core::kNoSlot) &&
           std::chrono::steady_clock::now() < blpDl) {
        core::FrameSlot* upSlot = frames.Begin();
        REQUIRE(upSlot != nullptr);
        const FlushResult fr = cache.FlushPendingUploads(upSlot->commands, *upSlot->staging, &frames);
        totalModelsUploaded += fr.modelsUploaded;
        totalTexUploaded += fr.texturesUploaded;
        REQUIRE(frames.Submit(*upSlot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        if (totalModelsUploaded < 1u || cache.GetTextureSlot(greenKey) == core::kNoSlot) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(totalModelsUploaded == 1u);
    REQUIRE(totalTexUploaded >= 1u);
    REQUIRE(cache.GetTextureSlot(greenKey) != core::kNoSlot);

    uint32_t liveGxSlot = blueSlot;
    auto resolveGx = [](void* user, uint64_t gxTexId) -> uint32_t {
        if (gxTexId == 777ull) {
            return *static_cast<uint32_t*>(user);
        }
        return core::kNoSlot;
    };

    auto renderPass = [&](uint64_t frameSerial, M2DrawStats& outStats, std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue       bg     = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkImageSubresourceRange cRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vk.vkCmdClearColorImage(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg, 1u, &cRange);
        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        M2DrawContext ctx;
        ctx.colorView          = cView;
        ctx.colorFormat        = cDesc.format;
        ctx.hasStencil         = false;
        ctx.renderArea         = { { 0, 0 }, { kW, kH } };
        ctx.viewport           = { 0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f };
        ctx.scissor            = { { 0, 0 }, { kW, kH } };
        ctx.view[0]            = ctx.view[5] = ctx.view[10] = ctx.view[15] = 1.0f;
        ctx.proj[0]            = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f;
        ctx.flipClipY          = true;
        ctx.frameSerial        = frameSerial;
        ctx.enableAnimLod      = false;
        ctx.resolveGxTexture   = resolveGx;
        ctx.resolveGxTextureUser = &liveGxSlot;

        const uint64_t bits[1] = { 0x3ull };
        outStats = renderer.DrawOpaque(cmd, slot->index, ctx, bits);

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        copy.imageExtent      = { kW, kH, 1u };
        vk.vkCmdCopyImageToBuffer(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1u, &copy);
        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        allocator.Invalidate(rb);

        outBgra.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outBgra.data(), rb.mapped, outBgra.size());
    };

    M2DrawStats          st{};
    std::vector<uint8_t> px;
    renderPass(1u, st, px);

    // Both instances batch into a single indirect draw while sampling distinct per-instance textures!
    CHECK(st.indirectDraws == 1u);
    const size_t leftIdx  = (32u * kW + 17u) * 4u;
    const size_t rightIdx = (32u * kW + 46u) * 4u;
    // Left (slot 0, live GX blue): B > 180, R < 40
    CHECK(px[leftIdx + 0u] > 180u);
    CHECK(px[leftIdx + 2u] < 40u);
    // Right (slot 1, async BLP green): G > 180, R < 40, B < 50
    CHECK(px[rightIdx + 1u] > 180u);
    CHECK(px[rightIdx + 2u] < 40u);
    CHECK(px[rightIdx + 0u] < 50u);

    // Simulate live PlayerHdSheet recomposition: swap live GX bindless slot from blue -> red with zero new M2TX chunks!
    liveGxSlot = redSlot;
    renderPass(2u, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(px[leftIdx + 2u] > 180u); // now red
    CHECK(px[leftIdx + 0u] < 40u);
    CHECK(px[rightIdx + 1u] > 180u); // still green

    bindless.RemoveImage(blueSlot, frames);
    bindless.RemoveImage(redSlot, frames);
    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    vk.vkDestroyImageView(device.Handle(), blueView, nullptr);
    vk.vkDestroyImageView(device.Handle(), redView, nullptr);
    allocator.Destroy(blueImg);
    allocator.Destroy(redImg);
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(cImg);

    CHECK(logs.errors == 0u);
    CHECK(logs.warnings == 0u);
}

TEST_CASE("M2Renderer GPU Follow collection bone CRC matching, FaceBones override, and PFDC physics") {
    CharLogCounters logs;
    const Logger    log(CharLogPrint, &logs);
    ProbeOptions    probeOpt;
    probeOpt.validation = true;

    auto contextRes = Context::Create(probeOpt, log);
    if (!contextRes) {
        MESSAGE("Vulkan 1.3 GPU unavailable: " << contextRes.Failure().what);
        return;
    }
    Context&        context   = *contextRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device&    device    = context.Device();
    rhi::Allocator& allocator = context.Allocator();
    const auto&     vk        = device.Vk();

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    // Parent model: bone 0 (CRC 0xAAA1, root), bone 1 (CRC 0xBBB2, chest).
    // Follow child model: bone 0 (CRC 0xBBB2, matches parent bone 1!), bone 1 (PFDC pendulum hanging below bone 0).
    // Child quad is skinned to child bone 1 (at y=-0.6 below pivot y=0.0).
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Armor.blp")]     = MakeSolidBlp2(240u, 200u, 40u);
    vfs[NormalizeM2Path("Character\\Parent.m2")]     = BuildRiggedQuadMd21(
        "Textures\\Armor.blp", 0u, 0xAAA1u, 0xBBB2u, false, 0.5f, 0.0f, 1.5f, false);
    vfs[NormalizeM2Path("Character\\Parent00.skin")] = BuildSingleQuadSkin();
    vfs[NormalizeM2Path("Character\\FollowCape.m2")] = BuildRiggedQuadMd21(
        "Textures\\Armor.blp", 1u, 0xBBB2u, 0xCCC3u, true, 0.0f, -0.5f, -1.2f, true);
    vfs[NormalizeM2Path("Character\\FollowCape00.skin")] = BuildSingleQuadSkin();

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads = 1u;
    cacheDesc.readFile      = [&vfs](const std::string& p, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(p));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };

    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    M2Renderer   renderer(device, allocator, bindless, cache, &frames);

    const uint64_t parentKey = cache.RequestModel({ 0u, "Character\\Parent.m2", {}, {}, {} });
    const uint64_t followKey = cache.RequestModel({ 0u, "Character\\FollowCape.m2", {}, {}, {} });
    const auto     dl        = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 2u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 2u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2follow-color";
    auto cRes    = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cRes));
    rhi::Image cImg = cRes.Value();

    VkImageViewCreateInfo civ = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    civ.image = cImg.handle; civ.viewType = VK_IMAGE_VIEW_TYPE_2D; civ.format = cDesc.format;
    civ.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    VkImageView cView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &civ, nullptr, &cView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use   = rhi::MemoryUse::GpuToCpu;
    rbDesc.name  = "m2follow-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    float idMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = parentKey;
    PackNativeM2Matrix(idMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = followKey;
    PackNativeM2Matrix(idMat, insts[1]);
    renderer.UpsertInstances(insts);

    // Bind slot 1 as a Follow collection of parent slot 0.
    NativeM2SplitAnimRecord followRec{};
    followRec.slotId           = 1u;
    followRec.flags            = kNativeM2SplitFollowParent;
    followRec.followParentSlot = 0u;
    renderer.UpsertSplitAnims({ &followRec, 1u });

    // Apply a FaceBones/procedural override shifting parent bone 1 (CRC 0xBBB2) by +1.0 in X.
    NativeM2BoneOverrideEntry faceOv{};
    faceOv.boneIndex       = 1u;
    faceOv.flags           = 0u;
    const float shiftX[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 1.0f,0,0,1 };
    PackNativeM2BoneMatrix(shiftX, faceOv);
    renderer.UpsertBoneOverrides(0u, { &faceOv, 1u });

    auto renderFrame = [&](uint64_t frameSerial, uint32_t animTimeMs, bool doUpload, float windStrength,
                           std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 2u);
            const GpuM2Model* followModel = cache.Get(followKey);
            REQUIRE(followModel != nullptr);
            CHECK(followModel->physicsRig.valid);
        }

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue       bg     = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkImageSubresourceRange cRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vk.vkCmdClearColorImage(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg, 1u, &cRange);
        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        M2DrawContext ctx;
        ctx.colorView     = cView;
        ctx.colorFormat   = cDesc.format;
        ctx.hasStencil    = false;
        ctx.renderArea    = { { 0, 0 }, { kW, kH } };
        ctx.viewport      = { 0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f };
        ctx.scissor       = { { 0, 0 }, { kW, kH } };
        ctx.view[0]       = ctx.view[5] = ctx.view[10] = ctx.view[15] = 1.0f;
        ctx.proj[0]       = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f;
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.animTimeMs    = animTimeMs;
        ctx.windDir[0]    = 1.0f;
        ctx.windStrength  = windStrength;
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { 0x3ull };
        (void)renderer.DrawOpaque(cmd, slot->index, ctx, bits);

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        copy.imageExtent      = { kW, kH, 1u };
        vk.vkCmdCopyImageToBuffer(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1u, &copy);
        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        allocator.Invalidate(rb);

        outBgra.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outBgra.data(), rb.mapped, outBgra.size());
    };

    // Frame 1 (zero wind): Follow cape inherits parent bone 1's +1.0 X FaceBones shift -> centered at x=+1.0 (px 48), y=-1.2 (px 51).
    std::vector<uint8_t> px0;
    renderFrame(1u, 1000u, true, 0.0f, px0);
    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u];
    };
    CHECK(redAt(px0, 48u, 51u) > 150u); // shifted to x=+1.0 via Follow CRC match + parent FaceBones override!
    CHECK(redAt(px0, 32u, 51u) == 0u);  // origin x=0.0 is empty!

    // Step 25 frames with strong +X wind: PFDC pendulum deflects child cape centroid further right in +X.
    auto computeCentroidX = [&](const std::vector<uint8_t>& bgra) -> float {
        double sumX = 0.0;
        double cnt  = 0.0;
        for (uint32_t y = 26u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                if (redAt(bgra, x, y) > 100u) {
                    sumX += static_cast<double>(x);
                    cnt += 1.0;
                }
            }
        }
        return (cnt > 0.0) ? static_cast<float>(sumX / cnt) : 0.0f;
    };

    const float restCentroidX = computeCentroidX(px0);
    std::vector<uint8_t> pxWind;
    for (uint32_t f = 2u; f <= 26u; ++f) {
        renderFrame(f, 1000u + (f - 1u) * 16u, false, 4.0f, pxWind);
    }
    const float windCentroidX = computeCentroidX(pxWind);
    CHECK(windCentroidX > restCentroidX + 1.0f);

    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(cImg);

    CHECK(logs.errors == 0u);
    CHECK(logs.warnings == 0u);
}
