// Vulkan 1.3 GPU & protocol tests for per-instance submesh visibility masks, live sequence cross-fade,
// and async external .skel (SKID/SKPD) + .anim streaming in M2AssetCache and M2Renderer.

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

    struct SyncLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void SyncLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<SyncLogCounters*>(user);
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

    /// Builds a 2-submesh MD20 model: submesh 0 quad on left (x in [-1.4, -0.4]), submesh 1 quad on right (x in [+0.4, +1.4]).
    std::vector<uint8_t> BuildTwoSubmeshM2(const std::string& texFile) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u);
        w.PutAt<float>(0xA0u, -2.0f); w.PutAt<float>(0xA4u, -1.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  2.0f); w.PutAt<float>(0xB0u,  1.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  2.5f);

        M2Vertex verts[8] = {};
        const float leftPos[4][2]  = { { -1.4f, -0.4f }, { -0.4f, -0.4f }, { -0.4f, 0.4f }, { -1.4f, 0.4f } };
        const float rightPos[4][2] = { {  0.4f, -0.4f }, {  1.4f, -0.4f }, {  1.4f, 0.4f }, {  0.4f, 0.4f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0] = leftPos[i][0]; verts[i].pos[1] = leftPos[i][1]; verts[i].normal[2] = 1.0f;
            verts[i].uv0[0] = 0.5f; verts[i].uv0[1] = 0.5f;
            verts[4 + i].pos[0] = rightPos[i][0]; verts[4 + i].pos[1] = rightPos[i][1]; verts[4 + i].normal[2] = 1.0f;
            verts[4 + i].uv0[0] = 0.5f; verts[4 + i].uv0[1] = 0.5f;
        }
        w.Align(4u);
        const size_t vOff = w.AppendBytes(verts, sizeof(verts));
        w.PatchArray(0x3Cu, 8u, static_cast<uint32_t>(vOff));

        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0x00u, 0x05u); // Unlit | TwoSided
        w.PutAt<uint16_t>(matOff + 0x02u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        const size_t fnOff  = w.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        w.Align(4u);
        const size_t texOff = w.Reserve(0x10u);
        w.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(fnOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0 = 0u;
        const size_t   tlOff = w.AppendBytes(&lut0, 2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = w.AppendBytes(&tu0, 2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));
        return w.buf;
    }

    std::vector<uint8_t> BuildTwoSubmeshSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const uint16_t vLut[8]  = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
        const uint16_t tris[12] = { 0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u, 4u, 6u, 7u };
        const size_t   vOff = w.AppendBytes(vLut, sizeof(vLut));
        w.PatchArray(0x04u, 8u, static_cast<uint32_t>(vOff));
        const size_t iOff = w.AppendBytes(tris, sizeof(tris));
        w.PatchArray(0x0Cu, 12u, static_cast<uint32_t>(iOff));
        const size_t bOff = w.Reserve(8u * 4u);
        w.PatchArray(0x14u, 8u, static_cast<uint32_t>(bOff));
        w.Align(4u);

        const size_t smOff = w.Reserve(2u * 0x30u);
        w.PutAt<uint16_t>(smOff + 0x00u, 0u);  w.PutAt<uint16_t>(smOff + 0x04u, 0u); w.PutAt<uint16_t>(smOff + 0x06u, 4u);
        w.PutAt<uint16_t>(smOff + 0x08u, 0u);  w.PutAt<uint16_t>(smOff + 0x0Au, 6u);
        const size_t sm1 = smOff + 0x30u;
        w.PutAt<uint16_t>(sm1 + 0x00u, 101u);  w.PutAt<uint16_t>(sm1 + 0x04u, 4u);   w.PutAt<uint16_t>(sm1 + 0x06u, 4u);
        w.PutAt<uint16_t>(sm1 + 0x08u, 6u);    w.PutAt<uint16_t>(sm1 + 0x0Au, 6u);
        w.PatchArray(0x1Cu, 2u, static_cast<uint32_t>(smOff));

        const size_t btOff = w.Reserve(2u * 0x18u);
        w.PutAt<uint16_t>(btOff + 0x04u, 0u); w.PutAt<uint16_t>(btOff + 0x08u, 0xFFFFu); w.PutAt<uint16_t>(btOff + 0x0Eu, 1u);
        const size_t bt1 = btOff + 0x18u;
        w.PutAt<uint16_t>(bt1 + 0x04u, 1u);   w.PutAt<uint16_t>(bt1 + 0x08u, 0xFFFFu);   w.PutAt<uint16_t>(bt1 + 0x0Eu, 1u);
        w.PatchArray(0x24u, 2u, static_cast<uint32_t>(btOff));
        return w.buf;
    }

    /// Builds an MD21 quad referencing an external skeleton via SKID (zero inline bones in the MD21 payload).
    std::vector<uint8_t> BuildMd21SkidQuad(const std::string& texFile, uint32_t skelFdid) {
        BinWriter md20;
        md20.Reserve(0x138u);
        md20.PutAt<uint32_t>(0x00u, kTagMD20);
        md20.PutAt<uint32_t>(0x04u, 272u);
        md20.PutAt<uint32_t>(0x44u, 1u);
        md20.PutAt<float>(0xA0u, -2.5f); md20.PutAt<float>(0xA4u, -2.0f); md20.PutAt<float>(0xA8u, -1.0f);
        md20.PutAt<float>(0xACu,  2.5f); md20.PutAt<float>(0xB0u,  2.0f); md20.PutAt<float>(0xB4u,  1.0f);
        md20.PutAt<float>(0xB8u,  3.5f);

        M2Vertex verts[4] = {};
        const float q[4][2] = { { -0.35f, -0.35f }, { 0.35f, -0.35f }, { 0.35f, 0.35f }, { -0.35f, 0.35f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0]         = q[i][0];
            verts[i].pos[1]         = q[i][1];
            verts[i].boneWeights[0] = 255u;
            verts[i].boneIndices[0] = 0u;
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

        const uint16_t lut0 = 0u;
        const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
        md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = md20.AppendBytes(&tu0, 2u);
        md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        BinWriter file;
        file.AppendChunk(kTagMD21, md20.buf);
        BinWriter skid;
        skid.Append<uint32_t>(skelFdid);
        file.AppendChunk(kTagSKID, skid.buf);
        return file.buf;
    }

    std::vector<uint8_t> BuildSingleQuadSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const uint16_t vLut[4] = { 0u, 1u, 2u, 3u };
        const uint16_t tris[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t   vOff = w.AppendBytes(vLut, sizeof(vLut));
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

    /// Builds a child .skel with SKPD pointing to parentSkelFdid (0 inline bones -> inherits parent).
    std::vector<uint8_t> BuildChildSkel(uint32_t parentSkelFdid) {
        BinWriter file;
        {
            BinWriter c;
            c.Reserve(16u);
            const char* name = "ChildSkel";
            const size_t off = c.AppendBytes(name, std::strlen(name) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(name) + 1u), static_cast<uint32_t>(off));
            file.AppendChunk(kTagSKL1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(16u);
            c.PutAt<uint32_t>(8u, parentSkelFdid);
            file.AppendChunk(kTagSKPD, c.buf);
        }
        return file.buf;
    }

    /// Builds a parent .skel with 1 bone and 2 sequences:
    ///   Seq 0 (inline, id=0, var=0): translates (0, 0, 0)
    ///   Seq 1 (external AFID, id=4, var=0): translates (+1.2, 0, 0) via external chunked AFSB .anim
    std::vector<uint8_t> BuildParentSkelAndExternalAnim(uint32_t animFdid, std::vector<uint8_t>& outAnimBytes) {
        // Build chunked AFSB .anim payload: times[2]={0, 1000} at offset 0, vals[2]={(+1.2,0,0), (+1.2,0,0)} at offset 8.
        BinWriter afsb;
        const uint32_t extTimes[2] = { 0u, 1000u };
        const M2Vec3   extVals[2]  = { { 1.2f, 0.0f, 0.0f }, { 1.2f, 0.0f, 0.0f } };
        const uint32_t extTimeOff  = static_cast<uint32_t>(afsb.AppendBytes(extTimes, sizeof(extTimes)));
        const uint32_t extValOff   = static_cast<uint32_t>(afsb.AppendBytes(extVals, sizeof(extVals)));
        BinWriter animFile;
        animFile.AppendChunk(kTagAFSB, afsb.buf);
        outAnimBytes = std::move(animFile.buf);

        BinWriter file;
        {
            BinWriter c;
            c.Reserve(16u);
            const char* name = "ParentSkel";
            const size_t off = c.AppendBytes(name, std::strlen(name) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(name) + 1u), static_cast<uint32_t>(off));
            file.AppendChunk(kTagSKL1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(32u);
            const size_t sOff = c.Reserve(2u * 0x40u);
            // Seq 0: Stand (inline)
            c.PutAt<uint16_t>(sOff + 0x00u, 0u);
            c.PutAt<uint32_t>(sOff + 0x04u, 1000u);
            c.PutAt<uint32_t>(sOff + 0x0Cu, M2SequenceFlags::InlineData);
            c.PutAt<uint16_t>(sOff + 0x3Cu, 0xFFFFu);
            // Seq 1: Walk (external .anim, InlineData cleared)
            const size_t s1 = sOff + 0x40u;
            c.PutAt<uint16_t>(s1 + 0x00u, 4u);
            c.PutAt<uint16_t>(s1 + 0x02u, 0u);
            c.PutAt<uint32_t>(s1 + 0x04u, 1000u);
            c.PutAt<uint32_t>(s1 + 0x0Cu, 0u);
            c.PutAt<uint16_t>(s1 + 0x3Cu, 0xFFFFu);
            c.PatchArray(8u, 2u, static_cast<uint32_t>(sOff));
            file.AppendChunk(kTagSKS1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(16u);
            const size_t bOff = c.Reserve(0x58u);
            c.PutAt<int32_t>(bOff + 0x00u, -1);
            c.PutAt<uint32_t>(bOff + 0x04u, M2BoneFlags::Transformed);
            c.PutAt<int16_t>(bOff + 0x08u, -1);
            c.PutAt<uint32_t>(bOff + 0x0Cu, 0x11223344u);
            c.PutAt<uint16_t>(bOff + 0x10u, 1u); // Linear translation
            c.PutAt<int16_t>(bOff + 0x12u, -1);
            c.PutAt<int16_t>(bOff + 0x26u, -1);
            c.PutAt<int16_t>(bOff + 0x3Au, -1);

            const uint32_t t0[1] = { 0u };
            const M2Vec3   v0[1] = { { 0.0f, 0.0f, 0.0f } };
            const size_t   t0Off = c.AppendBytes(t0, sizeof(t0));
            const size_t   v0Off = c.AppendBytes(v0, sizeof(v0));

            c.Align(4u);
            const size_t tArr = c.Reserve(16u);
            c.PatchArray(tArr + 0u, 1u, static_cast<uint32_t>(t0Off));
            c.PatchArray(tArr + 8u, 2u, extTimeOff);
            const size_t vArr = c.Reserve(16u);
            c.PatchArray(vArr + 0u, 1u, static_cast<uint32_t>(v0Off));
            c.PatchArray(vArr + 8u, 2u, extValOff);

            c.PatchArray(bOff + 0x14u, 2u, static_cast<uint32_t>(tArr));
            c.PatchArray(bOff + 0x1Cu, 2u, static_cast<uint32_t>(vArr));
            c.PatchArray(0u, 1u, static_cast<uint32_t>(bOff));
            file.AppendChunk(kTagSKB1, c.buf);
        }
        {
            BinWriter c;
            c.Append<uint16_t>(4u);
            c.Append<uint16_t>(0u);
            c.Append<uint32_t>(animFdid);
            file.AppendChunk(kTagAFID, c.buf);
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

TEST_CASE("M2Renderer GPU per-instance submesh visibility masks and async skel/anim cross-fade") {
    SyncLogCounters logs;
    const Logger    log(SyncLogPrint, &logs);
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

    std::vector<uint8_t> extAnimBytes;
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Bright.blp")]     = MakeSolidBlp2(240u, 80u, 40u);
    vfs[NormalizeM2Path("World\\TwoSub.m2")]         = BuildTwoSubmeshM2("Textures\\Bright.blp");
    vfs[NormalizeM2Path("World\\TwoSub00.skin")]     = BuildTwoSubmeshSkin();
    vfs[NormalizeM2Path("Creature\\ExtUnit.m2")]     = BuildMd21SkidQuad("Textures\\Bright.blp", 9001u);
    vfs[NormalizeM2Path("Creature\\ExtUnit00.skin")] = BuildSingleQuadSkin();
    vfs[NormalizeM2Path("fdid\\9001.skel")]          = BuildChildSkel(9002u);
    vfs[NormalizeM2Path("fdid\\9002.skel")]          = BuildParentSkelAndExternalAnim(9100u, extAnimBytes);
    vfs[NormalizeM2Path("fdid\\9100.anim")]          = extAnimBytes;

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

    const uint64_t twoSubKey = cache.RequestModel({ 0u, "World\\TwoSub.m2", {}, {}, {} });
    const uint64_t extKey    = cache.RequestModel({ 0u, "Creature\\ExtUnit.m2", {}, {}, {} });

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 2u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 2u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2sync-color";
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
    rbDesc.name  = "m2sync-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    float idMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = twoSubKey;
    PackNativeM2Matrix(idMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = extKey;
    PackNativeM2Matrix(idMat, insts[1]);
    renderer.UpsertInstances(insts);

    auto renderPass = [&](uint64_t visBitMask, uint64_t frameSerial, bool doUpload, M2DrawStats& outStats,
                          std::vector<uint8_t>& outRgba) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 2u);
            const GpuM2Model* extModel = cache.Get(extKey);
            REQUIRE(extModel != nullptr);
            CHECK(extModel->hasSkeleton);
            CHECK(extModel->isAnimated);
            CHECK(extModel->skeleton.bones.size() == 1u);
            CHECK(extModel->skeleton.sequences.size() == 2u);
            CHECK(cache.Stats().modelsWithSkel == 1u);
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
        ctx.proj[0]       = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f; // ortho [-2, +2]
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { visBitMask };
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

        outRgba.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outRgba.data(), rb.mapped, outRgba.size());
    };

    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u]; // BGRA -> index 2 is R
    };

    // Part A: Per-instance submesh visibility mask filtering (ortho [-2, +2] -> x=-0.9 is px 17, x=+0.9 is px 46).
    M2DrawStats          st{};
    std::vector<uint8_t> px;

    renderPass(1ull << 0u, 1u, /*doUpload=*/true, st, px);
    CHECK(st.indirectDraws == 2u);
    CHECK(redAt(px, 17u, 32u) > 150u);
    CHECK(redAt(px, 46u, 32u) > 150u);

    // Hide submesh 1 (keep only bit 0): left quad renders, right quad produces 0 pixels.
    renderer.SetInstanceSubmeshMask(0u, 0x1ull, 0ull);
    renderPass(1ull << 0u, 2u, false, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(redAt(px, 17u, 32u) > 150u);
    CHECK(redAt(px, 46u, 32u) == 0u);

    // Hide submesh 0 (keep only bit 1): left quad produces 0 pixels, right quad renders.
    renderer.SetInstanceSubmeshMask(0u, 0x2ull, 0ull);
    renderPass(1ull << 0u, 3u, false, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(redAt(px, 17u, 32u) == 0u);
    CHECK(redAt(px, 46u, 32u) > 150u);

    // Part B: Async external .anim streaming + live sequence & cross-fade sync on slot 1 (SKID->SKPD skeleton).
    // Select external Seq 1 (translates quad center from x=0.0 -> px 32 to x=+1.2 -> px 51).
    NativeM2AnimRecord animRec{};
    animRec.slotId   = 1u;
    animRec.seqIndex = 1u;
    animRec.timeMs   = 500u;
    animRec.flags    = kNativeM2AnimUseCustomTime;
    renderer.UpsertAnimStates({ &animRec, 1u });

    // First draw triggers async .anim load (falls back cleanly to bind pose at x=0 -> px 32 without blocking).
    renderPass(1ull << 1u, 4u, false, st, px);
    CHECK(redAt(px, 32u, 32u) > 150u);

    // Wait for worker to finish parsing fdid\9100.anim.
    const auto animDl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.DrainReadyAnims() == 0u && cache.Stats().externalAnimsLoaded == 0u &&
           std::chrono::steady_clock::now() < animDl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().externalAnimsLoaded == 1u);

    // Next draw evaluates external Seq 1 -> quad shifts to x=+1.2 (px 51), center (px 32) becomes empty.
    renderPass(1ull << 1u, 5u, false, st, px);
    CHECK(redAt(px, 51u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Cross-fade 50% between Seq 1 (+1.2) and Seq 0 (0.0): smoothstep(0.5)=0.5 -> quad centers at x=+0.6 (px 41).
    animRec.prevSeqIndex = 0u;
    animRec.prevTimeMs   = 0u;
    animRec.blendWeight  = 0.5f;
    animRec.flags        = kNativeM2AnimUseCustomTime | kNativeM2AnimHasBlend;
    renderer.UpsertAnimStates({ &animRec, 1u });

    renderPass(1ull << 1u, 6u, false, st, px);
    CHECK(redAt(px, 41u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);
    CHECK(redAt(px, 54u, 32u) == 0u);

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

TEST_CASE("M2Renderer GPU steady-rate M2AN linear clock advancement and immediate pause freeze") {
    // Verify protocol round-trip of kNativeM2AnimSteadyRate.
    {
        NativeM2AnimRecord rec{};
        rec.slotId   = 3u;
        rec.seqIndex = 1u;
        rec.timeMs   = 120u;
        rec.flags    = kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate;
        Writer w;
        WriteNativeM2Anim(w, &rec, 1u);
        ChunkHeader ch{};
        std::memcpy(&ch, w.Bytes().data(), sizeof(ch));
        const NativeM2AnimRecord* outRecs = nullptr;
        uint32_t                  outCnt  = 0u;
        const char*               why     = nullptr;
        REQUIRE(DecodeNativeM2Anim(w.Bytes().data() + sizeof(ch), ch.size, outRecs, outCnt, why));
        REQUIRE(outCnt == 1u);
        CHECK(outRecs[0].flags == (kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate));
    }

    // Verify EffectiveAnimTimeMs helper directly.
    {
        M2InstanceAnimState st{};
        st.timeMs           = 200u;
        st.baseSceneTimeMs  = 1000u;
        st.useCustomTime    = true;
        st.steadyRate       = true;
        st.hasBaseSceneTime = true;
        CHECK(EffectiveAnimTimeMs(st, 1000u) == 200u);
        CHECK(EffectiveAnimTimeMs(st, 1350u) == 550u);
        st.steadyRate = false;
        CHECK(EffectiveAnimTimeMs(st, 1350u) == 200u);
    }

    SyncLogCounters logs;
    const Logger    log(SyncLogPrint, &logs);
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

    auto bindRes   = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    // Build an inline 1-bone M2 whose Seq 0 translates linearly from x=-1.2 (t=0) to x=+1.2 (t=1000 ms).
    const std::string texPath  = "textures\\steady_red.blp";
    const std::string m2Path   = "world\\steady_quad.m2";
    const std::string skinPath = "world\\steady_quad00.skin";

    BinWriter md20;
    md20.Reserve(0x138u);
    md20.PutAt<uint32_t>(0x00u, kTagMD20);
    md20.PutAt<uint32_t>(0x04u, 264u);
    md20.PutAt<uint32_t>(0x44u, 1u);
    md20.PutAt<float>(0xA0u, -2.5f); md20.PutAt<float>(0xA4u, -2.0f); md20.PutAt<float>(0xA8u, -1.0f);
    md20.PutAt<float>(0xACu,  2.5f); md20.PutAt<float>(0xB0u,  2.0f); md20.PutAt<float>(0xB4u,  1.0f);
    md20.PutAt<float>(0xB8u,  3.5f);

    const size_t sOff = md20.Reserve(0x40u);
    md20.PutAt<uint16_t>(sOff + 0x00u, 0u);
    md20.PutAt<uint32_t>(sOff + 0x04u, 1000u);
    md20.PutAt<uint32_t>(sOff + 0x0Cu, M2SequenceFlags::InlineData);
    md20.PutAt<uint16_t>(sOff + 0x3Cu, 0xFFFFu);
    md20.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(sOff));

    const size_t bOff = md20.Reserve(0x58u);
    md20.PutAt<int32_t>(bOff + 0x00u, -1);
    md20.PutAt<uint32_t>(bOff + 0x04u, M2BoneFlags::Transformed);
    md20.PutAt<int16_t>(bOff + 0x08u, -1);
    md20.PutAt<uint16_t>(bOff + 0x10u, 1u); // Linear translation
    md20.PutAt<int16_t>(bOff + 0x12u, -1);
    md20.PutAt<int16_t>(bOff + 0x26u, -1);
    md20.PutAt<int16_t>(bOff + 0x3Au, -1);
    const uint32_t times[2] = { 0u, 1000u };
    const M2Vec3   vals[2]  = { { -1.2f, 0.0f, 0.0f }, { 1.2f, 0.0f, 0.0f } };
    const size_t   tData    = md20.AppendBytes(times, sizeof(times));
    const size_t   vData    = md20.AppendBytes(vals, sizeof(vals));
    const size_t   tArr     = md20.Reserve(8u);
    md20.PatchArray(tArr, 2u, static_cast<uint32_t>(tData));
    const size_t   vArr     = md20.Reserve(8u);
    md20.PatchArray(vArr, 2u, static_cast<uint32_t>(vData));
    md20.PatchArray(bOff + 0x14u, 1u, static_cast<uint32_t>(tArr));
    md20.PatchArray(bOff + 0x1Cu, 1u, static_cast<uint32_t>(vArr));
    md20.PatchArray(0x2Cu, 1u, static_cast<uint32_t>(bOff));

    M2Vertex verts[4] = {};
    const float q[4][2] = { { -0.35f, -0.35f }, { 0.35f, -0.35f }, { 0.35f, 0.35f }, { -0.35f, 0.35f } };
    for (int i = 0; i < 4; ++i) {
        verts[i].pos[0]         = q[i][0];
        verts[i].pos[1]         = q[i][1];
        verts[i].boneWeights[0] = 255u;
        verts[i].boneIndices[0] = 0u;
        verts[i].normal[2]      = 1.0f;
        verts[i].uv0[0]         = 0.5f;
        verts[i].uv0[1]         = 0.5f;
    }
    const size_t vOff = md20.AppendBytes(verts, sizeof(verts));
    md20.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

    const size_t matOff = md20.Reserve(4u);
    md20.PutAt<uint16_t>(matOff, 0x05u);
    md20.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

    const size_t fnOff  = md20.AppendBytes(texPath.c_str(), texPath.size() + 1u);
    md20.Align(4u);
    const size_t texOff = md20.Reserve(0x10u);
    md20.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texPath.size() + 1u), static_cast<uint32_t>(fnOff));
    md20.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

    const uint16_t lut0  = 0u;
    const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
    md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
    const int16_t  tu0   = 0;
    const size_t   tuOff = md20.AppendBytes(&tu0, 2u);
    md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path(texPath)]  = MakeSolidBlp2(255u, 40u, 40u);
    vfs[NormalizeM2Path(m2Path)]   = md20.buf;
    vfs[NormalizeM2Path(skinPath)] = BuildSingleQuadSkin();

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads = 1u;
    cacheDesc.readFile      = [&vfs](const std::string& path, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(path));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };
    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    const uint64_t modelKey = cache.RequestModel({ 0u, m2Path, { skinPath }, {}, {} });

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 1u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    M2Renderer renderer(device, allocator, bindless, cache, &frames);
    const float ident[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    NativeM2InstanceRecord inst{};
    inst.slotId   = 0u;
    inst.flags    = kNativeM2InstActive;
    inst.modelKey = modelKey;
    PackNativeM2Matrix(ident, inst);
    renderer.UpsertInstances({ &inst, 1u });

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc cDesc;
    cDesc.width  = kW;
    cDesc.height = kH;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2-steady-color";
    auto cImgRes = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cImgRes));
    rhi::Image cImg = cImgRes.Value();

    VkImageView           cView = VK_NULL_HANDLE;
    VkImageViewCreateInfo cvCi  = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    cvCi.image                  = cImg.handle;
    cvCi.viewType               = VK_IMAGE_VIEW_TYPE_2D;
    cvCi.format                 = cDesc.format;
    cvCi.subresourceRange       = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    REQUIRE(vk.vkCreateImageView(device.Handle(), &cvCi, nullptr, &cView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use   = rhi::MemoryUse::GpuToCpu;
    rbDesc.name  = "m2-steady-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    auto renderAt = [&](uint32_t animTimeMs, uint64_t frameSerial, bool doUpload, std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 1u);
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
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { 1ull };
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
    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u];
    };

    // Send a SINGLE steady-rate M2AN at timeMs=0; host anchors baseSceneTimeMs on Frame 1 (1000 ms).
    NativeM2AnimRecord steady{};
    steady.slotId   = 0u;
    steady.seqIndex = 0u;
    steady.timeMs   = 0u;
    steady.flags    = kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate;
    renderer.UpsertAnimStates({ &steady, 1u });

    std::vector<uint8_t> px;
    // Frame 1 (scene=1000 ms): t=0 -> x=-1.2 -> px 12.
    renderAt(1000u, 1u, true, px);
    CHECK(redAt(px, 12u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Frame 2 (scene=1500 ms, NO new M2AN): t=500 ms -> x=0.0 -> px 32.
    renderAt(1500u, 2u, false, px);
    CHECK(redAt(px, 32u, 32u) > 150u);
    CHECK(redAt(px, 12u, 32u) == 0u);

    // Frame 3 (scene=2000 ms, NO new M2AN): t=1000 ms -> x=+1.2 -> px 51.
    renderAt(2000u, 3u, false, px);
    CHECK(redAt(px, 51u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Frame 4: pause at t=500 ms (non-steady M2AN) and advance scene to 2800 ms -> stays frozen at px 32.
    NativeM2AnimRecord frozen{};
    frozen.slotId   = 0u;
    frozen.seqIndex = 0u;
    frozen.timeMs   = 500u;
    frozen.flags    = kNativeM2AnimUseCustomTime;
    renderer.UpsertAnimStates({ &frozen, 1u });
    renderAt(2800u, 4u, false, px);
    CHECK(redAt(px, 32u, 32u) > 150u);
    CHECK(redAt(px, 51u, 32u) == 0u);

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
