// Vulkan 1.3 GPU validation & pixel/stencil readback test for wxl-vulkan-render-m2 M2Renderer + NativeM2 protocol.
// Verifies:
//   1. M2MD / M2IN / M2DR / M2CL binary round-trip through wxl::host::capture::ReadChunk + PackNativeM2Matrix row-vector math.
//   2. Full M2Renderer::DrawOpaque rendering Opaque + AlphaKey + TwoSided synthetic M2 models via vkCmdDrawIndexedIndirect
//      into a real B8G8R8A8_UNORM + D24S8/D32S8 Dynamic Rendering pass with WoW D3D9 projection + Y-flip.
//   3. CPU readback of lit textured pixels, AlphaKey cutout (alpha < 128/255 discarded leaving background & stencil 0),
//      semantic stencil == 3 (outdoor M2) and 0x43 (indoor M2 in a second DrawOpaque in the same frame),
//      SIMD frustum culling of off-screen instances, and 0 Vulkan validation errors/warnings.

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

    struct LogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void LogPrint(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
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
        size_t AppendBytes(const void* data, size_t n) {
            const size_t at = Reserve(n);
            if (n > 0u) std::memcpy(buf.data() + at, data, n);
            return at;
        }
        void PatchArray(size_t at, uint32_t count, uint32_t offset) {
            PutAt<uint32_t>(at, count);
            PutAt<uint32_t>(at + 4u, offset);
        }
    };

    // Builds a solid or split-alpha BGRA8 BLP2 texture (16x16, 1 mip).
    // When splitAlpha is true, top half (y < h/2) has alpha=255 and bottom half (y >= h/2) has alpha=20.
    std::vector<uint8_t> MakeQuadBlp2(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, bool splitAlpha) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u); // 'BLP2'
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u; // raw BGRA8
        blp.buf[0x09u] = 8u; // alpha depth
        blp.buf[0x0Au] = 0u;
        blp.buf[0x0Bu] = 0u; // single mip
        blp.PutAt<uint32_t>(0x0Cu, w);
        blp.PutAt<uint32_t>(0x10u, h);

        const size_t byteSize = static_cast<size_t>(w) * h * 4u;
        const size_t off      = blp.Reserve(byteSize);
        for (uint32_t y = 0u; y < h; ++y) {
            const uint8_t a = (splitAlpha && y >= h / 2u) ? 20u : 255u;
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t p = off + (static_cast<size_t>(y) * w + x) * 4u;
                blp.buf[p + 0u] = b;
                blp.buf[p + 1u] = g;
                blp.buf[p + 2u] = r;
                blp.buf[p + 3u] = a;
            }
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, static_cast<uint32_t>(byteSize));
        return blp.buf;
    }

    // Builds a synthetic MD20 quad in the XY plane (z=0), local x in [-1, 1], y in [-1, 1], facing +Z (normal = 0,0,1).
    // Winding: (BL, BR, TR), (BL, TR, TL) -> CCW when viewed from +Z in D3D9 (+Y up) and Vulkan (Y-flipped + CCW).
    std::vector<uint8_t> BuildQuadM2(const std::string& texFile, uint16_t matFlags, uint16_t blendMode) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x10u, 0u);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        // Bounding box [-1, -1, -0.1] .. [1, 1, 0.1], radius 1.5
        w.PutAt<float>(0xA0u, -1.0f);
        w.PutAt<float>(0xA4u, -1.0f);
        w.PutAt<float>(0xA8u, -0.1f);
        w.PutAt<float>(0xACu, 1.0f);
        w.PutAt<float>(0xB0u, 1.0f);
        w.PutAt<float>(0xB4u, 0.1f);
        w.PutAt<float>(0xB8u, 1.5f);

        w.Align(16u);
        const size_t vOff = w.Reserve(4u * sizeof(M2Vertex));
        // v0 = bottom-left (u=0, v=1), v1 = bottom-right (u=1, v=1), v2 = top-right (u=1, v=0), v3 = top-left (u=0, v=0)
        M2Vertex verts[4] = {};
        verts[0].pos[0] = -1.0f; verts[0].pos[1] = -1.0f; verts[0].pos[2] = 0.0f; verts[0].uv0[0] = 0.0f; verts[0].uv0[1] = 1.0f;
        verts[1].pos[0] =  1.0f; verts[1].pos[1] = -1.0f; verts[1].pos[2] = 0.0f; verts[1].uv0[0] = 1.0f; verts[1].uv0[1] = 1.0f;
        verts[2].pos[0] =  1.0f; verts[2].pos[1] =  1.0f; verts[2].pos[2] = 0.0f; verts[2].uv0[0] = 1.0f; verts[2].uv0[1] = 0.0f;
        verts[3].pos[0] = -1.0f; verts[3].pos[1] =  1.0f; verts[3].pos[2] = 0.0f; verts[3].uv0[0] = 0.0f; verts[3].uv0[1] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[0] = 0.0f;
            verts[i].normal[1] = 0.0f;
            verts[i].normal[2] = 1.0f;
            verts[i].boneWeights[0] = 255u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        // 1 material
        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, matFlags);
        w.PutAt<uint16_t>(matOff + 2u, blendMode);
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // 1 static texture
        w.Align(4u);
        const size_t texOff = w.Reserve(16u);
        const size_t strOff = w.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        w.PutAt<uint32_t>(texOff + 0u, 0u); // static type
        w.PutAt<uint32_t>(texOff + 4u, M2TextureFlags::WrapX | M2TextureFlags::WrapY);
        w.PatchArray(texOff + 8u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(strOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        // texLookup = [0], texUnitLookup = [0]
        w.Align(4u);
        const size_t tlOff = w.Reserve(2u);
        w.PutAt<uint16_t>(tlOff, 0u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));

        w.Align(4u);
        const size_t tuOff = w.Reserve(2u);
        w.PutAt<int16_t>(tuOff, 0);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        return w.buf;
    }

    std::vector<uint8_t> BuildQuadSkin(uint16_t shaderId) {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);

        // vertex map [0, 1, 2, 3]
        const size_t vOff = w.Reserve(4u * 2u);
        for (uint16_t i = 0u; i < 4u; ++i) w.PutAt<uint16_t>(vOff + i * 2u, i);
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));

        // 2 CCW triangles: (0, 1, 2), (0, 2, 3)
        const uint16_t idx[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t iOff     = w.AppendBytes(idx, sizeof(idx));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));

        // 1 submesh (48 B)
        w.Align(4u);
        const size_t smOff = w.Reserve(48u);
        w.PutAt<uint16_t>(smOff + 4u, 0u); // vertexStart
        w.PutAt<uint16_t>(smOff + 6u, 4u); // vertexCount
        w.PutAt<uint16_t>(smOff + 8u, 0u); // indexStart
        w.PutAt<uint16_t>(smOff + 10u, 6u); // indexCount
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(smOff));

        // 1 batch (24 B)
        w.Align(4u);
        const size_t bOff = w.Reserve(24u);
        w.PutAt<uint16_t>(bOff + 2u, shaderId);
        w.PutAt<uint16_t>(bOff + 4u, 0u);     // submeshIndex
        w.PutAt<uint16_t>(bOff + 8u, 0xFFFFu);// colorIndex
        w.PutAt<uint16_t>(bOff + 10u, 0u);    // materialIndex
        w.PutAt<uint16_t>(bOff + 14u, 1u);    // textureCount
        w.PutAt<uint16_t>(bOff + 16u, 0u);    // textureComboIndex
        w.PutAt<uint16_t>(bOff + 18u, 0u);    // texCoordComboIndex
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(bOff));

        return w.buf;
    }

    void TransitionImage(const VolkDeviceTable& vk,
                         VkCommandBuffer cmd,
                         VkImage img,
                         VkImageAspectFlags aspect,
                         VkImageLayout oldLayout,
                         VkImageLayout newLayout,
                         VkPipelineStageFlags2 srcStage,
                         VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage,
                         VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask        = srcStage;
        b.srcAccessMask       = srcAccess;
        b.dstStageMask        = dstStage;
        b.dstAccessMask       = dstAccess;
        b.oldLayout           = oldLayout;
        b.newLayout           = newLayout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image               = img;
        b.subresourceRange    = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep  = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u;
        dep.pImageMemoryBarriers    = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Builds a simple WoW/D3D9 row-major orthographic projection mapping x in [-2, 2], y in [-2, 2], z in [0, 10] -> [-1,1]x[-1,1]x[0,1].
    void MakeOrthoD3dRowMajor(float halfW, float halfH, float zNear, float zFar, float out[16]) {
        std::memset(out, 0, 16 * sizeof(float));
        out[0]  = 1.0f / halfW;
        out[5]  = 1.0f / halfH;
        out[10] = 1.0f / (zFar - zNear);
        out[14] = -zNear / (zFar - zNear);
        out[15] = 1.0f;
    }

    void MakeTranslationScaleC44(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
        std::memset(out, 0, 16 * sizeof(float));
        out[0]  = sx;
        out[5]  = sy;
        out[10] = sz;
        out[12] = tx;
        out[13] = ty;
        out[14] = tz;
        out[15] = 1.0f;
    }

} // namespace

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

TEST_CASE("M2Renderer Vulkan 1.3 GPU validation: Opaque + AlphaKey + stencil + SIMD frustum cull") {
    LogCounters counters;
    const Logger log(LogPrint, &counters);
    ProbeOptions probeOpt;
    probeOpt.validation = true;

    auto ctxRes = Context::Create(probeOpt, log);
    if (!ctxRes) {
        MESSAGE("No Vulkan 1.3 GPU adapter meeting the floor: " << ctxRes.Failure().what);
        return;
    }

    Context&        context   = *ctxRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device&    device    = context.Device();
    rhi::Allocator& allocator = context.Allocator();
    const auto&     vk        = device.Vk();

    // Pick a depth-stencil format supported by this GPU.
    VkFormat depthFormat = VK_FORMAT_D24_UNORM_S8_UINT;
    {
        VkFormatProperties props = {};
        vkGetPhysicalDeviceFormatProperties(device.Adapter().handle, depthFormat, &props);
        if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            depthFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        }
    }

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    // Virtual filesystem with 2 synthetic M2 static doodads: an orange Opaque single-sided quad, and a green
    // AlphaKey two-sided quad (top opaque A=255, bottom transparent A=20 -> discarded!).
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Orange.blp")]   = MakeQuadBlp2(16u, 16u, 240u, 140u, 30u, false);
    vfs[NormalizeM2Path("Textures\\LeafCut.blp")]  = MakeQuadBlp2(16u, 16u, 40u, 220u, 50u, true);
    vfs[NormalizeM2Path("World\\OpaqueBox.m2")]    = BuildQuadM2("Textures\\Orange.blp", 0u /* Lit, Cull */, 0u /* Opaque */);
    vfs[NormalizeM2Path("World\\OpaqueBox00.skin")] = BuildQuadSkin(0x00u);
    vfs[NormalizeM2Path("World\\LeafCut.m2")]      = BuildQuadM2("Textures\\LeafCut.blp", 0x04u /* TwoSided */, 1u /* AlphaKey */);
    vfs[NormalizeM2Path("World\\LeafCut00.skin")]  = BuildQuadSkin(0x10u);

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads = 2u;
    cacheDesc.readFile = [&vfs](const std::string& path, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(path));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };

    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    M2Renderer   renderer(device, allocator, bindless, cache, &frames);

    // Regression coverage for WoW CTexture::m_filename (+0x6C) conventions:
    // CreateBlpTexture strips ".blp" (and some paths carry a leading '\'), and
    // TextureCreateSolid writes "SolidTexture" (must fall back to M2 tex.filename / TXID).
    const uint64_t keyOpaque = cache.RequestModel({ 0u, "World\\OpaqueBox.m2", {}, {}, { "\\Textures\\Orange" } });
    const uint64_t keyAlpha  = cache.RequestModel({ 0u, "World\\LeafCut.m2", {}, {}, { "SolidTexture" } });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 2u && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 2u);

    // Create 64x64 B8G8R8A8_UNORM color target + depth-stencil target + readback buffers.
    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc colorDesc;
    colorDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    colorDesc.width  = kW;
    colorDesc.height = kH;
    colorDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    colorDesc.name   = "m2test-color";
    auto colorRes = allocator.CreateImage(colorDesc);
    REQUIRE(static_cast<bool>(colorRes));
    rhi::Image colorImg = colorRes.Value();

    VkImageViewCreateInfo civ = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    civ.image            = colorImg.handle;
    civ.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    civ.format           = colorDesc.format;
    civ.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    VkImageView colorView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &civ, nullptr, &colorView) == VK_SUCCESS);

    rhi::ImageDesc depthDesc;
    depthDesc.format = depthFormat;
    depthDesc.width  = kW;
    depthDesc.height = kH;
    depthDesc.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    depthDesc.name   = "m2test-depth";
    auto depthRes = allocator.CreateImage(depthDesc);
    REQUIRE(static_cast<bool>(depthRes));
    rhi::Image depthImg = depthRes.Value();

    VkImageViewCreateInfo div = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    div.image            = depthImg.handle;
    div.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    div.format           = depthFormat;
    div.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 1u, 0u, 1u };
    VkImageView depthView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &div, nullptr, &depthView) == VK_SUCCESS);

    rhi::BufferDesc colRbDesc;
    colRbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    colRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    colRbDesc.use   = rhi::MemoryUse::GpuToCpu;
    colRbDesc.name  = "m2test-color-rb";
    auto colRbRes   = allocator.CreateBuffer(colRbDesc);
    REQUIRE(static_cast<bool>(colRbRes));
    rhi::Buffer colRb = colRbRes.Value();

    rhi::BufferDesc stRbDesc;
    stRbDesc.size  = static_cast<uint64_t>(kW) * kH;
    stRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    stRbDesc.use   = rhi::MemoryUse::GpuToCpu;
    stRbDesc.name  = "m2test-stencil-rb";
    auto stRbRes   = allocator.CreateBuffer(stRbDesc);
    REQUIRE(static_cast<bool>(stRbRes));
    rhi::Buffer stRb = stRbRes.Value();

    // Upsert 4 instances:
    //   slot 0: Opaque orange quad at (-1.0, +0.5, 2.0), scale 0.6 -> top-left quadrant (outdoor pass)
    //   slot 1: AlphaKey green quad at (+1.0, 0.0, 2.0), scale 0.8 -> right half (top opaque, bottom discarded!)
    //   slot 2: Opaque quad way off-screen at (500.0, 500.0, 2.0) -> culled by SIMD CullVisible!
    //   slot 3: Opaque orange quad at (-1.0, -1.0, 2.0), scale 0.5 -> bottom-left quadrant (indoor pass, stencil 0x43!)
    NativeM2InstanceRecord recs[4] = {};
    auto fillInst = [&](uint32_t slot, uint64_t key, float tx, float ty, float tz, float sc) {
        float c44[16] = {};
        MakeTranslationScaleC44(tx, ty, tz, sc, sc, 1.0f, c44);
        recs[slot].slotId   = slot;
        recs[slot].flags    = kNativeM2InstActive;
        recs[slot].modelKey = key;
        PackNativeM2Matrix(c44, recs[slot]);
    };
    fillInst(0u, keyOpaque, -1.0f,  0.8f, 2.0f, 0.6f);
    fillInst(1u, keyAlpha,   1.0f,  0.0f, 2.0f, 0.8f);
    fillInst(2u, keyOpaque, 500.0f, 500.0f, 2.0f, 1.0f);
    fillInst(3u, keyOpaque, -1.0f, -1.0f, 2.0f, 0.5f);
    renderer.UpsertInstances(recs);
    CHECK(renderer.ActiveSlotCount() == 4u);

    // Record upload + clear + 2 DrawOpaque calls (outdoor + indoor) + readback in one frame.
    core::FrameSlot* slot = frames.Begin();
    REQUIRE(slot != nullptr);
    VkCommandBuffer cmd = slot->commands;

    const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
    REQUIRE(fr.modelsUploaded == 2u);
    REQUIRE(fr.texturesUploaded == 2u);

    // Clear color to (R=10, G=20, B=40, A=255) and depth/stencil to (1.0f, 0).
    TransitionImage(vk, cmd, colorImg.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkClearColorValue bg = { { 10.0f / 255.0f, 20.0f / 255.0f, 40.0f / 255.0f, 1.0f } };
    const VkImageSubresourceRange cRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    vk.vkCmdClearColorImage(cmd, colorImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg, 1u, &cRange);
    TransitionImage(vk, cmd, colorImg.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    const VkImageAspectFlags dsAspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    TransitionImage(vk, cmd, depthImg.handle, dsAspect,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkClearDepthStencilValue dsClear = { 1.0f, 0u };
    const VkImageSubresourceRange  dRange  = { dsAspect, 0u, 1u, 0u, 1u };
    vk.vkCmdClearDepthStencilImage(cmd, depthImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsClear, 1u, &dRange);
    TransitionImage(vk, cmd, depthImg.handle, dsAspect,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    M2DrawContext ctx;
    ctx.colorView   = colorView;
    ctx.colorFormat = colorDesc.format;
    ctx.depthView   = depthView;
    ctx.depthFormat = depthFormat;
    ctx.hasStencil  = true;
    ctx.renderArea  = { { 0, 0 }, { kW, kH } };
    ctx.viewport    = { 0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 0.94f };
    ctx.scissor     = { { 0, 0 }, { kW, kH } };

    // Identity view (camera at origin looking along +Z), ortho [-2,2]x[-2,2], z in [0, 10].
    ctx.view[0] = ctx.view[5] = ctx.view[10] = ctx.view[15] = 1.0f;
    MakeOrthoD3dRowMajor(2.0f, 2.0f, 0.0f, 10.0f, ctx.proj);
    ctx.cameraPos[0] = 0.0f; ctx.cameraPos[1] = 0.0f; ctx.cameraPos[2] = 0.0f;

    // Sun pointing straight from +Z so NdotL == 1.0 on front-facing quads.
    ctx.sunDir[0] = 0.0f; ctx.sunDir[1] = 0.0f; ctx.sunDir[2] = 1.0f;
    ctx.directColor[0]  = 0.7f; ctx.directColor[1]  = 0.7f; ctx.directColor[2]  = 0.7f;
    ctx.ambientColor[0] = 0.2f; ctx.ambientColor[1] = 0.2f; ctx.ambientColor[2] = 0.2f;
    ctx.colorsAreLinear = false; // direct sRGB multipliers: 0.7 + 0.2 = 0.9 total lighting
    ctx.flipClipY       = true;
    ctx.frameSerial     = 1u;

    // Pass 1 (Outdoor): slots 0 (opaque), 1 (alphakey), 2 (off-screen -> culled!). Stencil = 3.
    ctx.stencilRef = kSceneTagM2;
    const uint64_t outdoorBits[1] = { (1ull << 0u) | (1ull << 1u) | (1ull << 2u) };
    const M2DrawStats stOut = renderer.DrawOpaque(cmd, slot->index, ctx, outdoorBits);
    CHECK(stOut.visibleSlots == 3u);
    CHECK(stOut.culledInstances == 1u);
    CHECK(stOut.drawnInstances == 2u);
    CHECK(stOut.indirectDraws == 2u);
    CHECK(stOut.modelsDrawn == 2u);

    // Pass 2 (Indoor, SAME frame!): slot 3 (bottom-left). Stencil = 3 | 0x40 = 0x43.
    ctx.stencilRef = kSceneTagM2 | kSceneTagIndoorBit;
    const uint64_t indoorBits[1] = { 1ull << 3u };
    const M2DrawStats stIn = renderer.DrawOpaque(cmd, slot->index, ctx, indoorBits);
    CHECK(stIn.visibleSlots == 1u);
    CHECK(stIn.culledInstances == 0u);
    CHECK(stIn.drawnInstances == 1u);
    CHECK(stIn.indirectDraws == 1u);

    // Copy color & stencil to GpuToCpu readback buffers.
    TransitionImage(vk, cmd, colorImg.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy cCopy = {};
    cCopy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
    cCopy.imageExtent      = { kW, kH, 1u };
    vk.vkCmdCopyImageToBuffer(cmd, colorImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, colRb.handle, 1u, &cCopy);

    TransitionImage(vk, cmd, depthImg.handle, dsAspect,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy sCopy = {};
    sCopy.imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 0u, 1u };
    sCopy.imageExtent      = { kW, kH, 1u };
    vk.vkCmdCopyImageToBuffer(cmd, depthImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stRb.handle, 1u, &sCopy);

    REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
    REQUIRE(frames.WaitIdle());

    allocator.Invalidate(colRb);
    allocator.Invalidate(stRb);
    const auto* bgra    = static_cast<const uint8_t*>(colRb.mapped);
    const auto* stencil = static_cast<const uint8_t*>(stRb.mapped);

    auto pixelAt = [&](uint32_t x, uint32_t y, uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& st) {
        const size_t i = static_cast<size_t>(y) * kW + x;
        b  = bgra[i * 4u + 0u];
        g  = bgra[i * 4u + 1u];
        r  = bgra[i * 4u + 2u];
        st = stencil[i];
    };

    // Pixel mapping (ortho [-2,2]x[-2,2], Y flipped to top-down):
    //   px = (wx / 2 * 0.5 + 0.5) * 64, py = (0.5 - wy / 2 * 0.5) * 64
    //   Slot 0 center (-1.0, +0.8) -> px = 16, py = 19 (Opaque orange, outdoor stencil = 3)
    //   Slot 1 top half (+1.0, +0.4) -> px = 48, py = 25 (AlphaKey opaque green, outdoor stencil = 3)
    //   Slot 1 bottom half (+1.0, -0.4) -> px = 48, py = 38 (AlphaKey discarded! background RGB=(10,20,40), stencil = 0)
    //   Slot 3 center (-1.0, -1.0) -> px = 16, py = 48 (Opaque orange, indoor stencil = 0x43)
    uint8_t r = 0, g = 0, b = 0, st = 0;

    // 1. Outdoor opaque orange quad
    pixelAt(16u, 19u, r, g, b, st);
    CHECK(r > 180u);
    CHECK(g > 100u);
    CHECK(b < 50u);
    CHECK(st == kSceneTagM2);

    // 2. AlphaKey opaque top half (green)
    pixelAt(48u, 25u, r, g, b, st);
    CHECK(g > 170u);
    CHECK(r < 60u);
    CHECK(b < 70u);
    CHECK(st == kSceneTagM2);

    // 3. AlphaKey cutout bottom half (discarded -> untouched background + stencil 0)
    pixelAt(48u, 38u, r, g, b, st);
    CHECK(r == 10u);
    CHECK(g == 20u);
    CHECK(b == 40u);
    CHECK(st == 0u);

    // 4. Indoor opaque orange quad (second DrawOpaque in same frame -> stencil 3 | 0x40 = 0x43)
    pixelAt(16u, 48u, r, g, b, st);
    CHECK(r > 180u);
    CHECK(st == (kSceneTagM2 | kSceneTagIndoorBit));

    // Clean teardown & validation check.
    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();

    allocator.Destroy(stRb);
    allocator.Destroy(colRb);
    vk.vkDestroyImageView(device.Handle(), depthView, nullptr);
    allocator.Destroy(depthImg);
    vk.vkDestroyImageView(device.Handle(), colorView, nullptr);
    allocator.Destroy(colorImg);

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
