// Vulkan 1.3 GPU validation test for wxl-vulkan-render-m2 M2AssetCache:
//   1. Submits multiple synthetic M2 models (MD20, MD21 with wide 32-bit skin indices + parent .skel merge,
//      LOD skins, shared & unique BLP2 textures with mipmaps, and a missing model) across worker threads.
//   2. Calls FlushPendingUploads() inside a frame command buffer, submits and waits idle.
//   3. Verifies valid GpuOnly VkBuffers, non-zero BDA addresses, valid bindless texture & sampler slots,
//      exact cross-model BLP deduplication, ref-counted texture eviction, and 0 Vulkan validation errors/warnings.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace wxl::vulkan::m2;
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

    // Builds a valid BLP2 BGRA8 (encoding=3) texture with full mip chain.
    std::vector<uint8_t> MakeBgra8Blp2(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u); // 'BLP2'
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u; // raw BGRA8
        blp.buf[0x09u] = 8u; // alpha depth
        blp.buf[0x0Au] = 0u;
        blp.buf[0x0Bu] = 1u; // has mips
        blp.PutAt<uint32_t>(0x0Cu, w);
        blp.PutAt<uint32_t>(0x10u, h);

        uint32_t lw = w, lh = h;
        for (uint32_t m = 0u; m < 16u; ++m) {
            const size_t byteSize = static_cast<size_t>(lw) * lh * 4u;
            const size_t off      = blp.Reserve(byteSize);
            for (size_t i = 0u; i < static_cast<size_t>(lw) * lh; ++i) {
                blp.buf[off + i * 4u + 0u] = b;
                blp.buf[off + i * 4u + 1u] = g;
                blp.buf[off + i * 4u + 2u] = r;
                blp.buf[off + i * 4u + 3u] = a;
            }
            blp.PutAt<uint32_t>(0x14u + m * 4u, static_cast<uint32_t>(off));
            blp.PutAt<uint32_t>(0x54u + m * 4u, static_cast<uint32_t>(byteSize));
            if (lw == 1u && lh == 1u) break;
            lw = (std::max)(lw >> 1u, 1u);
            lh = (std::max)(lh >> 1u, 1u);
        }
        return blp.buf;
    }

    // Builds a valid BLP2 BC3 / DXT5 (encoding=2, preferred=7) texture with 2 mips (8x8 and 4x4).
    std::vector<uint8_t> MakeBc3Blp2() {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u);
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 2u; // DXT
        blp.buf[0x09u] = 8u; // alpha
        blp.buf[0x0Au] = 7u; // BC3 / DXT5
        blp.buf[0x0Bu] = 1u; // mips
        blp.PutAt<uint32_t>(0x0Cu, 8u);
        blp.PutAt<uint32_t>(0x10u, 8u);

        const size_t off0 = blp.Reserve(4u * 16u); // 8x8 -> 2x2 blocks = 64 bytes
        const size_t off1 = blp.Reserve(1u * 16u); // 4x4 -> 1x1 block  = 16 bytes
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off0));
        blp.PutAt<uint32_t>(0x18u, static_cast<uint32_t>(off1));
        blp.PutAt<uint32_t>(0x54u, 64u);
        blp.PutAt<uint32_t>(0x58u, 16u);
        return blp.buf;
    }

    std::vector<uint8_t> BuildModelM2(bool asMd21,
                                      uint32_t vertexCount,
                                      const std::vector<std::string>& texFiles) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, asMd21 ? 272u : 264u);
        w.PutAt<uint32_t>(0x10u, M2GlobalFlags::UseTextureCombinerCombo);
        w.PutAt<uint32_t>(0x44u, 1u);
        w.PutAt<float>(0x0B8u, 5.0f);

        w.Align(16u);
        const size_t vOff = w.Reserve(static_cast<size_t>(vertexCount) * sizeof(M2Vertex));
        for (uint32_t i = 0u; i < vertexCount; ++i) {
            M2Vertex v{};
            v.pos[0] = static_cast<float>(i);
            v.normal[2] = 1.0f;
            v.boneWeights[0] = 255u;
            w.PutAt<M2Vertex>(vOff + static_cast<size_t>(i) * sizeof(M2Vertex), v);
        }
        w.PatchArray(0x3Cu, vertexCount, static_cast<uint32_t>(vOff));

        // 1 material
        const size_t mOff = w.Append<M2Material>({ 0x04u, 0u });
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(mOff));

        // Textures
        std::vector<size_t> strOffs;
        for (const std::string& tf : texFiles) {
            strOffs.push_back(w.AppendBytes(tf.c_str(), tf.size() + 1u));
        }
        w.Align(4u);
        const size_t tOff = w.Reserve(texFiles.size() * 0x10u);
        for (size_t i = 0u; i < texFiles.size(); ++i) {
            const size_t at = tOff + i * 0x10u;
            w.PutAt<uint32_t>(at + 0x00u, 0u); // static BLP
            w.PutAt<uint32_t>(at + 0x04u, M2TextureFlags::WrapX | M2TextureFlags::WrapY);
            w.PatchArray(at + 0x08u, static_cast<uint32_t>(texFiles[i].size() + 1u), static_cast<uint32_t>(strOffs[i]));
        }
        w.PatchArray(0x50u, static_cast<uint32_t>(texFiles.size()), static_cast<uint32_t>(tOff));

        // Lookup tables
        std::vector<uint16_t> tl;
        std::vector<int16_t> tu;
        for (size_t i = 0u; i < texFiles.size(); ++i) {
            tl.push_back(static_cast<uint16_t>(i));
            tu.push_back(0);
        }
        const size_t tlOff = w.AppendBytes(tl.data(), tl.size() * 2u);
        w.PatchArray(0x80u, static_cast<uint32_t>(tl.size()), static_cast<uint32_t>(tlOff));
        const size_t tuOff = w.AppendBytes(tu.data(), tu.size() * 2u);
        w.PatchArray(0x88u, static_cast<uint32_t>(tu.size()), static_cast<uint32_t>(tuOff));
        const size_t combOff = w.Append<uint16_t>(0x0001u);
        w.PatchArray(0x130u, 1u, static_cast<uint32_t>(combOff));

        if (!asMd21) {
            return w.buf;
        }
        BinWriter outer;
        outer.AppendChunk(kTagMD21, w.buf);
        return outer.buf;
    }

    std::vector<uint8_t> BuildModelSkin(uint32_t vertexCount, bool useWideIndex, uint32_t lodVertexOffset, uint16_t texCount) {
        std::vector<uint16_t> vLookup(vertexCount);
        for (uint32_t i = 0u; i < vertexCount; ++i) {
            vLookup[i] = static_cast<uint16_t>(i);
        }
        std::vector<uint16_t> indices;
        std::vector<M2Submesh> submeshes;
        std::vector<M2Batch> batches;

        if (useWideIndex) {
            indices.assign(65540u + 3u, 0u);
            indices[0] = 0u; indices[1] = 1u; indices[2] = 2u;
            indices[65540u + 0u] = 1u; indices[65540u + 1u] = 2u; indices[65540u + 2u] = 3u;
            M2Submesh sm0{}; sm0.geosetId = 0u; sm0.level = 0u; sm0.vertexStart = 0u; sm0.vertexCount = vertexCount; sm0.indexStart = 0u; sm0.indexCount = 3u;
            M2Submesh sm1{}; sm1.geosetId = 2u; sm1.level = 1u; sm1.vertexStart = 0u; sm1.vertexCount = vertexCount; sm1.indexStart = 4u; sm1.indexCount = 3u;
            submeshes = { sm0, sm1 };
            M2Batch b0{}; b0.submeshIndex = 0u; b0.materialIndex = 0u; b0.textureCount = texCount;
            M2Batch b1{}; b1.submeshIndex = 1u; b1.materialIndex = 0u; b1.textureCount = texCount;
            batches = { b0, b1 };
        } else {
            indices = { 0u, 1u, 2u };
            M2Submesh sm{}; sm.geosetId = 0u; sm.vertexStart = 0u; sm.vertexCount = vertexCount; sm.indexStart = 0u; sm.indexCount = 3u;
            submeshes = { sm };
            M2Batch b{}; b.submeshIndex = 0u; b.materialIndex = 0u; b.textureCount = texCount;
            batches = { b };
        }

        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        w.PutAt<uint32_t>(0x2Cu, lodVertexOffset);
        const size_t vOff = w.AppendBytes(vLookup.data(), vLookup.size() * 2u);
        w.PatchArray(0x04u, static_cast<uint32_t>(vLookup.size()), static_cast<uint32_t>(vOff));
        const size_t iOff = w.AppendBytes(indices.data(), indices.size() * 2u);
        w.PatchArray(0x0Cu, static_cast<uint32_t>(indices.size()), static_cast<uint32_t>(iOff));
        const size_t bOff = w.Reserve(vLookup.size() * 4u);
        w.PatchArray(0x14u, static_cast<uint32_t>(vLookup.size()), static_cast<uint32_t>(bOff));
        w.Align(4u);
        const size_t smOff = w.Reserve(submeshes.size() * 0x30u);
        for (size_t i = 0u; i < submeshes.size(); ++i) {
            const size_t at = smOff + i * 0x30u;
            w.PutAt<uint16_t>(at + 0x00u, submeshes[i].geosetId);
            w.PutAt<uint16_t>(at + 0x02u, submeshes[i].level);
            w.PutAt<uint16_t>(at + 0x04u, static_cast<uint16_t>(submeshes[i].vertexStart));
            w.PutAt<uint16_t>(at + 0x06u, static_cast<uint16_t>(submeshes[i].vertexCount));
            w.PutAt<uint16_t>(at + 0x08u, static_cast<uint16_t>(submeshes[i].indexStart));
            w.PutAt<uint16_t>(at + 0x0Au, static_cast<uint16_t>(submeshes[i].indexCount));
        }
        w.PatchArray(0x1Cu, static_cast<uint32_t>(submeshes.size()), static_cast<uint32_t>(smOff));
        const size_t btOff = w.Reserve(batches.size() * 0x18u);
        for (size_t i = 0u; i < batches.size(); ++i) {
            const size_t at = btOff + i * 0x18u;
            w.PutAt<uint16_t>(at + 0x04u, batches[i].submeshIndex);
            w.PutAt<uint16_t>(at + 0x0Au, batches[i].materialIndex);
            w.PutAt<uint16_t>(at + 0x0Eu, batches[i].textureCount);
        }
        w.PatchArray(0x24u, static_cast<uint32_t>(batches.size()), static_cast<uint32_t>(btOff));
        return w.buf;
    }

    std::vector<uint8_t> BuildSimpleSkel(const char* name, uint32_t parentId, const std::vector<uint16_t>& seqIds) {
        BinWriter file;
        {
            BinWriter c;
            c.Reserve(16u);
            const size_t off = c.AppendBytes(name, std::strlen(name) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(name) + 1u), static_cast<uint32_t>(off));
            file.AppendChunk(kTagSKL1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(16u);
            const size_t bOff = c.Reserve(2u * 0x58u);
            c.PutAt<int16_t>(bOff + 0x08u, -1);
            c.PutAt<uint32_t>(bOff + 0x0Cu, 0x10101010u);
            c.PutAt<int16_t>(bOff + 0x12u, -1);
            c.PutAt<int16_t>(bOff + 0x26u, -1);
            c.PutAt<int16_t>(bOff + 0x3Au, -1);
            c.PutAt<int16_t>(bOff + 0x58u + 0x08u, 0);
            c.PutAt<uint32_t>(bOff + 0x58u + 0x0Cu, 0x20202020u);
            c.PutAt<int16_t>(bOff + 0x58u + 0x12u, -1);
            c.PutAt<int16_t>(bOff + 0x58u + 0x26u, -1);
            c.PutAt<int16_t>(bOff + 0x58u + 0x3Au, -1);
            c.PatchArray(0u, 2u, static_cast<uint32_t>(bOff));
            file.AppendChunk(kTagSKB1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(32u);
            const size_t sOff = c.Reserve(seqIds.size() * 0x40u);
            for (size_t i = 0u; i < seqIds.size(); ++i) {
                const size_t at = sOff + i * 0x40u;
                c.PutAt<uint16_t>(at + 0x00u, seqIds[i]);
                c.PutAt<uint32_t>(at + 0x04u, 1500u);
                c.PutAt<uint32_t>(at + 0x0Cu, M2SequenceFlags::InlineData);
                c.PutAt<uint16_t>(at + 0x3Cu, 0xFFFFu);
                c.PutAt<uint16_t>(at + 0x3Eu, static_cast<uint16_t>(i));
            }
            c.PatchArray(8u, static_cast<uint32_t>(seqIds.size()), static_cast<uint32_t>(sOff));
            file.AppendChunk(kTagSKS1, c.buf);
        }
        if (parentId != 0u) {
            BinWriter c;
            c.Reserve(16u);
            c.PutAt<uint32_t>(8u, parentId);
            file.AppendChunk(kTagSKPD, c.buf);
        }
        return file.buf;
    }

} // namespace

TEST_CASE("M2AssetCache async worker loading, shared BLP dedup, GpuOnly VMA upload, and clean shutdown pass Vulkan 1.3 validation") {
    LogCounters counters;
    const Logger log(LogPrint, &counters);
    ProbeOptions options;
    options.validation = true;

    auto ctxRes = Context::Create(options, log);
    if (!ctxRes) {
        MESSAGE("no Vulkan GPU meeting floor: " << ctxRes.Failure().what);
        return;
    }

    Context& context          = *ctxRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device& device       = context.Device();
    rhi::Allocator& allocator = context.Allocator();

    // Declare bindless BEFORE frames so frames' graveyard drains before bindless is destroyed.
    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames& frames     = *framesRes.Value();

    // Virtual in-memory asset filesystem shared across worker threads (read-only during test).
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\SharedStone.blp")] = MakeBgra8Blp2(16u, 16u, 200u, 180u, 160u, 255u);
    vfs[NormalizeM2Path("Textures\\ModelA_Only.blp")] = MakeBc3Blp2();

    // Model A: MD20 with 2 static BLPs (SharedStone + ModelA_Only)
    vfs[NormalizeM2Path("World\\ModelA.m2")]     = BuildModelM2(false, 4u, { "Textures\\SharedStone.blp", "Textures\\ModelA_Only.blp" });
    vfs[NormalizeM2Path("World\\ModelA00.skin")] = BuildModelSkin(4u, false, 0u, 2u);

    // Model B: MD21 with wide 32-bit skin indices (level=1 -> +65536) + parent .skel merge + SharedStone BLP
    vfs[NormalizeM2Path("Character\\ModelB.m2")]     = BuildModelM2(true, 4u, { "Textures\\SharedStone.blp" });
    vfs[NormalizeM2Path("Character\\ModelB00.skin")] = BuildModelSkin(4u, true, 0u, 1u);
    vfs[NormalizeM2Path("Character\\Child.skel")]    = BuildSimpleSkel("Child", 9001u, { 0u });
    vfs[NormalizeM2Path("Character\\Parent.skel")]   = BuildSimpleSkel("Parent", 0u, { 0u, 4u, 5u });

    // Model C: MD21 with base + LOD skin (vertexOffset = 4) + SharedStone BLP
    vfs[NormalizeM2Path("World\\ModelC.m2")]        = BuildModelM2(true, 8u, { "Textures\\SharedStone.blp" });
    vfs[NormalizeM2Path("World\\ModelC00.skin")]    = BuildModelSkin(4u, false, 0u, 1u);
    vfs[NormalizeM2Path("World\\ModelC_lod01.skin")] = BuildModelSkin(4u, false, 4u, 1u);

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads     = 3u;
    cacheDesc.maxModelsPerFlush = 8u;
    cacheDesc.maxBytesPerFlush  = 16ull << 20;
    cacheDesc.readFile = [&vfs](const std::string& path, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(path));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };

    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);

    M2ModelRequest reqA;
    reqA.m2Path = "World\\ModelA.m2"; // auto-derives ModelA00.skin

    M2ModelRequest reqB;
    reqB.m2Path    = "Character\\ModelB.m2";
    reqB.skinPaths = { "Character\\ModelB00.skin" };
    reqB.skelPaths = { "Character\\Child.skel", "Character\\Parent.skel" };

    M2ModelRequest reqC;
    reqC.m2Path    = "World\\ModelC.m2";
    reqC.skinPaths = { "World\\ModelC00.skin", "World\\ModelC_lod01.skin" };

    M2ModelRequest reqD;
    reqD.m2Path = "World\\DoesNotExist.m2";

    const uint64_t keyA = cache.RequestModel(reqA);
    const uint64_t keyB = cache.RequestModel(reqB);
    const uint64_t keyC = cache.RequestModel(reqC);
    const uint64_t keyD = cache.RequestModel(reqD);

    // Wait for worker threads to finish staging all 4 models.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 4u && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 4u);

    // Flush pending uploads inside a real frame command buffer (outside any render pass).
    core::FrameSlot* slot = frames.Begin();
    REQUIRE(slot != nullptr);

    const FlushResult flush = cache.FlushPendingUploads(slot->commands, *slot->staging, &frames);
    CHECK(flush.modelsUploaded == 3u);
    CHECK(flush.modelsFailed == 1u);
    CHECK(flush.texturesUploaded == 2u); // SharedStone + ModelA_Only (deduped across A, B, C!)
    CHECK(flush.bytesUploaded > 0u);

    REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
    REQUIRE(frames.WaitIdle());

    CHECK(cache.StateOf(keyA) == M2AssetState::Ready);
    CHECK(cache.StateOf(keyB) == M2AssetState::Ready);
    CHECK(cache.StateOf(keyC) == M2AssetState::Ready);
    CHECK(cache.StateOf(keyD) == M2AssetState::Failed);
    CHECK(!cache.LastError(keyD).empty());
    CHECK(cache.Get(keyD) == nullptr);

    const GpuM2Model* modA = cache.Get(keyA);
    const GpuM2Model* modB = cache.Get(keyB);
    const GpuM2Model* modC = cache.Get(keyC);
    REQUIRE(modA != nullptr);
    REQUIRE(modB != nullptr);
    REQUIRE(modC != nullptr);

    // Verify GpuOnly VkBuffers, non-zero BDA addresses, and released CPU vertex arrays.
    for (const GpuM2Model* mod : { modA, modB, modC }) {
        CHECK(mod->vertexBuffer.handle != VK_NULL_HANDLE);
        CHECK(mod->vertexBuffer.address != 0u);
        CHECK(mod->indexBuffer.handle != VK_NULL_HANDLE);
        CHECK(mod->batchBuffer.handle != VK_NULL_HANDLE);
        CHECK(mod->batchBuffer.address != 0u);
        CHECK(mod->cpuModel.vertices.empty()); // released after VRAM upload
    }

    // Verify shared BLP texture deduplication across Model A, Model B, Model C.
    REQUIRE(modA->textures.size() == 2u);
    REQUIRE(modB->textures.size() == 1u);
    REQUIRE(modC->textures.size() == 1u);
    CHECK(modA->textures[0].bindlessSlot != core::kNoSlot);
    CHECK(modA->textures[0].samplerSlot != core::kNoSlot);
    CHECK(modA->textures[1].bindlessSlot != core::kNoSlot);
    CHECK(modA->textures[1].bindlessSlot != modA->textures[0].bindlessSlot);
    CHECK(modB->textures[0].bindlessSlot == modA->textures[0].bindlessSlot);
    CHECK(modC->textures[0].bindlessSlot == modA->textures[0].bindlessSlot);

    // Verify Model B's wide 32-bit skin & merged parent skeleton.
    CHECK(modB->indexCount == 6u);
    CHECK(modB->batchCount == 2u);
    CHECK(modB->hasSkeleton);
    CHECK(modB->skeleton.sequences.size() == 3u);

    // Verify Model C's base + LOD skin concatenation.
    REQUIRE(modC->lods.size() == 2u);
    CHECK(modC->lods[0].indexOffset == 0u);
    CHECK(modC->lods[0].indexCount == 3u);
    CHECK(modC->lods[1].indexOffset == 3u);
    CHECK(modC->lods[1].indexCount == 3u);
    CHECK(modC->indexCount == 6u);

    const M2CacheStats st = cache.Stats();
    CHECK(st.modelsReady == 3u);
    CHECK(st.modelsFailed == 1u);
    CHECK(st.uniqueTexturesLoaded == 2u);
    CHECK(st.textureDedupHits == 2u);
    CHECK(st.gpuMeshBytes > 0u);
    CHECK(st.gpuTextureBytes > 0u);

    // Evict Model A: ModelA_Only.blp should be released while SharedStone.blp stays resident for B & C!
    CHECK(cache.Evict(keyA, &frames));
    CHECK(cache.Get(keyA) == nullptr);
    CHECK(cache.Stats().uniqueTexturesLoaded == 1u);

    // Clean shutdown, full GPU idle, and drain graveyard before checking validation counters.
    cache.Shutdown(&frames);
    CHECK(cache.Stats().modelsReady == 0u);
    CHECK(cache.Stats().uniqueTexturesLoaded == 0u);
    CHECK(frames.WaitIdle());
    frames.Graves().CollectAll();

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
