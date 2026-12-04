// Vulkan 1.3 GPU validation & pixel readback test for unlimited-bone (>64 bones) M2 GPU skinning.
// Verifies:
//   1. An 80-bone animated M2 model (exceeding the legacy 64/75-bone DX9 cap) loads with GpuM2Model::isAnimated == true.
//   2. Multi-bone weighted GPU skinning (50% bone 78 + 50% bone 79 via BDA BoneMat3x4[]) shifts rendered pixels from
//      x = 0.0 (at t = 0 ms) to x = +1.0 (at t = 500 ms) using the runtime scheduler's task-set table.
//   3. Zero Vulkan validation layer errors or warnings.

#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "wxl/host/runtime/Scheduler.hpp"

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

    struct SkinLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void SkinLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<SkinLogCounters*>(user);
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

    std::vector<uint8_t> MakeSolidBlp2(uint8_t r, uint8_t g, uint8_t b) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u); // 'BLP2'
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

    // Builds an 80-bone MD20 quad (x,y in [-0.4, +0.4]) weighted 50% to bone 78 (identity) and 50% to bone 79
    // (translates linearly from (0,0,0) at t=0 to (+4.0,0,0) at t=1000 -> blended shift is +1.0 at t=500!).
    std::vector<uint8_t> Build80BoneSkinnedQuadM2(const std::string& texFile) {
        constexpr uint32_t kBoneCount = 80u;
        BinWriter          w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        // Generous union bounding box covering both t=0 and t=500 positions
        w.PutAt<float>(0xA0u, -2.0f); w.PutAt<float>(0xA4u, -2.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  2.5f); w.PutAt<float>(0xB0u,  2.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  3.0f);

        // 1 sequence (Stand, duration = 1000 ms, InlineData = 0x20)
        w.Align(4u);
        const size_t seqOff = w.Reserve(0x40u);
        w.PutAt<uint32_t>(seqOff + 0x04u, 1000u);
        w.PutAt<uint32_t>(seqOff + 0x0Cu, M2SequenceFlags::InlineData);
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(seqOff));

        // 80 bones (stride 0x58): bone 0..78 identity chain, bone 79 translates (0,0,0) -> (+4,0,0) over 1000 ms
        w.Align(4u);
        const size_t bonesOff = w.Reserve(static_cast<size_t>(kBoneCount) * 0x58u);
        for (uint32_t b = 0u; b < kBoneCount; ++b) {
            const size_t at = bonesOff + static_cast<size_t>(b) * 0x58u;
            w.PutAt<int32_t>(at + 0x00u, -1);
            w.PutAt<uint32_t>(at + 0x04u, M2BoneFlags::Transformed);
            w.PutAt<int16_t>(at + 0x08u, (b == 0u) ? -1 : static_cast<int16_t>(b - 1u));
            // Default track headers: globalSequence = -1
            w.PutAt<int16_t>(at + 0x10u + 0x02u, -1);
            w.PutAt<int16_t>(at + 0x24u + 0x02u, -1);
            w.PutAt<int16_t>(at + 0x38u + 0x02u, -1);
        }

        // Write translation keyframes for bone 79 (seq 0: 0ms -> (0,0,0), 1000ms -> (4,0,0))
        w.Align(4u);
        const uint32_t tsVals[2] = { 0u, 1000u };
        const size_t   tsDataOff = w.AppendBytes(tsVals, sizeof(tsVals));
        const M2Vec3   trVals[2] = { { 0.0f, 0.0f, 0.0f }, { 4.0f, 0.0f, 0.0f } };
        const size_t   trDataOff = w.AppendBytes(trVals, sizeof(trVals));

        const size_t tsArrOff = w.Reserve(8u);
        w.PatchArray(tsArrOff, 2u, static_cast<uint32_t>(tsDataOff));
        const size_t trArrOff = w.Reserve(8u);
        w.PatchArray(trArrOff, 2u, static_cast<uint32_t>(trDataOff));

        const size_t bone79TransOff = bonesOff + 79u * 0x58u + 0x10u;
        w.PutAt<uint16_t>(bone79TransOff + 0x00u, 1u); // Linear
        w.PutAt<int16_t>(bone79TransOff + 0x02u, -1);  // per-sequence
        w.PatchArray(bone79TransOff + 0x04u, 1u, static_cast<uint32_t>(tsArrOff));
        w.PatchArray(bone79TransOff + 0x0Cu, 1u, static_cast<uint32_t>(trArrOff));
        w.PatchArray(0x2Cu, kBoneCount, static_cast<uint32_t>(bonesOff));

        // 4 vertices weighted 50% bone 78 + 50% bone 79
        w.Align(16u);
        const size_t vOff     = w.Reserve(4u * sizeof(M2Vertex));
        M2Vertex     verts[4] = {};
        verts[0].pos[0] = -0.4f; verts[0].pos[1] = -0.4f; verts[0].uv0[0] = 0.0f; verts[0].uv0[1] = 1.0f;
        verts[1].pos[0] =  0.4f; verts[1].pos[1] = -0.4f; verts[1].uv0[0] = 1.0f; verts[1].uv0[1] = 1.0f;
        verts[2].pos[0] =  0.4f; verts[2].pos[1] =  0.4f; verts[2].uv0[0] = 1.0f; verts[2].uv0[1] = 0.0f;
        verts[3].pos[0] = -0.4f; verts[3].pos[1] =  0.4f; verts[3].uv0[0] = 0.0f; verts[3].uv0[1] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[2]      = 1.0f;
            verts[i].boneWeights[0] = 128u;
            verts[i].boneWeights[1] = 127u;
            verts[i].boneIndices[0] = 78u;
            verts[i].boneIndices[1] = 79u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        // 1 unlit opaque material
        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, 0x01u); // Unlit
        w.PutAt<uint16_t>(matOff + 2u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // 1 static texture
        w.Align(4u);
        const size_t texOff = w.Reserve(16u);
        const size_t strOff = w.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        w.PatchArray(texOff + 8u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(strOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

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

    std::vector<uint8_t> BuildSimpleSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const size_t vOff = w.Reserve(8u);
        for (uint16_t i = 0u; i < 4u; ++i) w.PutAt<uint16_t>(vOff + i * 2u, i);
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));

        const uint16_t idx[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t   iOff   = w.AppendBytes(idx, sizeof(idx));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));

        w.Align(4u);
        const size_t smOff = w.Reserve(48u);
        w.PutAt<uint16_t>(smOff + 6u, 4u);
        w.PutAt<uint16_t>(smOff + 10u, 6u);
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(smOff));

        w.Align(4u);
        const size_t bOff = w.Reserve(24u);
        w.PutAt<uint16_t>(bOff + 8u, 0xFFFFu);
        w.PutAt<uint16_t>(bOff + 14u, 1u);
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(bOff));
        return w.buf;
    }

    void BarrierImg(const VolkDeviceTable& vk, VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                    VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                    VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = srcS; b.srcAccessMask = srcA; b.dstStageMask = dstS; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u; dep.pImageMemoryBarriers = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

TEST_CASE("M2Renderer Vulkan 1.3 GPU skinning: 80-bone (>64 cap) animated mesh readback & 0 validation errors") {
    SkinLogCounters counters;
    const Logger    log(SkinLogPrint, &counters);
    ProbeOptions    probeOpt;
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

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Cyan.blp")]     = MakeSolidBlp2(20u, 220u, 240u);
    vfs[NormalizeM2Path("World\\Skinned80.m2")]    = Build80BoneSkinnedQuadM2("Textures\\Cyan.blp");
    vfs[NormalizeM2Path("World\\Skinned8000.skin")] = BuildSimpleSkin();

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

    const uint64_t key = cache.RequestModel({ 0u, "World\\Skinned80.m2", {}, {}, {} });
    const auto     dl  = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 1u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 1u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2skin-color";
    auto cRes    = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cRes));
    rhi::Image cImg = cRes.Value();

    VkImageViewCreateInfo civ = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    civ.image = cImg.handle; civ.viewType = VK_IMAGE_VIEW_TYPE_2D; civ.format = cDesc.format;
    civ.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    VkImageView cView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &civ, nullptr, &cView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use = rhi::MemoryUse::GpuToCpu;
    rbDesc.name = "m2skin-rb";
    auto rbRes = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    // Instance at identity world matrix (z = 2.0)
    float c44[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord rec{};
    rec.slotId   = 0u;
    rec.flags    = kNativeM2InstActive;
    rec.modelKey = key;
    PackNativeM2Matrix(c44, rec);
    renderer.UpsertInstances({ &rec, 1u });

    wxl::host::runtime::ThreadPlan plan;
    plan.workers = 1u;
    wxl::host::runtime::Scheduler sched;
    sched.Start(plan, wxl::host::runtime::IoPlan{}, 0u);

    auto renderAtTime = [&](uint32_t timeMs, uint64_t frameSerial, bool doUpload, uint8_t& outC32, uint8_t& outC48) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 1u);
            const GpuM2Model* gm = cache.Get(key);
            REQUIRE(gm != nullptr);
            CHECK(gm->isAnimated);
            CHECK(gm->cpuModel.bones.size() == 80u);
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
        ctx.proj[0]       = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f; // ortho [-2,2]
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.scheduler     = sched.Table();
        ctx.animTimeMs    = timeMs;
        ctx.enableAnimLod = false;

        const uint64_t    bits[1] = { 1ull };
        const M2DrawStats st      = renderer.DrawOpaque(cmd, slot->index, ctx, bits);
        CHECK(st.drawnInstances == 1u);
        CHECK(st.animatedInstances == 1u);
        CHECK(st.uploadedBones == 80u);

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        cp.imageExtent      = { kW, kH, 1u };
        vk.vkCmdCopyImageToBuffer(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1u, &cp);

        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        allocator.Invalidate(rb);
        const auto* bgra = static_cast<const uint8_t*>(rb.mapped);
        outC32           = bgra[(32u * kW + 32u) * 4u + 1u]; // G channel at x = 0.0 (px = 32)
        outC48           = bgra[(32u * kW + 48u) * 4u + 1u]; // G channel at x = +1.0 (px = 48)
    };

    uint8_t g32 = 0u, g48 = 0u;
    // t = 0 ms: unshifted quad at x = 0.0 -> px=32 is cyan (G~220), px=48 is black (G==0)
    renderAtTime(0u, 1u, true, g32, g48);
    CHECK(g32 > 180u);
    CHECK(g48 == 0u);

    // t = 500 ms: bone 79 translates +2.0 (blended 50% with bone 78 -> +1.0) -> px=32 is black, px=48 is cyan!
    renderAtTime(500u, 2u, false, g32, g48);
    CHECK(g32 == 0u);
    CHECK(g48 > 180u);

    sched.Stop();
    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(cImg);

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
