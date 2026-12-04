// Vulkan 1.3 GPU validation & pixel readback test for Universal M2 LODs, IGN complementary dissolve,
// and Live Debug Tint modes 1 & 2.

#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/capture/NativeM2.hpp"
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

    struct LodLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void LodLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<LodLogCounters*>(user);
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

    std::vector<uint8_t> MakeSolidBlp2(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) {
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
            blp.buf[off + i * 4u + 3u] = a;
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, 8u * 8u * 4u);
        return blp.buf;
    }

    // Builds an unlit opaque MD20 quad with 3 distinct static textures (0=Red, 1=Green, 2=Blue) and bounding radius ~3.0 yd.
    std::vector<uint8_t> BuildMultiLodQuadM2(const std::string& tex0,
                                             const std::string& tex1,
                                             const std::string& tex2) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        // AABB half-extents (1.732, 1.732, 1.732) -> world sphere radius == 3.0 yd (reference sizeFactor == 1.0)
        constexpr float kH = 1.7320508f;
        w.PutAt<float>(0xA0u, -kH); w.PutAt<float>(0xA4u, -kH); w.PutAt<float>(0xA8u, -kH);
        w.PutAt<float>(0xACu,  kH); w.PutAt<float>(0xB0u,  kH); w.PutAt<float>(0xB4u,  kH);
        w.PutAt<float>(0xB8u,  3.0f);

        w.Align(16u);
        const size_t vOff     = w.Reserve(4u * sizeof(M2Vertex));
        M2Vertex     verts[4] = {};
        verts[0].pos[0] = -1.0f; verts[0].pos[1] = -1.0f; verts[0].uv0[0] = 0.0f; verts[0].uv0[1] = 1.0f;
        verts[1].pos[0] =  1.0f; verts[1].pos[1] = -1.0f; verts[1].uv0[0] = 1.0f; verts[1].uv0[1] = 1.0f;
        verts[2].pos[0] =  1.0f; verts[2].pos[1] =  1.0f; verts[2].uv0[0] = 1.0f; verts[2].uv0[1] = 0.0f;
        verts[3].pos[0] = -1.0f; verts[3].pos[1] =  1.0f; verts[3].uv0[0] = 0.0f; verts[3].uv0[1] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[2]      = 1.0f;
            verts[i].boneWeights[0] = 255u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        // 1 unlit opaque material (blendMode = 0; alpha = 0 in BLP would NOT clip because blendMode == 0!)
        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, 0x01u); // Unlit
        w.PutAt<uint16_t>(matOff + 2u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // 3 static textures
        const std::string texNames[3] = { tex0, tex1, tex2 };
        w.Align(4u);
        const size_t texOff = w.Reserve(3u * 16u);
        for (size_t i = 0u; i < 3u; ++i) {
            const size_t strOff = w.AppendBytes(texNames[i].c_str(), texNames[i].size() + 1u);
            w.PatchArray(texOff + i * 16u + 8u, static_cast<uint32_t>(texNames[i].size() + 1u),
                         static_cast<uint32_t>(strOff));
        }
        w.PatchArray(0x50u, 3u, static_cast<uint32_t>(texOff));

        // texLookup = { 0, 1, 2 }
        w.Align(4u);
        const size_t tlOff = w.Reserve(6u);
        w.PutAt<uint16_t>(tlOff + 0u, 0u);
        w.PutAt<uint16_t>(tlOff + 2u, 1u);
        w.PutAt<uint16_t>(tlOff + 4u, 2u);
        w.PatchArray(0x80u, 3u, static_cast<uint32_t>(tlOff));

        // texUnitLookup = { 0, 0, 0 }
        w.Align(4u);
        const size_t tuOff = w.Reserve(6u);
        w.PatchArray(0x88u, 3u, static_cast<uint32_t>(tuOff));
        return w.buf;
    }

    std::vector<uint8_t> BuildLodSkinWithTexture(uint16_t texComboIndex) {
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
        w.PutAt<uint16_t>(bOff + 8u, 0xFFFFu);       // colorIndex = none
        w.PutAt<uint16_t>(bOff + 14u, 1u);           // textureCount = 1
        w.PutAt<uint16_t>(bOff + 16u, texComboIndex); // textureComboIndex
        w.PutAt<uint16_t>(bOff + 18u, 0u);           // texCoordComboIndex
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

TEST_CASE("M2Renderer Vulkan 1.3 Universal LODs, IGN complementary dissolve, and Debug Tint modes") {
    LodLogCounters counters;
    const Logger   log(LodLogPrint, &counters);
    ProbeOptions   probeOpt;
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

    // Auto-probed LOD skins: Tree00.skin (Red), Tree_lod01.skin (Green), Tree_lod02.skin (Blue).
    // Give Red alpha=0 on an Opaque (blendMode=0) material to also verify IGN cross-fade NEVER alpha-clips Opaque draws!
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\LodRed.blp")]   = MakeSolidBlp2(240u, 20u, 20u, 0u);
    vfs[NormalizeM2Path("Textures\\LodGreen.blp")] = MakeSolidBlp2(20u, 240u, 20u, 0u);
    vfs[NormalizeM2Path("Textures\\LodBlue.blp")]  = MakeSolidBlp2(20u, 20u, 240u, 255u);
    vfs[NormalizeM2Path("World\\LodTree.m2")]      = BuildMultiLodQuadM2("Textures\\LodRed.blp",
                                                                         "Textures\\LodGreen.blp",
                                                                         "Textures\\LodBlue.blp");
    vfs[NormalizeM2Path("World\\LodTree00.skin")]    = BuildLodSkinWithTexture(0u);
    vfs[NormalizeM2Path("World\\LodTree_lod01.skin")] = BuildLodSkinWithTexture(1u);
    vfs[NormalizeM2Path("World\\LodTree_lod02.skin")] = BuildLodSkinWithTexture(2u);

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

    // Empty skinPaths triggers automatic async worker-thread _lod01..03.skin probing!
    const uint64_t key = cache.RequestModel({ 0u, "World\\LodTree.m2", {}, {}, {} });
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
    cDesc.name   = "m2lod-color";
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
    rbDesc.name  = "m2lod-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    // Instance centered at (0, 0, 2)
    float c44[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord rec{};
    rec.slotId   = 0u;
    rec.flags    = kNativeM2InstActive;
    rec.modelKey = key;
    PackNativeM2Matrix(c44, rec);
    renderer.UpsertInstances({ &rec, 1u });

    auto renderPass = [&](float camDist, uint8_t debugTint, uint64_t frameSerial, bool doUpload,
                          bool dualPassSameFrame, M2DrawStats& outStats, std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;

        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 1u);
            const GpuM2Model* gm = cache.Get(key);
            REQUIRE(gm != nullptr);
            CHECK(gm->lods.size() == 3u);
            const M2CacheStats cs = cache.Stats();
            CHECK(cs.modelsWithLods == 1u);
            CHECK(cs.totalLodSkins == 2u);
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
        ctx.cameraPos[0]  = 0.0f;
        ctx.cameraPos[1]  = 0.0f;
        ctx.cameraPos[2]  = 2.0f + camDist;
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.enableLod     = true;
        ctx.debugTintMode = debugTint;

        const uint64_t bits[1] = { 1ull };
        outStats = renderer.DrawOpaque(cmd, slot->index, ctx, bits);
        if (dualPassSameFrame) {
            // Second DrawOpaque in the same frameSerial simulates multi-bucket lighting flush!
            const M2DrawStats st2 = renderer.DrawOpaque(cmd, slot->index, ctx, bits);
            CHECK(st2.drawnInstances == 1u);
        }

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
        outBgra.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outBgra.data(), rb.mapped, outBgra.size());
    };

    M2DrawStats          st{};
    std::vector<uint8_t> img;
    auto px = [&](uint32_t x, uint32_t y, uint32_t ch) -> uint8_t {
        return img[(y * kW + x) * 4u + ch]; // 0=B, 1=G, 2=R
    };

    // 1. Solid LOD 0 at 10 yd -> Red (R~240, G~20, B~20)
    renderPass(10.0f, 0u, 1u, true, true, st, img);
    CHECK(st.lodDraws[0] == 1u);
    CHECK(st.crossFadeInstances == 0u);
    CHECK(px(32u, 32u, 2u) > 210u);
    CHECK(px(32u, 32u, 1u) < 40u);
    CHECK(px(32u, 32u, 0u) < 40u);

    // 2. Solid LOD 1 at 55 yd -> Green (R~20, G~240, B~20)
    renderPass(55.0f, 0u, 2u, false, false, st, img);
    CHECK(st.lodDraws[1] == 1u);
    CHECK(st.crossFadeInstances == 0u);
    CHECK(px(32u, 32u, 1u) > 210u);
    CHECK(px(32u, 32u, 2u) < 40u);
    CHECK(px(32u, 32u, 0u) < 40u);

    // 3. Solid LOD 2 at 100 yd -> Blue (R~20, G~20, B~240)
    renderPass(100.0f, 0u, 3u, false, false, st, img);
    CHECK(st.lodDraws[2] == 1u);
    CHECK(st.crossFadeInstances == 0u);
    CHECK(px(32u, 32u, 0u) > 210u);
    CHECK(px(32u, 32u, 1u) < 40u);
    CHECK(px(32u, 32u, 2u) < 40u);

    // 4. Mid-transition IGN Blue-Noise Dissolve at 37 yd (LOD 0 Red -> LOD 1 Green):
    //    Verify both Red and Green pixels are present across the interior 16x16 region with ZERO black holes!
    renderPass(37.0f, 0u, 4u, false, false, st, img);
    CHECK(st.crossFadeInstances == 1u);
    uint32_t redPixels = 0u, greenPixels = 0u, holePixels = 0u;
    for (uint32_t y = 24u; y < 40u; ++y) {
        for (uint32_t x = 24u; x < 40u; ++x) {
            const uint8_t b = px(x, y, 0u);
            const uint8_t g = px(x, y, 1u);
            const uint8_t r = px(x, y, 2u);
            if (r > 200u && g < 50u) {
                ++redPixels;
            } else if (g > 200u && r < 50u) {
                ++greenPixels;
            } else if (r < 10u && g < 10u && b < 10u) {
                ++holePixels;
            }
        }
    }
    CHECK(redPixels > 80u);
    CHECK(greenPixels > 80u);
    CHECK(holePixels == 0u);

    // 5. Live Debug Tint Mode 1 (violet coverage overlay) on Red LOD 0: B jumps from ~20 to ~135!
    renderPass(10.0f, 1u, 5u, false, false, st, img);
    CHECK(px(32u, 32u, 0u) > 115u); // Violet B = lerp(20, 250, 0.5) ~ 135
    CHECK(px(32u, 32u, 2u) > 180u); // Violet R = lerp(240, 184, 0.5) ~ 212

    // 6. Live Debug Tint Mode 2 (diagnostic color-code) on Blue LOD 2 -> Yellow tint (R & G jump to ~130 & ~118!)
    renderPass(100.0f, 2u, 6u, false, false, st, img);
    CHECK(px(32u, 32u, 2u) > 110u); // Yellow R = lerp(20, 250, 0.5) ~ 135
    CHECK(px(32u, 32u, 1u) > 95u);  // Yellow G = lerp(20, 217, 0.5) ~ 118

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
