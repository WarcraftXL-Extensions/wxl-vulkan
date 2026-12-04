// GPU validation test for AutoExposure, the FrameGraph GpuProfiler and the extended PostProcess debug views.
// Verifies that the 256-bin log-luminance histogram and the EV100 temporal smoothing converge to a much lower exposure
// on bright HDR (8.0, 8.0, 8.0) than on dark HDR (0.05, 0.05, 0.05), and that the result respects clamping.
// Verifies that PostProcess consumes ExposureState via BDA (autoExposureAddress) without NaN/Inf.
// Verifies the extended debug views (LinearDepth = 6, StencilCategory = 7 with the 0x40 Indoor bit, HiZ = 8).
// Verifies that the FrameGraph GpuProfiler resolves non-negative per-pass GPU timings (gpuMs).
// Asserts 0 Vulkan 1.3 validation errors and 0 warnings.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/frame/AutoExposure.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/PostProcess.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::frame;

namespace {
    struct LogCounters {
        uint32_t errors = 0;
        uint32_t warnings = 0;
    };

    void PrintLog(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<LogCounters*>(user);
        c->errors += (level == LogLevel::Error) ? 1u : 0u;
        c->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = level == LogLevel::Error ? "error: " : level == LogLevel::Warning ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    struct PixelRgba {
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
        uint8_t a = 0;
    };
} // namespace

TEST_CASE("AutoExposure + GpuProfiler + PostProcess extended debug views pass Vulkan 1.3 validation") {
    LogCounters counters;
    const Logger log(PrintLog, &counters);
    ProbeOptions options;
    options.validation = true;

    auto ctxRes = Context::Create(options, log);
    if (!ctxRes) {
        MESSAGE("no Vulkan GPU meeting floor: " << ctxRes.Failure().what);
        return;
    }

    Context& context = *ctxRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device& device = context.Device();
    rhi::Allocator& allocator = context.Allocator();

    auto framesRes = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    REQUIRE(static_cast<bool>(framesRes));
    REQUIRE(static_cast<bool>(bindlessRes));
    core::Frames& frames = *framesRes.Value();
    core::Bindless& bindless = *bindlessRes.Value();

    auto profilerRes = GpuProfiler::Create(device, GpuProfilerDesc{ 64u, 3u });
    REQUIRE_MESSAGE(static_cast<bool>(profilerRes), (profilerRes ? std::string() : profilerRes.Failure().what));
    GpuProfiler& profiler = *profilerRes.Value();
    REQUIRE(profiler.Supported());
    CHECK(profiler.TimestampPeriodNs() > 0.0);

    auto autoExpRes = AutoExposure::Create(device, allocator, bindless);
    REQUIRE_MESSAGE(static_cast<bool>(autoExpRes), (autoExpRes ? std::string() : autoExpRes.Failure().what));
    AutoExposure& autoExp = *autoExpRes.Value();
    CHECK(autoExp.ExposureBufferAddress() != 0u);
    CHECK(autoExp.ExposureBuffer() != VK_NULL_HANDLE);

    auto postRes = PostProcess::Create(device, bindless);
    REQUIRE_MESSAGE(static_cast<bool>(postRes), (postRes ? std::string() : postRes.Failure().what));
    PostProcess& post = *postRes.Value();

    TargetPool pool(device, allocator, bindless, &frames);

    constexpr uint32_t kW = 128u;
    constexpr uint32_t kH = 128u;

    auto hdrRes = pool.Ensure("scene-hdr", TargetDesc::HdrColor(kW, kH));
    auto sdrRes = pool.Ensure("scene-sdr", TargetDesc::SdrColor(kW, kH));
    auto dsRes = pool.Ensure("scene-depth-stencil", TargetDesc::DepthStencil(kW, kH));

    // R32F linear depth target for DebugView::LinearDepth (6) & DebugView::HiZ (8).
    TargetDesc linDesc;
    linDesc.format = VK_FORMAT_R32_SFLOAT;
    linDesc.width = kW;
    linDesc.height = kH;
    linDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    linDesc.name = "scene-linear-depth";
    auto linRes = pool.Ensure("scene-linear-depth", linDesc);

    REQUIRE(static_cast<bool>(hdrRes));
    REQUIRE(static_cast<bool>(sdrRes));
    REQUIRE(static_cast<bool>(dsRes));
    REQUIRE(static_cast<bool>(linRes));

    const TargetHandle hHdr = hdrRes.Value();
    const TargetHandle hSdr = sdrRes.Value();
    const TargetHandle hDs = dsRes.Value();
    const TargetHandle hLin = linRes.Value();

    // Host-visible readback buffers for ExposureState (16 bytes) and BGRA8 SDR image.
    rhi::BufferDesc expRbDesc;
    expRbDesc.size = sizeof(ExposureState);
    expRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    expRbDesc.use = rhi::MemoryUse::GpuToCpu;
    expRbDesc.name = "autoexp-state-readback";
    auto expRbRes = allocator.CreateBuffer(expRbDesc);
    REQUIRE(static_cast<bool>(expRbRes));
    rhi::Buffer expReadback = expRbRes.Value();
    REQUIRE(expReadback.mapped != nullptr);

    rhi::BufferDesc sdrRbDesc;
    sdrRbDesc.size = static_cast<uint64_t>(kW) * kH * 4u;
    sdrRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    sdrRbDesc.use = rhi::MemoryUse::GpuToCpu;
    sdrRbDesc.name = "autoexp-sdr-readback";
    auto sdrRbRes = allocator.CreateBuffer(sdrRbDesc);
    REQUIRE(static_cast<bool>(sdrRbRes));
    rhi::Buffer sdrReadback = sdrRbRes.Value();
    REQUIRE(sdrReadback.mapped != nullptr);

    auto sampleBgra = [&](uint32_t x, uint32_t y) -> PixelRgba {
        const auto* bytes = static_cast<const uint8_t*>(sdrReadback.mapped);
        const size_t idx = (static_cast<size_t>(y) * kW + x) * 4u;
        return { bytes[idx + 2u], bytes[idx + 1u], bytes[idx + 0u], bytes[idx + 3u] };
    };

    uint64_t frameCounter = 0;

    auto runFrame = [&](float hdrR, float hdrG, float hdrB,
                        float linearDepthVal, uint32_t stencilVal,
                        const AutoExposureParams& aeParams, float dt,
                        const PostProcessParams& ppParams,
                        bool passDepthAndStencil,
                        ExposureState& outExp,
                        std::vector<PassTiming>& outTimings) {
        ++frameCounter;
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        FrameGraph fg;
        fg.AttachProfiler(&profiler);

        // Pass 0: Populate HDR color, linear depth, and depth/stencil with deterministic test values.
        fg.AddPass({
            "test-scene-fill",
            {
                { hHdr, ResourceUse::WriteColor },
                { hLin, ResourceUse::WriteColor },
                { hDs, ResourceUse::WriteDepth },
            },
            [&](const FrameContext& fc) {
                const VolkDeviceTable& vk = device.Vk();
                const Target* hdr = fc.targets->Get(hHdr);
                const Target* lin = fc.targets->Get(hLin);
                const Target* ds = fc.targets->Get(hDs);

                VkRenderingAttachmentInfo colors[2] = {};
                colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[0].imageView = hdr->view;
                colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[0].clearValue.color = { { hdrR, hdrG, hdrB, 1.0f } };

                colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[1].imageView = lin->view;
                colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                colors[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[1].clearValue.color = { { linearDepthVal, linearDepthVal, 0.0f, 1.0f } };

                VkRenderingAttachmentInfo dsAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                dsAtt.imageView = ds->depthStencilView;
                dsAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                dsAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                dsAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                dsAtt.clearValue.depthStencil = { 0.5f, stencilVal };

                VkRenderingInfo ri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                ri.renderArea = { { 0, 0 }, { kW, kH } };
                ri.layerCount = 1;
                ri.colorAttachmentCount = 2;
                ri.pColorAttachments = colors;
                ri.pDepthAttachment = &dsAtt;
                ri.pStencilAttachment = &dsAtt;

                vk.vkCmdBeginRendering(fc.commands, &ri);
                vk.vkCmdEndRendering(fc.commands);
            },
        });

        // Pass 1-2: Adaptive AutoExposure histogram + temporal average.
        const uint32_t aePasses = autoExp.AddPasses(fg, hHdr, aeParams, dt);
        CHECK(aePasses == AutoExposure::PassCount());

        // Pass 3..N: PostProcess consuming GPU auto-exposure BDA buffer + optional depth/stencil debug views.
        auto ppRes = post.AddPasses(fg, pool, hHdr, hSdr, ppParams,
                                    kInvalidTarget, kInvalidTarget,
                                    passDepthAndStencil ? hLin : kInvalidTarget,
                                    passDepthAndStencil ? hDs : kInvalidTarget);
        REQUIRE_MESSAGE(static_cast<bool>(ppRes), (ppRes ? std::string() : ppRes.Failure().what));

        // Final pass: CPU readback of ExposureState buffer and SDR output image.
        fg.AddPass({
            "test-readback",
            { { hSdr, ResourceUse::TransferSrc } },
            [&](const FrameContext& fc) {
                const VolkDeviceTable& vk = device.Vk();
                const Target* sdr = fc.targets->Get(hSdr);

                VkBufferCopy bufCopy = { 0, 0, sizeof(ExposureState) };
                vk.vkCmdCopyBuffer(fc.commands, autoExp.ExposureBuffer(), expReadback.handle, 1, &bufCopy);

                VkBufferImageCopy imgCopy = {};
                imgCopy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                imgCopy.imageExtent = { kW, kH, 1 };
                vk.vkCmdCopyImageToBuffer(fc.commands, sdr->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          sdrReadback.handle, 1, &imgCopy);
            },
        });

        const FrameStats stats = fg.Execute({ slot->commands, &pool, kW, kH, frameCounter });
        CHECK(stats.passesExecuted == 2u + aePasses + ppRes.Value());

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());

        allocator.Invalidate(expReadback);
        allocator.Invalidate(sdrReadback);
        std::memcpy(&outExp, expReadback.mapped, sizeof(ExposureState));

        REQUIRE(profiler.Resolve(outTimings, true));
        CHECK(outTimings.size() == stats.passesExecuted);
        for (const PassTiming& pt : outTimings) {
            CHECK(!pt.name.empty());
            CHECK(std::isfinite(pt.gpuMs));
            CHECK(pt.gpuMs >= 0.0);
        }
    };

    AutoExposureParams aeParams;
    aeParams.speedUp = 3.0f;
    aeParams.speedDown = 1.5f;
    aeParams.minEv100 = -2.0f;
    aeParams.maxEv100 = 8.0f;

    PostProcessParams ppParams;
    ppParams.exposure = 1.0f;
    ppParams.bloomStrength = 0.0f; // fast single-pass tonemap for clean exposure comparison
    ppParams.tonemapOperator = TonemapOperator::Aces;
    ppParams.ditherStrength = 0.0f;
    ppParams.autoExposureAddress = autoExp.ExposureBufferAddress();

    // 1. Bright HDR scene (8.0, 8.0, 8.0): first frame snaps to bright target EV100 (~6.0).
    ExposureState brightState;
    std::vector<PassTiming> brightTimings;
    runFrame(8.0f, 8.0f, 8.0f, 25.0f, 1u, aeParams, 0.016f, ppParams, false, brightState, brightTimings);

    CHECK(std::isfinite(brightState.ev100));
    CHECK(std::isfinite(brightState.exposure));
    CHECK(std::isfinite(brightState.avgLuminance));
    CHECK(brightState.validPixels == kW * kH);
    CHECK(brightState.avgLuminance == doctest::Approx(8.0f).epsilon(0.08f));
    CHECK(brightState.ev100 == doctest::Approx(LuminanceToEv100(8.0f)).epsilon(0.10f));
    CHECK(brightState.exposure > 0.0f);
    CHECK(brightState.exposure < 0.05f);

    const PixelRgba brightSdr = sampleBgra(kW / 2u, kH / 2u);
    CHECK(brightSdr.a == 255u);
    // Auto-exposed bright (8,8,8) must stay well-exposed midtone (not clipped to 255 and not crushed to 0).
    CHECK(brightSdr.r >= 50u);
    CHECK(brightSdr.r <= 180u);
    CHECK(brightSdr.g == brightSdr.r);
    CHECK(brightSdr.b == brightSdr.r);

    // Verify profiler recorded the auto-exposure and post-process passes by name.
    bool sawHist = false;
    bool sawAvg = false;
    bool sawTonemap = false;
    for (const PassTiming& pt : brightTimings) {
        if (pt.name == "autoexp-histogram") sawHist = true;
        if (pt.name == "autoexp-average") sawAvg = true;
        if (pt.name == "post-tonemap") sawTonemap = true;
    }
    CHECK(sawHist);
    CHECK(sawAvg);
    CHECK(sawTonemap);

    // 2. Dark HDR scene (0.05, 0.05, 0.05): run multiple frames with temporal smoothing (dt = 0.5s)
    //    and verify smooth downward EV100 convergence & much higher exposure multiplier than bright HDR.
    ExposureState midAdaptState;
    std::vector<PassTiming> timings;
    runFrame(0.05f, 0.05f, 0.05f, 25.0f, 1u, aeParams, 0.25f, ppParams, false, midAdaptState, timings);
    // After a short step (0.25s), EV100 must have moved down from brightState, but not fully snapped yet.
    CHECK(midAdaptState.ev100 < brightState.ev100);
    CHECK(midAdaptState.ev100 > LuminanceToEv100(0.05f) + 0.5f);
    CHECK(midAdaptState.exposure > brightState.exposure);

    ExposureState darkState;
    for (int step = 0; step < 12; ++step) {
        runFrame(0.05f, 0.05f, 0.05f, 25.0f, 1u, aeParams, 0.5f, ppParams, false, darkState, timings);
    }
    CHECK(std::isfinite(darkState.ev100));
    CHECK(std::isfinite(darkState.exposure));
    CHECK(darkState.validPixels == kW * kH);
    CHECK(darkState.avgLuminance == doctest::Approx(0.05f).epsilon(0.08f));
    CHECK(darkState.ev100 == doctest::Approx(LuminanceToEv100(0.05f)).epsilon(0.15f));
    // Dark HDR exposure multiplier must be dramatically higher than bright HDR exposure multiplier.
    CHECK(darkState.exposure > brightState.exposure * 50.0f);

    const PixelRgba darkSdr = sampleBgra(kW / 2u, kH / 2u);
    CHECK(darkSdr.a == 255u);
    // Auto-exposed dark (0.05, 0.05, 0.05) should be lifted to a similar midtone as the bright scene!
    CHECK(darkSdr.r >= 50u);
    CHECK(darkSdr.r <= 180u);

    // 3. Verify clamping at minEv100 on ultra-dark HDR (0.001) and maxEv100 on ultra-bright HDR (500.0).
    AutoExposureParams snapParams = aeParams;
    snapParams.resetAdaptation = true;
    ExposureState clampedBright;
    runFrame(500.0f, 500.0f, 500.0f, 10.0f, 0u, snapParams, 0.016f, ppParams, false, clampedBright, timings);
    CHECK(clampedBright.ev100 <= aeParams.maxEv100 + 1e-3f);

    ExposureState clampedDark;
    runFrame(0.001f, 0.001f, 0.001f, 10.0f, 0u, snapParams, 0.016f, ppParams, false, clampedDark, timings);
    CHECK(clampedDark.ev100 >= aeParams.minEv100 - 1e-3f);

    // 4. Verify Extended Debug Views: LinearDepth (6), StencilCategory (7), and HiZ (8).
    PostProcessParams dbgDepth = ppParams;
    dbgDepth.debugView = static_cast<uint32_t>(DebugView::LinearDepth);
    ExposureState dummy;
    runFrame(1.0f, 1.0f, 1.0f, 4.0f, 1u, aeParams, 0.016f, dbgDepth, true, dummy, timings);
    const PixelRgba nearDepthPx = sampleBgra(kW / 2u, kH / 2u);

    runFrame(1.0f, 1.0f, 1.0f, 300.0f, 1u, aeParams, 0.016f, dbgDepth, true, dummy, timings);
    const PixelRgba farDepthPx = sampleBgra(kW / 2u, kH / 2u);
    // Near linear depth (4 yd -> warm/bright) must look distinct from far linear depth (300 yd -> cool/dark blue).
    CHECK(nearDepthPx.r > farDepthPx.r + 40u);

    PostProcessParams dbgStencil = ppParams;
    dbgStencil.debugView = static_cast<uint32_t>(DebugView::StencilCategory);
    // Category 1 = Terrain (vivid green)
    runFrame(1.0f, 1.0f, 1.0f, 20.0f, 1u, aeParams, 0.016f, dbgStencil, true, dummy, timings);
    const PixelRgba terrainPx = sampleBgra(kW / 2u, kH / 2u);
    CHECK(terrainPx.g > terrainPx.r + 50u);
    CHECK(terrainPx.g > terrainPx.b + 50u);

    // Category 2 | 0x40 = WMO + Indoor hatch
    runFrame(1.0f, 1.0f, 1.0f, 20.0f, 2u | 0x40u, aeParams, 0.016f, dbgStencil, true, dummy, timings);
    const PixelRgba wmoIndoorHatch = sampleBgra(0u, 0u);  // (0+0)&7 == 0 -> hatched (darker)
    const PixelRgba wmoIndoorPlain = sampleBgra(3u, 0u);  // (3+0)&7 == 3 -> unhatched (brighter)
    CHECK(wmoIndoorPlain.r > wmoIndoorHatch.r + 40u);

    // DebugView::HiZ (8)
    PostProcessParams dbgHiz = ppParams;
    dbgHiz.debugView = static_cast<uint32_t>(DebugView::HiZ);
    runFrame(1.0f, 1.0f, 1.0f, 40.0f, 1u, aeParams, 0.016f, dbgHiz, true, dummy, timings);
    const PixelRgba hizPx = sampleBgra(kW / 2u + 3u, kH / 2u + 3u);
    CHECK((hizPx.r > 0u || hizPx.g > 0u || hizPx.b > 0u));

    CHECK(frames.WaitIdle());
    allocator.Destroy(sdrReadback);
    allocator.Destroy(expReadback);
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
