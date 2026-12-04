// GPU validation test for wxl-vulkan-render-frame:
// allocates HDR RGBA16F + lightweight G-Buffer (NormalRoughness, MotionVectors) + D32F depth in TargetPool,
// executes a multi-pass FrameGraph with automatic Vulkan 1.3 synchronization2 barriers, resizes targets
// mid-session with deferred safe retirement, and asserts 0 Vulkan validation messages.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "GpuRig.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/PostProcess.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <cmath>
#include <cstdio>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::frame;

TEST_CASE("TargetPool + FrameGraph allocate HDR/G-Buffer targets, run passes, resize, and retire cleanly") {
    test::Counters counters;
    const Logger log(test::Print, &counters);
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

    auto pipelinesRes = core::Pipelines::Create(device, bindless, core::PipelinesDesc());
    REQUIRE(static_cast<bool>(pipelinesRes));
    core::Pipelines& pipelines = *pipelinesRes.Value();

    TargetPool pool(device, allocator, bindless, &frames);

    // Frame 1: allocate 256x144 HDR + G-Buffer + Depth targets and run a 3-pass FrameGraph.
    auto hdrRes = pool.Ensure("scene-hdr", TargetDesc::HdrColor(256, 144));
    auto nrmRes = pool.Ensure("gbuf-normal", TargetDesc::NormalRoughness(256, 144));
    auto motRes = pool.Ensure("gbuf-motion", TargetDesc::MotionVectors(256, 144));
    auto depRes = pool.Ensure("scene-depth", TargetDesc::Depth(256, 144));
    auto sdrRes = pool.Ensure("scene-sdr", TargetDesc::SdrColor(256, 144));

    REQUIRE(static_cast<bool>(hdrRes));
    REQUIRE(static_cast<bool>(nrmRes));
    REQUIRE(static_cast<bool>(motRes));
    REQUIRE(static_cast<bool>(depRes));
    REQUIRE(static_cast<bool>(sdrRes));
    CHECK(pool.Count() == 5u);

    const TargetHandle hHdr = hdrRes.Value();
    const TargetHandle hNrm = nrmRes.Value();
    const TargetHandle hMot = motRes.Value();
    const TargetHandle hDep = depRes.Value();
    const TargetHandle hSdr = sdrRes.Value();

    CHECK(pool.Get(hHdr)->bindlessSlot != core::kNoSlot);
    CHECK(pool.Get(hNrm)->bindlessSlot != core::kNoSlot);
    CHECK(pool.Get(hMot)->bindlessSlot != core::kNoSlot);
    CHECK(pool.Get(hDep)->bindlessSlot != core::kNoSlot);
    CHECK(pool.Get(hSdr)->bindlessSlot != core::kNoSlot);

    const core::SamplerKey linearKey{};
    const uint32_t linearSampler = bindless.Sampler(linearKey);
    REQUIRE(linearSampler != core::kNoSlot);

    {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        FrameGraph fg;
        // Pass 1: write HDR scene color + G-Buffer normal/roughness + motion vectors + depth (clear).
        fg.AddPass({
            "world-hdr-gbuffer",
            {
                { hHdr, ResourceUse::WriteColor },
                { hNrm, ResourceUse::WriteColor },
                { hMot, ResourceUse::WriteColor },
                { hDep, ResourceUse::WriteDepth },
            },
            [&](const FrameContext& fc) {
                const Target* hdr = fc.targets->Get(hHdr);
                const float tint[4] = { 1.4f, 0.8f, 0.35f, 1.0f }; // HDR value > 1.0
                CHECK(test::DrawFull(device.Vk(), *slot, pipelines, bindless, hdr->view, hdr->desc.format,
                                     hdr->desc.width, hdr->desc.height, core::kNoSlot, linearSampler, tint));
            },
        });

        // Pass 2: sample HDR + G-Buffer + depth in fragment shader and write SDR output (simulates tonemap/post).
        fg.AddPass({
            "post-tonemap",
            {
                { hHdr, ResourceUse::ReadSampledFragment },
                { hNrm, ResourceUse::ReadSampledFragment },
                { hDep, ResourceUse::ReadSampledFragment },
                { hSdr, ResourceUse::WriteColor },
            },
            [&](const FrameContext& fc) {
                const Target* hdr = fc.targets->Get(hHdr);
                const Target* sdr = fc.targets->Get(hSdr);
                const float tint[4] = { 0.5f, 0.5f, 0.5f, 1.0f };
                CHECK(test::DrawFull(device.Vk(), *slot, pipelines, bindless, sdr->view, sdr->desc.format,
                                     sdr->desc.width, sdr->desc.height, hdr->bindlessSlot, linearSampler, tint));
            },
        });

        FrameContext fc{ slot->commands, &pool, 256, 144, 1 };
        const FrameStats st = fg.Execute(fc);
        CHECK(st.passesExecuted == 2u);
        CHECK(st.barriersEmitted == 8u);

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
    }

    // Frame 2: resize HDR target to 512x288 (verifies deferred safe retirement of old image + bindless slot).
    const VkImage oldHdrImage = pool.Get(hHdr)->image.handle;
    auto hdrResized = pool.Ensure("scene-hdr", TargetDesc::HdrColor(512, 288));
    REQUIRE(static_cast<bool>(hdrResized));
    CHECK(hdrResized.Value() == hHdr);
    CHECK(pool.Get(hHdr)->image.handle != oldHdrImage);
    CHECK(pool.Get(hHdr)->desc.width == 512u);

    {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        FrameGraph fg;
        fg.AddPass({
            "world-hdr-resized",
            { { hHdr, ResourceUse::WriteColor } },
            [&](const FrameContext& fc) {
                const Target* hdr = fc.targets->Get(hHdr);
                const float tint[4] = { 0.25f, 0.75f, 1.25f, 1.0f };
                CHECK(test::DrawFull(device.Vk(), *slot, pipelines, bindless, hdr->view, hdr->desc.format,
                                     hdr->desc.width, hdr->desc.height, core::kNoSlot, linearSampler, tint));
            },
        });

        FrameContext fc{ slot->commands, &pool, 512, 288, 2 };
        const FrameStats st = fg.Execute(fc);
        CHECK(st.passesExecuted == 1u);
        CHECK(st.barriersEmitted == 1u);

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
    }

    CHECK(frames.WaitIdle());
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}

TEST_CASE("PostProcess HDR Bloom + ACES/AgX Tonemap + DepthStencil + resize pass Vulkan 1.3 validation") {
    test::Counters counters;
    const Logger log(test::Print, &counters);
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

    auto postRes = PostProcess::Create(device, bindless);
    REQUIRE_MESSAGE(static_cast<bool>(postRes), (postRes ? std::string() : postRes.Failure().what));
    PostProcess& post = *postRes.Value();
    CHECK(post.PipelineLayout() != VK_NULL_HANDLE);
    CHECK(post.LinearSampler() != core::kNoSlot);

    TargetPool pool(device, allocator, bindless, &frames);

    // Allocate HDR + SDR + G-Buffer (NormalRoughness, MotionVectors) + DepthStencil + BlueNoise.
    constexpr uint32_t kW0 = 256u;
    constexpr uint32_t kH0 = 144u;
    constexpr uint32_t kW1 = 512u;
    constexpr uint32_t kH1 = 288u;

    auto hdrRes = pool.Ensure("scene-hdr", TargetDesc::HdrColor(kW0, kH0));
    auto sdrRes = pool.Ensure("scene-sdr", TargetDesc::SdrColor(kW0, kH0));
    auto nrmRes = pool.Ensure("gbuf-normal", TargetDesc::NormalRoughness(kW0, kH0));
    auto motRes = pool.Ensure("gbuf-motion", TargetDesc::MotionVectors(kW0, kH0));
    auto dsRes = pool.Ensure("scene-depth-stencil", TargetDesc::DepthStencil(kW0, kH0));
    auto bnRes = pool.Ensure("blue-noise", TargetDesc::BlueNoise(64, 4));

    REQUIRE(static_cast<bool>(hdrRes));
    REQUIRE(static_cast<bool>(sdrRes));
    REQUIRE(static_cast<bool>(nrmRes));
    REQUIRE(static_cast<bool>(motRes));
    REQUIRE(static_cast<bool>(dsRes));
    REQUIRE(static_cast<bool>(bnRes));

    const TargetHandle hHdr = hdrRes.Value();
    const TargetHandle hSdr = sdrRes.Value();
    const TargetHandle hNrm = nrmRes.Value();
    const TargetHandle hMot = motRes.Value();
    const TargetHandle hDs = dsRes.Value();
    const TargetHandle hBn = bnRes.Value();

    // Verify DepthStencil created both depth and 8-bit stencil sampled views + combined dynamic-rendering view.
    const Target* dsTarget = pool.Get(hDs);
    REQUIRE(dsTarget != nullptr);
    CHECK(FormatHasStencil(dsTarget->desc.format));
    CHECK(dsTarget->view != VK_NULL_HANDLE);
    CHECK(dsTarget->stencilView != VK_NULL_HANDLE);
    CHECK(dsTarget->depthStencilView != VK_NULL_HANDLE);
    CHECK(dsTarget->bindlessSlot != core::kNoSlot);
    CHECK(dsTarget->stencilBindlessSlot != core::kNoSlot);
    CHECK(dsTarget->stencilBindlessSlot != dsTarget->bindlessSlot);

    // Verify re-ensuring DepthStencil with the same logical descriptor does not reallocate (even after GPU fallback).
    const VkImage initialDsImg = dsTarget->image.handle;
    auto dsReuse = pool.Ensure("scene-depth-stencil", TargetDesc::DepthStencil(kW0, kH0));
    REQUIRE(static_cast<bool>(dsReuse));
    CHECK(dsReuse.Value() == hDs);
    CHECK(pool.Get(hDs)->image.handle == initialDsImg);
    CHECK(pool.Get(hBn)->bindlessSlot != core::kNoSlot);

    // Host-visible readback buffer large enough for the resized 512x288 BGRA8 SDR target.
    rhi::BufferDesc rbDesc;
    rbDesc.size = static_cast<uint64_t>(kW1) * kH1 * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use = rhi::MemoryUse::GpuToCpu;
    rbDesc.name = "post-sdr-readback";
    auto rbRes = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer readback = rbRes.Value();
    REQUIRE(readback.mapped != nullptr);

    struct PixelRgba {
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
        uint8_t a = 0;
    };

    auto sampleReadbackBgra = [&](uint32_t width, uint32_t x, uint32_t y) -> PixelRgba {
        const auto* bytes = static_cast<const uint8_t*>(readback.mapped);
        const size_t idx = (static_cast<size_t>(y) * width + x) * 4u;
        return { bytes[idx + 2u], bytes[idx + 1u], bytes[idx + 0u], bytes[idx + 3u] };
    };

    // Helper: renders a dark background + bright HDR sun spot float4(4.0, 2.0, 0.5, 1.0) into hdrColor,
    // clears G-Buffer + DepthStencil, executes PostProcess, and copies SDR to readback.
    auto runPostFrame = [&](uint32_t w, uint32_t h, uint32_t spotHalfSize, uint64_t frameIdx, const PostProcessParams& params) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        FrameGraph fg;
        fg.AddPass({
            "world-hdr-sunspot",
            {
                { hHdr, ResourceUse::WriteColor },
                { hNrm, ResourceUse::WriteColor },
                { hMot, ResourceUse::WriteColor },
                { hDs, ResourceUse::WriteDepth },
            },
            [&](const FrameContext& fc) {
                const VolkDeviceTable& vk = device.Vk();
                const Target* hdr = fc.targets->Get(hHdr);
                const Target* nrm = fc.targets->Get(hNrm);
                const Target* mot = fc.targets->Get(hMot);
                const Target* ds = fc.targets->Get(hDs);

                VkRenderingAttachmentInfo colors[3] = {};
                colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[0].imageView = hdr->view;
                colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[0].clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };

                colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[1].imageView = nrm->view;
                colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                colors[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[1].clearValue.color = { { 0.5f, 0.5f, 1.0f, 0.35f } };

                colors[2] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[2].imageView = mot->view;
                colors[2].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[2].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                colors[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[2].clearValue.color = { { 0.02f, -0.01f, 0.0f, 0.0f } };

                VkRenderingAttachmentInfo depthAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                depthAtt.imageView = ds->depthStencilView;
                depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depthAtt.clearValue.depthStencil = { 0.5f, 7u };

                VkRenderingAttachmentInfo stencilAtt = depthAtt;

                VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                rendering.renderArea = { { 0, 0 }, { w, h } };
                rendering.layerCount = 1;
                rendering.colorAttachmentCount = 3;
                rendering.pColorAttachments = colors;
                rendering.pDepthAttachment = &depthAtt;
                rendering.pStencilAttachment = &stencilAtt;

                vk.vkCmdBeginRendering(fc.commands, &rendering);

                // Stamp a bright HDR sun spot float4(4.0, 2.0, 0.5, 1.0) in the center of attachment 0 (hdrColor).
                VkClearAttachment sunClear = {};
                sunClear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                sunClear.colorAttachment = 0;
                sunClear.clearValue.color = { { 4.0f, 2.0f, 0.5f, 1.0f } };

                VkClearRect sunRect = {};
                sunRect.rect = {
                    { static_cast<int32_t>(w / 2u - spotHalfSize), static_cast<int32_t>(h / 2u - spotHalfSize) },
                    { spotHalfSize * 2u, spotHalfSize * 2u },
                };
                sunRect.baseArrayLayer = 0;
                sunRect.layerCount = 1;
                vk.vkCmdClearAttachments(fc.commands, 1, &sunClear, 1, &sunRect);

                vk.vkCmdEndRendering(fc.commands);
            },
        });

        auto addedRes = post.AddPasses(fg, pool, hHdr, hSdr, params, hNrm, hMot);
        REQUIRE_MESSAGE(static_cast<bool>(addedRes), (addedRes ? std::string() : addedRes.Failure().what));
        CHECK(addedRes.Value() == PostProcessPassCount(w, h, params));

        fg.AddPass({
            "readback-sdr",
            { { hSdr, ResourceUse::TransferSrc } },
            [&](const FrameContext& fc) {
                const Target* sdr = fc.targets->Get(hSdr);
                VkBufferImageCopy copy = {};
                copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                copy.imageExtent = { w, h, 1 };
                device.Vk().vkCmdCopyImageToBuffer(
                    fc.commands, sdr->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &copy);
            },
        });

        const FrameStats stats = fg.Execute({ slot->commands, &pool, w, h, frameIdx });
        CHECK(stats.passesExecuted == 2u + addedRes.Value());
        CHECK(stats.barriersEmitted > 0u);

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());
        allocator.Invalidate(readback);
    };

    // Frame 1: ACES tonemap + 5-mip Dual-Kawase bloom at 256x144.
    PostProcessParams acesParams;
    acesParams.exposure = 1.0f;
    acesParams.bloomStrength = 0.15f;
    acesParams.bloomThreshold = 1.0f;
    acesParams.bloomKnee = 0.5f;
    acesParams.bloomMipCount = 5u;
    acesParams.tonemapOperator = TonemapOperator::Aces;
    acesParams.ditherStrength = 0.0f;
    runPostFrame(kW0, kH0, 12u, 1u, acesParams);

    const PixelRgba acesCenter = sampleReadbackBgra(kW0, kW0 / 2u, kH0 / 2u);
    const PixelRgba acesHalo = sampleReadbackBgra(kW0, kW0 / 2u + 20u, kH0 / 2u); // 8 px outside sun spot (HDR was 0.0)
    const PixelRgba acesCorner = sampleReadbackBgra(kW0, 2u, 2u);

    CHECK(acesCenter.a == 255u);
    CHECK(acesCenter.r >= 180u);
    CHECK(acesCenter.r > acesCenter.g);
    CHECK(acesCenter.g > acesCenter.b);
    CHECK(acesCenter.b > 0u);
    // Bloom halo must spread positive energy from the >1.0 sun spot to neighboring dark pixels.
    CHECK(acesHalo.r >= 15u);
    CHECK(acesHalo.r > acesHalo.b);
    // Far corner stays near black.
    CHECK(acesCorner.r <= 8u);
    CHECK(acesCorner.g <= 8u);
    CHECK(acesCorner.b <= 8u);

    // Frame 2: AgX tonemap + 5-mip bloom at 256x144.
    PostProcessParams agxParams = acesParams;
    agxParams.tonemapOperator = TonemapOperator::AgX;
    runPostFrame(kW0, kH0, 12u, 2u, agxParams);

    const PixelRgba agxCenter = sampleReadbackBgra(kW0, kW0 / 2u, kH0 / 2u);
    const PixelRgba agxHalo = sampleReadbackBgra(kW0, kW0 / 2u + 20u, kH0 / 2u);

    CHECK(agxCenter.a == 255u);
    CHECK(agxCenter.r >= 160u);
    CHECK(agxCenter.r > agxCenter.g);
    CHECK(agxCenter.g > agxCenter.b);
    CHECK(agxCenter.b > 0u);
    CHECK(agxHalo.r >= 15u);
    // AgX and ACES produce visibly distinct highlight rolloff / desaturation on (4.0, 2.0, 0.5).
    CHECK((agxCenter.r != acesCenter.r || agxCenter.g != acesCenter.g || agxCenter.b != acesCenter.b));

    // Frame 3: Mid-session resize to 512x288 (HDR, SDR, G-Buffer, DepthStencil, and all 5 bloom mips reallocate cleanly).
    const VkImage oldHdrImg = pool.Get(hHdr)->image.handle;
    const VkImage oldDsImg = pool.Get(hDs)->image.handle;
    REQUIRE(static_cast<bool>(pool.Ensure("scene-hdr", TargetDesc::HdrColor(kW1, kH1))));
    REQUIRE(static_cast<bool>(pool.Ensure("scene-sdr", TargetDesc::SdrColor(kW1, kH1))));
    REQUIRE(static_cast<bool>(pool.Ensure("gbuf-normal", TargetDesc::NormalRoughness(kW1, kH1))));
    REQUIRE(static_cast<bool>(pool.Ensure("gbuf-motion", TargetDesc::MotionVectors(kW1, kH1))));
    REQUIRE(static_cast<bool>(pool.Ensure("scene-depth-stencil", TargetDesc::DepthStencil(kW1, kH1))));

    CHECK(pool.Get(hHdr)->image.handle != oldHdrImg);
    CHECK(pool.Get(hDs)->image.handle != oldDsImg);
    CHECK(pool.Get(hDs)->stencilView != VK_NULL_HANDLE);
    CHECK(pool.Get(hDs)->stencilBindlessSlot != core::kNoSlot);

    PostProcessParams resizedParams = acesParams;
    resizedParams.tonemapOperator = TonemapOperator::Neutral;
    resizedParams.ditherStrength = 1.0f;
    runPostFrame(kW1, kH1, 24u, 3u, resizedParams);

    const PixelRgba resizedCenter = sampleReadbackBgra(kW1, kW1 / 2u, kH1 / 2u);
    const PixelRgba resizedHalo = sampleReadbackBgra(kW1, kW1 / 2u + 36u, kH1 / 2u);
    const PixelRgba resizedCorner = sampleReadbackBgra(kW1, 2u, 2u);

    CHECK(resizedCenter.a == 255u);
    CHECK(resizedCenter.r >= 180u);
    CHECK(resizedCenter.r > resizedCenter.g);
    CHECK(resizedCenter.g > resizedCenter.b);
    CHECK(resizedHalo.r >= 10u);
    CHECK(resizedCorner.r <= 8u);

    CHECK(frames.WaitIdle());
    allocator.Destroy(readback);
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
