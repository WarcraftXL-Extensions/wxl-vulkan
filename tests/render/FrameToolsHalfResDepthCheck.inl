// SPDX-License-Identifier: GPL-3.0-or-later
// Part of FrameToolsGpuTest.cpp: the half-resolution depth and its joint bilateral upsample (depth, normal and 8-bit
// stencil edges) on the GPU, read back and checked. The GPU case of FrameToolsGpuPassTest.inl runs it.

namespace {

    // Section 2 of the FrameTools GPU case, on the case's device, frames, tools and target pool.
    void CheckHalfResDepthBilateralUpsample(rhi::Device& device, rhi::Allocator& allocator, core::Frames& frames,
                                            FrameTools& tools, TargetPool& pool) {
        constexpr uint32_t kW = 256u;
        constexpr uint32_t kH = 144u;
        constexpr uint32_t kHalfW = HalfResExtent(kW, kH).width;
        constexpr uint32_t kHalfH = HalfResExtent(kW, kH).height;

        TargetDesc linDepthDesc;
        linDepthDesc.format = VK_FORMAT_R32_SFLOAT;
        linDepthDesc.width = kW;
        linDepthDesc.height = kH;
        linDepthDesc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        linDepthDesc.name = "linear-depth";

        auto hLinDepthRes = pool.Ensure("linear-depth", linDepthDesc);
        auto hDsRes = pool.Ensure("bilateral-depth-stencil", TargetDesc::DepthStencil(kW, kH));
        auto hNrmRes = pool.Ensure("bilateral-normal", TargetDesc::NormalRoughness(kW, kH));
        auto hHalfFxRes = pool.Ensure("bilateral-half-fx", TargetDesc::HalfResHdr(kW, kH));
        auto hFullOutRes = pool.Ensure("bilateral-full-out", TargetDesc::HdrColor(kW, kH));

        REQUIRE(static_cast<bool>(hLinDepthRes));
        REQUIRE(static_cast<bool>(hDsRes));
        REQUIRE(static_cast<bool>(hNrmRes));
        REQUIRE(static_cast<bool>(hHalfFxRes));
        REQUIRE(static_cast<bool>(hFullOutRes));

        const TargetHandle hLinDepth = hLinDepthRes.Value();
        const TargetHandle hDs = hDsRes.Value();
        const TargetHandle hNrm = hNrmRes.Value();
        const TargetHandle hHalfFx = hHalfFxRes.Value();
        const TargetHandle hFullOut = hFullOutRes.Value();

        REQUIRE(pool.Get(hDs)->stencilBindlessSlot != core::kNoSlot);

        rhi::BufferDesc halfDepthRbDesc;
        halfDepthRbDesc.size = static_cast<uint64_t>(kHalfW) * kHalfH * 16u;
        halfDepthRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        halfDepthRbDesc.use = rhi::MemoryUse::GpuToCpu;
        halfDepthRbDesc.name = "half-depth-readback";
        auto halfDepthRbRes = allocator.CreateBuffer(halfDepthRbDesc);
        REQUIRE(static_cast<bool>(halfDepthRbRes));
        rhi::Buffer halfDepthRb = halfDepthRbRes.Value();

        rhi::BufferDesc fullOutRbDesc;
        fullOutRbDesc.size = static_cast<uint64_t>(kW) * kH * 8u; // RGBA16F = 8 bytes/pixel
        fullOutRbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        fullOutRbDesc.use = rhi::MemoryUse::GpuToCpu;
        fullOutRbDesc.name = "bilateral-out-readback";
        auto fullOutRbRes = allocator.CreateBuffer(fullOutRbDesc);
        REQUIRE(static_cast<bool>(fullOutRbRes));
        rhi::Buffer fullOutRb = fullOutRbRes.Value();

        auto runSplitBilateral = [&](float leftDepth, float rightDepth,
                                     uint32_t leftStencil, uint32_t rightStencil,
                                     const float leftNormal[4], const float rightNormal[4]) {
            core::FrameSlot* slot = frames.Begin();
            REQUIRE(slot != nullptr);

            FrameGraph fg;

            // Render split foreground (left half) / sky (right half) linear depth, normal, and 8-bit stencil.
            fg.AddPass({
                "split-scene-guides",
                {
                    { hLinDepth, ResourceUse::WriteColor },
                    { hNrm, ResourceUse::WriteColor },
                    { hDs, ResourceUse::WriteDepth },
                },
                [&](const FrameContext& fc) {
                    const VolkDeviceTable& vk = device.Vk();
                    const Target* ld = fc.targets->Get(hLinDepth);
                    const Target* nrm = fc.targets->Get(hNrm);
                    const Target* ds = fc.targets->Get(hDs);

                    VkRenderingAttachmentInfo colors[2] = {};
                    colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                    colors[0].imageView = ld->view;
                    colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    colors[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    colors[0].clearValue.color = { { rightDepth, 0.0f, 0.0f, 1.0f } };

                    colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                    colors[1].imageView = nrm->view;
                    colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    colors[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    colors[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    colors[1].clearValue.color = { { rightNormal[0], rightNormal[1], rightNormal[2], rightNormal[3] } };

                    VkRenderingAttachmentInfo dsAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                    dsAtt.imageView = ds->depthStencilView;
                    dsAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    dsAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    dsAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    dsAtt.clearValue.depthStencil = { 0.99f, rightStencil };

                    VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                    rendering.renderArea = { { 0, 0 }, { kW, kH } };
                    rendering.layerCount = 1;
                    rendering.colorAttachmentCount = 2;
                    rendering.pColorAttachments = colors;
                    rendering.pDepthAttachment = &dsAtt;
                    rendering.pStencilAttachment = &dsAtt;

                    vk.vkCmdBeginRendering(fc.commands, &rendering);

                    VkClearAttachment leftClears[3] = {};
                    leftClears[0].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    leftClears[0].colorAttachment = 0;
                    leftClears[0].clearValue.color = { { leftDepth, 0.0f, 0.0f, 1.0f } };

                    leftClears[1].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    leftClears[1].colorAttachment = 1;
                    leftClears[1].clearValue.color = { { leftNormal[0], leftNormal[1], leftNormal[2], leftNormal[3] } };

                    leftClears[2].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                    leftClears[2].clearValue.depthStencil = { 0.25f, leftStencil };

                    VkClearRect leftRect = {};
                    leftRect.rect = { { 0, 0 }, { kW / 2u, kH } };
                    leftRect.baseArrayLayer = 0;
                    leftRect.layerCount = 1;
                    vk.vkCmdClearAttachments(fc.commands, 3, leftClears, 1, &leftRect);

                    vk.vkCmdEndRendering(fc.commands);
                },
            });

            // Render half-res effect: bright green on left half, black on right half.
            fg.AddPass({
                "split-half-effect",
                { { hHalfFx, ResourceUse::WriteColor } },
                [&](const FrameContext& fc) {
                    const VolkDeviceTable& vk = device.Vk();
                    const Target* fx = fc.targets->Get(hHalfFx);

                    VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                    color.imageView = fx->view;
                    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    color.clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };

                    VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                    rendering.renderArea = { { 0, 0 }, { kHalfW, kHalfH } };
                    rendering.layerCount = 1;
                    rendering.colorAttachmentCount = 1;
                    rendering.pColorAttachments = &color;

                    vk.vkCmdBeginRendering(fc.commands, &rendering);

                    VkClearAttachment greenClear = {};
                    greenClear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    greenClear.colorAttachment = 0;
                    greenClear.clearValue.color = { { 0.0f, 4.0f, 0.0f, 1.0f } };

                    VkClearRect leftHalfRect = {};
                    leftHalfRect.rect = { { 0, 0 }, { kHalfW / 2u, kHalfH } };
                    leftHalfRect.baseArrayLayer = 0;
                    leftHalfRect.layerCount = 1;
                    vk.vkCmdClearAttachments(fc.commands, 1, &greenClear, 1, &leftHalfRect);

                    vk.vkCmdEndRendering(fc.commands);
                },
            });

            auto halfDepthRes = tools.AddHalfResDepthPass(fg, pool, hLinDepth);
            REQUIRE_MESSAGE(static_cast<bool>(halfDepthRes), (halfDepthRes ? std::string() : halfDepthRes.Failure().what));
            const TargetHandle hHalfDepth = halfDepthRes.Value();

            BilateralUpsampleParams bParams;
            bParams.depthWeight = 32.0f;
            bParams.normalPower = 16.0f;
            bParams.stencilMask = 0xFFu;
            bParams.depthChannel = HalfResDepthChannel::Avg;
            auto bilatRes = tools.AddBilateralUpsamplePass(
                fg, pool, hHalfFx, hHalfDepth, hLinDepth, hFullOut, bParams, hNrm, hDs);
            REQUIRE_MESSAGE(static_cast<bool>(bilatRes), (bilatRes ? std::string() : bilatRes.Failure().what));

            fg.AddPass({
                "readback-bilateral",
                {
                    { hHalfDepth, ResourceUse::TransferSrc },
                    { hFullOut, ResourceUse::TransferSrc },
                },
                [&](const FrameContext& fc) {
                    const Target* hd = fc.targets->Get(hHalfDepth);
                    const Target* fo = fc.targets->Get(hFullOut);

                    VkBufferImageCopy copyHalf = {};
                    copyHalf.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                    copyHalf.imageExtent = { kHalfW, kHalfH, 1 };
                    device.Vk().vkCmdCopyImageToBuffer(
                        fc.commands, hd->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, halfDepthRb.handle, 1, &copyHalf);

                    VkBufferImageCopy copyFull = {};
                    copyFull.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                    copyFull.imageExtent = { kW, kH, 1 };
                    device.Vk().vkCmdCopyImageToBuffer(
                        fc.commands, fo->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fullOutRb.handle, 1, &copyFull);
                },
            });

            const FrameStats stats = fg.Execute({ slot->commands, &pool, kW, kH, 1 });
            CHECK(stats.passesExecuted == 5u);
            CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
            CHECK(frames.WaitIdle());
            allocator.Invalidate(halfDepthRb);
            allocator.Invalidate(fullOutRb);
        };

        // Case A: Full foreground (depth=10, stencil=1, normal=+X) vs sky (depth=1000, stencil=0, normal=+Z).
        const float fgNormal[4] = { 1.0f, 0.5f, 0.5f, 0.25f };
        const float skyNormal[4] = { 0.5f, 0.5f, 1.0f, 0.5f };
        runSplitBilateral(10.0f, 1000.0f, 1u, 0u, fgNormal, skyNormal);

        const RgbaF32 hdLeft = SampleFloat4(halfDepthRb.mapped, kHalfW, 32u, 36u);
        const RgbaF32 hdRight = SampleFloat4(halfDepthRb.mapped, kHalfW, 96u, 36u);
        CHECK(hdLeft.r == doctest::Approx(10.0f));
        CHECK(hdLeft.g == doctest::Approx(10.0f));
        CHECK(hdLeft.b == doctest::Approx(10.0f));
        CHECK(hdLeft.a == doctest::Approx(10.0f));
        CHECK(hdRight.r == doctest::Approx(1000.0f));
        CHECK(hdRight.g == doctest::Approx(1000.0f));
        CHECK(hdRight.b == doctest::Approx(1000.0f));
        CHECK(hdRight.a == doctest::Approx(1000.0f));

        // Check foreground interior and exact right edge of foreground (x = 127).
        const RgbaF32 fgInterior = SampleHalf4(fullOutRb.mapped, kW, 64u, 72u);
        const RgbaF32 fgEdge = SampleHalf4(fullOutRb.mapped, kW, 127u, 72u);
        CHECK(fgInterior.g == doctest::Approx(4.0f).epsilon(0.05));
        CHECK(fgInterior.r < 0.01f);
        CHECK(fgEdge.g == doctest::Approx(4.0f).epsilon(0.05));
        CHECK(fgEdge.r < 0.01f);

        // Check sky side immediately across the discontinuity (x = 128 across entire height) and interior: ZERO green bleed!
        float maxSkyGreen = 0.0f;
        for (uint32_t y = 0; y < kH; ++y) {
            const RgbaF32 skyEdge = SampleHalf4(fullOutRb.mapped, kW, 128u, y);
            maxSkyGreen = (std::max)(maxSkyGreen, skyEdge.g);
        }
        const RgbaF32 skyInterior = SampleHalf4(fullOutRb.mapped, kW, 192u, 72u);
        CHECK(maxSkyGreen < 0.01f);
        CHECK(skyInterior.g < 0.01f);

        // Case B: Stencil-ONLY discontinuity (identical depth=10 and identical normal on both sides, stencil=1 vs 0).
        // Proves 8-bit stencilBindlessSlot actively prevents bleeding even when depth and normal match!
        runSplitBilateral(10.0f, 10.0f, 1u, 0u, skyNormal, skyNormal);
        const RgbaF32 stencilFgEdge = SampleHalf4(fullOutRb.mapped, kW, 127u, 72u);
        const RgbaF32 stencilSkyEdge = SampleHalf4(fullOutRb.mapped, kW, 128u, 72u);
        CHECK(stencilFgEdge.g == doctest::Approx(4.0f).epsilon(0.05));
        CHECK(stencilSkyEdge.g < 0.01f);

        allocator.Destroy(halfDepthRb);
        allocator.Destroy(fullOutRb);
    }

} // namespace
