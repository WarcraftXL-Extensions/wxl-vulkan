// Part of FrameToolsGpuTest.cpp: the blue noise upload, the half-resolution depth with its bilateral
// upsample, and the scene colour pyramid with its resize, on the GPU.

TEST_CASE("FrameTools GPU: BlueNoise upload, HalfResDepth + BilateralUpsample edge preservation, and SceneColorPyramid + resize") {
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

    // The bindless set outlives the frames: their deferred work frees its slots when they end.
    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(framesRes));
    REQUIRE(static_cast<bool>(bindlessRes));
    core::Frames& frames = *framesRes.Value();
    core::Bindless& bindless = *bindlessRes.Value();

    auto toolsRes = FrameTools::Create(device, allocator, bindless, &frames);
    REQUIRE_MESSAGE(static_cast<bool>(toolsRes), (toolsRes ? std::string() : toolsRes.Failure().what));
    FrameTools& tools = *toolsRes.Value();
    CHECK(tools.PipelineLayout() != VK_NULL_HANDLE);
    CHECK(tools.LinearSampler() != core::kNoSlot);

    TargetPool pool(device, allocator, bindless, &frames);

    // -------------------------------------------------------------------------
    // 1. BlueNoise 64x64x64 R8_UNORM 2D array upload + bindless slot validation
    // -------------------------------------------------------------------------
    {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);

        auto bnRes = tools.EnsureBlueNoise(slot->commands, pool);
        REQUIRE_MESSAGE(static_cast<bool>(bnRes), (bnRes ? std::string() : bnRes.Failure().what));
        const TargetHandle hBn = bnRes.Value();
        const Target* bn = pool.Get(hBn);
        REQUIRE(bn != nullptr);
        CHECK(bn->desc.format == VK_FORMAT_R8_UNORM);
        CHECK(bn->desc.width == kBlueNoiseSize);
        CHECK(bn->desc.height == kBlueNoiseSize);
        CHECK(bn->desc.layers == kBlueNoiseSlices);
        CHECK(bn->bindlessSlot != core::kNoSlot);
        CHECK(tools.BlueNoiseSlot(pool) == bn->bindlessSlot);

        // Second call on the same image must be idempotent.
        const VkImage uploadedImg = bn->image.handle;
        auto bnAgain = tools.EnsureBlueNoise(slot->commands, pool);
        REQUIRE(static_cast<bool>(bnAgain));
        CHECK(bnAgain.Value() == hBn);
        CHECK(pool.Get(hBn)->image.handle == uploadedImg);

        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());
    }

    // Verify manual-staging overload of EnsureBlueNoise on a separate pool.
    {
        auto toolsManualRes = FrameTools::Create(device, allocator, bindless, nullptr);
        REQUIRE(static_cast<bool>(toolsManualRes));
        FrameTools& toolsManual = *toolsManualRes.Value();
        TargetPool manualPool(device, allocator, bindless, &frames);

        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        rhi::Buffer stagingOut;
        auto bnRes = toolsManual.EnsureBlueNoise(slot->commands, manualPool, stagingOut);
        REQUIRE(static_cast<bool>(bnRes));
        CHECK(stagingOut.handle != VK_NULL_HANDLE);
        CHECK(toolsManual.BlueNoiseSlot(manualPool) != core::kNoSlot);
        CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        CHECK(frames.WaitIdle());
        allocator.Destroy(stagingOut);
        manualPool.Clear();
        CHECK(frames.WaitIdle());
    }

    // -------------------------------------------------------------------------
    // 2. HalfResDepth + Joint Bilateral Upsample (depth + normal + 8-bit stencil)
    // -------------------------------------------------------------------------
    {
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

    // -------------------------------------------------------------------------
    // 3. SceneColorPyramid (13-tap Jimenez mip 0..3 readback + mid-session resize)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kW0 = 256u;
        constexpr uint32_t kH0 = 144u;
        constexpr uint32_t kW1 = 512u;
        constexpr uint32_t kH1 = 288u;

        auto hHdrRes = pool.Ensure("pyramid-scene-hdr", TargetDesc::HdrColor(kW0, kH0));
        REQUIRE(static_cast<bool>(hHdrRes));
        const TargetHandle hHdr = hHdrRes.Value();

        // Allocate 4 readback buffers sized for mip 0..3 at the larger resized resolution (512x288).
        std::array<rhi::Buffer, 4> mipReadbacks = {};
        for (uint32_t i = 0; i < 4u; ++i) {
            const Extent2D maxExt = BloomMipExtent(kW1, kH1, i);
            rhi::BufferDesc rbDesc;
            rbDesc.size = static_cast<uint64_t>(maxExt.width) * maxExt.height * 8u; // RGBA16F
            rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            rbDesc.use = rhi::MemoryUse::GpuToCpu;
            rbDesc.name = "pyramid-mip-readback";
            auto rbRes = allocator.CreateBuffer(rbDesc);
            REQUIRE(static_cast<bool>(rbRes));
            mipReadbacks[i] = rbRes.Value();
        }

        auto runPyramidFrame = [&](uint32_t w, uint32_t h, uint64_t frameIdx) -> SceneColorPyramidResult {
            core::FrameSlot* slot = frames.Begin();
            REQUIRE(slot != nullptr);

            FrameGraph fg;

            // Render high-contrast vertical HDR stripes + central bright HDR square.
            fg.AddPass({
                "pyramid-hdr-pattern",
                { { hHdr, ResourceUse::WriteColor } },
                [&](const FrameContext& fc) {
                    const VolkDeviceTable& vk = device.Vk();
                    const Target* hdr = fc.targets->Get(hHdr);

                    VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                    color.imageView = hdr->view;
                    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    color.clearValue.color = { { 0.25f, 0.25f, 0.25f, 1.0f } };

                    VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                    rendering.renderArea = { { 0, 0 }, { w, h } };
                    rendering.layerCount = 1;
                    rendering.colorAttachmentCount = 1;
                    rendering.pColorAttachments = &color;

                    vk.vkCmdBeginRendering(fc.commands, &rendering);

                    // Stamp high-frequency vertical bright HDR stripes (4px wide, stride 8px) across the scene.
                    std::vector<VkClearRect> stripeRects;
                    for (uint32_t x = 0; x + 4u <= w; x += 8u) {
                        VkClearRect r = {};
                        r.rect = { { static_cast<int32_t>(x), 0 }, { 4u, h } };
                        r.baseArrayLayer = 0;
                        r.layerCount = 1;
                        stripeRects.push_back(r);
                    }
                    VkClearAttachment stripeClear = {};
                    stripeClear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    stripeClear.colorAttachment = 0;
                    stripeClear.clearValue.color = { { 4.25f, 2.25f, 0.25f, 1.0f } };
                    vk.vkCmdClearAttachments(fc.commands, 1, &stripeClear,
                                             static_cast<uint32_t>(stripeRects.size()), stripeRects.data());

                    vk.vkCmdEndRendering(fc.commands);
                },
            });

            SceneColorPyramidParams pParams;
            pParams.mipCount = 5u;
            pParams.karisFirstMip = false;
            auto pyrRes = tools.AddSceneColorPyramidPasses(fg, pool, hHdr, pParams);
            REQUIRE_MESSAGE(static_cast<bool>(pyrRes), (pyrRes ? std::string() : pyrRes.Failure().what));
            const SceneColorPyramidResult pyr = pyrRes.Value();
            REQUIRE(pyr.mipCount >= 4u);

            std::vector<PassUsage> rbUsages;
            for (uint32_t i = 0; i < 4u; ++i) {
                rbUsages.push_back({ pyr.mips[i], ResourceUse::TransferSrc });
            }
            fg.AddPass({
                "readback-pyramid-mips",
                std::move(rbUsages),
                [&, pyr](const FrameContext& fc) {
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const Target* m = fc.targets->Get(pyr.mips[i]);
                        VkBufferImageCopy copy = {};
                        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                        copy.imageExtent = { m->desc.width, m->desc.height, 1 };
                        device.Vk().vkCmdCopyImageToBuffer(
                            fc.commands, m->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mipReadbacks[i].handle, 1, &copy);
                    }
                },
            });

            const FrameStats stats = fg.Execute({ slot->commands, &pool, w, h, frameIdx });
            CHECK(stats.passesExecuted == 2u + pyr.passesAdded);
            CHECK(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
            CHECK(frames.WaitIdle());
            for (uint32_t i = 0; i < 4u; ++i) {
                allocator.Invalidate(mipReadbacks[i]);
            }
            return pyr;
        };

        auto computeMipRedStats = [&](uint32_t mipIdx, uint32_t fullW, uint32_t fullH, double& outMean, double& outStdDev) {
            const Extent2D ext = BloomMipExtent(fullW, fullH, mipIdx);
            double sum = 0.0;
            double sumSq = 0.0;
            const size_t total = static_cast<size_t>(ext.width) * ext.height;
            for (uint32_t y = 0; y < ext.height; ++y) {
                for (uint32_t x = 0; x < ext.width; ++x) {
                    const float r = SampleHalf4(mipReadbacks[mipIdx].mapped, ext.width, x, y).r;
                    sum += static_cast<double>(r);
                    sumSq += static_cast<double>(r) * static_cast<double>(r);
                }
            }
            outMean = sum / static_cast<double>(total);
            const double var = (std::max)(0.0, (sumSq / static_cast<double>(total)) - outMean * outMean);
            outStdDev = std::sqrt(var);
        };

        // Frame 1 at 256x144: verify mip 0..3 energy conservation and progressive smoothing.
        const SceneColorPyramidResult pyr0 = runPyramidFrame(kW0, kH0, 10u);
        CHECK(pyr0.mipCount == 5u);

        double prevStd = 1e9;
        for (uint32_t i = 0; i < 4u; ++i) {
            double meanR = 0.0;
            double stdR = 0.0;
            computeMipRedStats(i, kW0, kH0, meanR, stdR);
            MESSAGE("Pyramid 256x144 mip " << i << ": meanR=" << meanR << " stdR=" << stdR);
            // Half the pixels are 4.25 and half are 0.25 -> energy-preserving mean is ~2.25.
            CHECK(meanR == doctest::Approx(2.25).epsilon(0.15));
            if (i > 0u) {
                CHECK(stdR <= prevStd + 1e-3);
            }
            prevStd = stdR;
        }
        // Mip 3 must be significantly smoother than mip 0 on the 8px-period stripe pattern.
        double mean0 = 0.0, std0 = 0.0, mean3 = 0.0, std3 = 0.0;
        computeMipRedStats(0u, kW0, kH0, mean0, std0);
        computeMipRedStats(3u, kW0, kH0, mean3, std3);
        CHECK(std0 > 0.5);
        CHECK(std3 < std0 * 0.25);

        // Frame 2: Mid-session resize to 512x288 (verifies all 5 scene-pyramid-mip-0..4 targets reallocate cleanly).
        const VkImage oldMip0Image = pool.Get(pyr0.mips[0])->image.handle;
        REQUIRE(static_cast<bool>(pool.Ensure("pyramid-scene-hdr", TargetDesc::HdrColor(kW1, kH1))));

        const SceneColorPyramidResult pyr1 = runPyramidFrame(kW1, kH1, 11u);
        CHECK(pyr1.mipCount == 5u);
        CHECK(pool.Get(pyr1.mips[0])->image.handle != oldMip0Image);
        CHECK(pool.Get(pyr1.mips[0])->desc.width == kW1 / 2u);
        CHECK(pool.Get(pyr1.mips[0])->desc.height == kH1 / 2u);

        double rMean0 = 0.0, rStd0 = 0.0, rMean3 = 0.0, rStd3 = 0.0;
        computeMipRedStats(0u, kW1, kH1, rMean0, rStd0);
        computeMipRedStats(3u, kW1, kH1, rMean3, rStd3);
        CHECK(rMean0 == doctest::Approx(2.25).epsilon(0.15));
        CHECK(rMean3 == doctest::Approx(2.25).epsilon(0.15));
        CHECK(rStd3 < rStd0 * 0.25);

        for (rhi::Buffer& rb : mipReadbacks) {
            allocator.Destroy(rb);
        }
    }

    CHECK(frames.WaitIdle());
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
