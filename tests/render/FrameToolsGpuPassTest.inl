// Part of FrameToolsGpuTest.cpp: the FrameTools GPU case. It checks the blue noise upload itself, then runs the
// half-resolution depth with its bilateral upsample (FrameToolsHalfResDepthCheck.inl) and the scene colour pyramid
// with its resize (FrameToolsPyramidCheck.inl) on the same device.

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
    CheckHalfResDepthBilateralUpsample(device, allocator, frames, tools, pool);

    // -------------------------------------------------------------------------
    // 3. SceneColorPyramid (13-tap Jimenez mip 0..3 readback + mid-session resize)
    // -------------------------------------------------------------------------
    CheckSceneColorPyramidResize(device, allocator, frames, tools, pool);

    CHECK(frames.WaitIdle());
    pool.Clear();
    CHECK(frames.WaitIdle());

    CHECK(counters.errors == 0u);
    CHECK(counters.warnings == 0u);
}
