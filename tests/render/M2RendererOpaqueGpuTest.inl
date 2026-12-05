// Part of M2RendererGpuTest.cpp: opaque and alpha-keyed models drawn with their stencil, and the frustum
// cull, read back from the GPU.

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
