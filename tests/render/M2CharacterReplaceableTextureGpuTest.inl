// Part of M2CharacterGpuTest.cpp: per-instance replaceable textures (live texture ids and BLP files loaded
// in the background) in a single indirect draw.

namespace {

    /// Builds an MD20 quad whose sole texture is replaceable (type = 11, empty filename).
    std::vector<uint8_t> BuildReplaceableQuadM2() {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u);
        w.PutAt<float>(0xA0u, -1.0f); w.PutAt<float>(0xA4u, -1.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  1.0f); w.PutAt<float>(0xB0u,  1.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  2.0f);

        M2Vertex verts[4] = {};
        const float q[4][2] = { { -0.4f, -0.4f }, { 0.4f, -0.4f }, { 0.4f, 0.4f }, { -0.4f, 0.4f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0]    = q[i][0];
            verts[i].pos[1]    = q[i][1];
            verts[i].normal[2] = 1.0f;
            verts[i].uv0[0]    = 0.5f;
            verts[i].uv0[1]    = 0.5f;
        }
        w.Align(4u);
        const size_t vOff = w.AppendBytes(verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0x00u, 0x05u); // Unlit | TwoSided
        w.PutAt<uint16_t>(matOff + 0x02u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // M2Texture: type = 11 (creature skin 1), flags = 3 (WrapX | WrapY), empty filename.
        const size_t texOff = w.Reserve(0x10u);
        w.PutAt<uint32_t>(texOff + 0x00u, 11u);
        w.PutAt<uint32_t>(texOff + 0x04u, 3u);
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0  = 0u;
        const size_t   tlOff = w.AppendBytes(&lut0, 2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = w.AppendBytes(&tu0, 2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));
        return w.buf;
    }

} // namespace

TEST_CASE("M2Renderer GPU per-instance replaceable textures (live GX ID + async BLP) in single indirect draw") {
    CharLogCounters logs;
    const Logger    log(CharLogPrint, &logs);
    ProbeOptions    probeOpt;
    probeOpt.validation = true;

    auto contextRes = Context::Create(probeOpt, log);
    if (!contextRes) {
        MESSAGE("Vulkan 1.3 GPU unavailable: " << contextRes.Failure().what);
        return;
    }
    Context&        context   = *contextRes.Value();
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
    vfs[NormalizeM2Path("Creature\\SkinGreen.blp")]  = MakeSolidBlp2(20u, 230u, 30u);
    vfs[NormalizeM2Path("Creature\\ReplQuad.m2")]     = BuildReplaceableQuadM2();
    vfs[NormalizeM2Path("Creature\\ReplQuad00.skin")] = BuildSingleQuadSkin();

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

    const uint64_t modelKey = cache.RequestModel({ 0u, "Creature\\ReplQuad.m2", {}, {}, {} });
    const auto     dl       = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 1u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 1u);

    // Create two synthetic live GX textures (solid blue and solid red) registered in Bindless.
    auto makeSolidLiveTex = [&](float r, float g, float b, rhi::Image& outImg, VkImageView& outView, uint32_t& outSlot) {
        rhi::ImageDesc d;
        d.format = VK_FORMAT_R8G8B8A8_UNORM;
        d.width  = 4u;
        d.height = 4u;
        d.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        d.name   = "live-gx-tex";
        auto res = allocator.CreateImage(d);
        REQUIRE(static_cast<bool>(res));
        outImg = res.Value();

        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = outImg.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = d.format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        REQUIRE(vk.vkCreateImageView(device.Handle(), &iv, nullptr, &outView) == VK_SUCCESS);

        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        BarrierImg(vk, slot->commands, outImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue       cv    = { { r, g, b, 1.0f } };
        const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vk.vkCmdClearColorImage(slot->commands, outImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &range);
        BarrierImg(vk, slot->commands, outImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        outSlot = bindless.AddImage(outView);
        REQUIRE(outSlot != core::kNoSlot);
    };

    rhi::Image  blueImg{}, redImg{};
    VkImageView blueView = VK_NULL_HANDLE, redView = VK_NULL_HANDLE;
    uint32_t    blueSlot = core::kNoSlot, redSlot = core::kNoSlot;
    makeSolidLiveTex(0.05f, 0.10f, 0.95f, blueImg, blueView, blueSlot);
    makeSolidLiveTex(0.95f, 0.08f, 0.08f, redImg, redView, redSlot);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2char-color";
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
    rbDesc.name  = "m2char-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    // Two instances of the SAME model side-by-side: slot 0 at x=-0.9 (px 17), slot 1 at x=+0.9 (px 46).
    float leftMat[16]  = { 1,0,0,0, 0,1,0,0, 0,0,1,0, -0.9f,0,2,1 };
    float rightMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0,  0.9f,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = modelKey;
    PackNativeM2Matrix(leftMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = modelKey;
    PackNativeM2Matrix(rightMat, insts[1]);
    renderer.UpsertInstances(insts);

    // Slot 0 uses live GX texture ID 777; slot 1 uses async file-backed BLP Creature\SkinGreen.blp.
    renderer.SetInstanceGxTexOverride(0u, 0u, 777ull);
    renderer.SetInstanceBlpTexOverride(1u, 0u, "Creature\\SkinGreen.blp");

    // Flush once the worker finishes decoding both the model and the standalone BLP texture.
    const uint64_t greenKey = HashM2Path(NormalizeM2Path("Creature\\SkinGreen.blp"));
    uint32_t       totalModelsUploaded = 0u;
    uint32_t       totalTexUploaded    = 0u;
    const auto     blpDl               = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((totalModelsUploaded < 1u || cache.GetTextureSlot(greenKey) == core::kNoSlot) &&
           std::chrono::steady_clock::now() < blpDl) {
        core::FrameSlot* upSlot = frames.Begin();
        REQUIRE(upSlot != nullptr);
        const FlushResult fr = cache.FlushPendingUploads(upSlot->commands, *upSlot->staging, &frames);
        totalModelsUploaded += fr.modelsUploaded;
        totalTexUploaded += fr.texturesUploaded;
        REQUIRE(frames.Submit(*upSlot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        if (totalModelsUploaded < 1u || cache.GetTextureSlot(greenKey) == core::kNoSlot) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    REQUIRE(totalModelsUploaded == 1u);
    REQUIRE(totalTexUploaded >= 1u);
    REQUIRE(cache.GetTextureSlot(greenKey) != core::kNoSlot);

    uint32_t liveGxSlot = blueSlot;
    auto resolveGx = [](void* user, uint64_t gxTexId) -> uint32_t {
        if (gxTexId == 777ull) {
            return *static_cast<uint32_t*>(user);
        }
        return core::kNoSlot;
    };

    auto renderPass = [&](uint64_t frameSerial, M2DrawStats& outStats, std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;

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
        ctx.colorView          = cView;
        ctx.colorFormat        = cDesc.format;
        ctx.hasStencil         = false;
        ctx.renderArea         = { { 0, 0 }, { kW, kH } };
        ctx.viewport           = { 0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f };
        ctx.scissor            = { { 0, 0 }, { kW, kH } };
        ctx.view[0]            = ctx.view[5] = ctx.view[10] = ctx.view[15] = 1.0f;
        ctx.proj[0]            = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f;
        ctx.flipClipY          = true;
        ctx.frameSerial        = frameSerial;
        ctx.enableAnimLod      = false;
        ctx.resolveGxTexture   = resolveGx;
        ctx.resolveGxTextureUser = &liveGxSlot;

        const uint64_t bits[1] = { 0x3ull };
        outStats = renderer.DrawOpaque(cmd, slot->index, ctx, bits);

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        copy.imageExtent      = { kW, kH, 1u };
        vk.vkCmdCopyImageToBuffer(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1u, &copy);
        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        allocator.Invalidate(rb);

        outBgra.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outBgra.data(), rb.mapped, outBgra.size());
    };

    M2DrawStats          st{};
    std::vector<uint8_t> px;
    renderPass(1u, st, px);

    // Both instances batch into a single indirect draw while sampling distinct per-instance textures!
    CHECK(st.indirectDraws == 1u);
    const size_t leftIdx  = (32u * kW + 17u) * 4u;
    const size_t rightIdx = (32u * kW + 46u) * 4u;
    // Left (slot 0, live GX blue): B > 180, R < 40
    CHECK(px[leftIdx + 0u] > 180u);
    CHECK(px[leftIdx + 2u] < 40u);
    // Right (slot 1, async BLP green): G > 180, R < 40, B < 50
    CHECK(px[rightIdx + 1u] > 180u);
    CHECK(px[rightIdx + 2u] < 40u);
    CHECK(px[rightIdx + 0u] < 50u);

    // Simulate live PlayerHdSheet recomposition: swap live GX bindless slot from blue -> red with zero new M2TX chunks!
    liveGxSlot = redSlot;
    renderPass(2u, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(px[leftIdx + 2u] > 180u); // now red
    CHECK(px[leftIdx + 0u] < 40u);
    CHECK(px[rightIdx + 1u] > 180u); // still green

    bindless.RemoveImage(blueSlot, frames);
    bindless.RemoveImage(redSlot, frames);
    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    vk.vkDestroyImageView(device.Handle(), blueView, nullptr);
    vk.vkDestroyImageView(device.Handle(), redView, nullptr);
    allocator.Destroy(blueImg);
    allocator.Destroy(redImg);
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(cImg);

    CHECK(logs.errors == 0u);
    CHECK(logs.warnings == 0u);
}
