// Part of M2StateSyncGpuTest.cpp: the steady-rate M2AN clock advancing linearly and freezing at once on pause.

TEST_CASE("M2Renderer GPU steady-rate M2AN linear clock advancement and immediate pause freeze") {
    // Verify protocol round-trip of kNativeM2AnimSteadyRate.
    {
        NativeM2AnimRecord rec{};
        rec.slotId   = 3u;
        rec.seqIndex = 1u;
        rec.timeMs   = 120u;
        rec.flags    = kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate;
        Writer w;
        WriteNativeM2Anim(w, &rec, 1u);
        ChunkHeader ch{};
        std::memcpy(&ch, w.Bytes().data(), sizeof(ch));
        const NativeM2AnimRecord* outRecs = nullptr;
        uint32_t                  outCnt  = 0u;
        const char*               why     = nullptr;
        REQUIRE(DecodeNativeM2Anim(w.Bytes().data() + sizeof(ch), ch.size, outRecs, outCnt, why));
        REQUIRE(outCnt == 1u);
        CHECK(outRecs[0].flags == (kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate));
    }

    // Verify EffectiveAnimTimeMs helper directly.
    {
        M2InstanceAnimState st{};
        st.timeMs           = 200u;
        st.baseSceneTimeMs  = 1000u;
        st.useCustomTime    = true;
        st.steadyRate       = true;
        st.hasBaseSceneTime = true;
        CHECK(EffectiveAnimTimeMs(st, 1000u) == 200u);
        CHECK(EffectiveAnimTimeMs(st, 1350u) == 550u);
        st.steadyRate = false;
        CHECK(EffectiveAnimTimeMs(st, 1350u) == 200u);
    }

    SyncLogCounters logs;
    const Logger    log(SyncLogPrint, &logs);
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

    auto bindRes   = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    // Build an inline 1-bone M2 whose Seq 0 translates linearly from x=-1.2 (t=0) to x=+1.2 (t=1000 ms).
    const std::string texPath  = "textures\\steady_red.blp";
    const std::string m2Path   = "world\\steady_quad.m2";
    const std::string skinPath = "world\\steady_quad00.skin";

    BinWriter md20;
    md20.Reserve(0x138u);
    md20.PutAt<uint32_t>(0x00u, kTagMD20);
    md20.PutAt<uint32_t>(0x04u, 264u);
    md20.PutAt<uint32_t>(0x44u, 1u);
    md20.PutAt<float>(0xA0u, -2.5f); md20.PutAt<float>(0xA4u, -2.0f); md20.PutAt<float>(0xA8u, -1.0f);
    md20.PutAt<float>(0xACu,  2.5f); md20.PutAt<float>(0xB0u,  2.0f); md20.PutAt<float>(0xB4u,  1.0f);
    md20.PutAt<float>(0xB8u,  3.5f);

    const size_t sOff = md20.Reserve(0x40u);
    md20.PutAt<uint16_t>(sOff + 0x00u, 0u);
    md20.PutAt<uint32_t>(sOff + 0x04u, 1000u);
    md20.PutAt<uint32_t>(sOff + 0x0Cu, M2SequenceFlags::InlineData);
    md20.PutAt<uint16_t>(sOff + 0x3Cu, 0xFFFFu);
    md20.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(sOff));

    const size_t bOff = md20.Reserve(0x58u);
    md20.PutAt<int32_t>(bOff + 0x00u, -1);
    md20.PutAt<uint32_t>(bOff + 0x04u, M2BoneFlags::Transformed);
    md20.PutAt<int16_t>(bOff + 0x08u, -1);
    md20.PutAt<uint16_t>(bOff + 0x10u, 1u); // Linear translation
    md20.PutAt<int16_t>(bOff + 0x12u, -1);
    md20.PutAt<int16_t>(bOff + 0x26u, -1);
    md20.PutAt<int16_t>(bOff + 0x3Au, -1);
    const uint32_t times[2] = { 0u, 1000u };
    const M2Vec3   vals[2]  = { { -1.2f, 0.0f, 0.0f }, { 1.2f, 0.0f, 0.0f } };
    const size_t   tData    = md20.AppendBytes(times, sizeof(times));
    const size_t   vData    = md20.AppendBytes(vals, sizeof(vals));
    const size_t   tArr     = md20.Reserve(8u);
    md20.PatchArray(tArr, 2u, static_cast<uint32_t>(tData));
    const size_t   vArr     = md20.Reserve(8u);
    md20.PatchArray(vArr, 2u, static_cast<uint32_t>(vData));
    md20.PatchArray(bOff + 0x14u, 1u, static_cast<uint32_t>(tArr));
    md20.PatchArray(bOff + 0x1Cu, 1u, static_cast<uint32_t>(vArr));
    md20.PatchArray(0x2Cu, 1u, static_cast<uint32_t>(bOff));

    M2Vertex verts[4] = {};
    const float q[4][2] = { { -0.35f, -0.35f }, { 0.35f, -0.35f }, { 0.35f, 0.35f }, { -0.35f, 0.35f } };
    for (int i = 0; i < 4; ++i) {
        verts[i].pos[0]         = q[i][0];
        verts[i].pos[1]         = q[i][1];
        verts[i].boneWeights[0] = 255u;
        verts[i].boneIndices[0] = 0u;
        verts[i].normal[2]      = 1.0f;
        verts[i].uv0[0]         = 0.5f;
        verts[i].uv0[1]         = 0.5f;
    }
    const size_t vOff = md20.AppendBytes(verts, sizeof(verts));
    md20.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

    const size_t matOff = md20.Reserve(4u);
    md20.PutAt<uint16_t>(matOff, 0x05u);
    md20.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

    const size_t fnOff  = md20.AppendBytes(texPath.c_str(), texPath.size() + 1u);
    md20.Align(4u);
    const size_t texOff = md20.Reserve(0x10u);
    md20.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texPath.size() + 1u), static_cast<uint32_t>(fnOff));
    md20.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

    const uint16_t lut0  = 0u;
    const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
    md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
    const int16_t  tu0   = 0;
    const size_t   tuOff = md20.AppendBytes(&tu0, 2u);
    md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path(texPath)]  = MakeSolidBlp2(255u, 40u, 40u);
    vfs[NormalizeM2Path(m2Path)]   = md20.buf;
    vfs[NormalizeM2Path(skinPath)] = BuildSingleQuadSkin();

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads = 1u;
    cacheDesc.readFile      = [&vfs](const std::string& path, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(path));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };
    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    const uint64_t modelKey = cache.RequestModel({ 0u, m2Path, { skinPath }, {}, {} });

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 1u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    M2Renderer renderer(device, allocator, bindless, cache, &frames);
    const float ident[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    NativeM2InstanceRecord inst{};
    inst.slotId   = 0u;
    inst.flags    = kNativeM2InstActive;
    inst.modelKey = modelKey;
    PackNativeM2Matrix(ident, inst);
    renderer.UpsertInstances({ &inst, 1u });

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc cDesc;
    cDesc.width  = kW;
    cDesc.height = kH;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2-steady-color";
    auto cImgRes = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cImgRes));
    rhi::Image cImg = cImgRes.Value();

    VkImageView           cView = VK_NULL_HANDLE;
    VkImageViewCreateInfo cvCi  = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    cvCi.image                  = cImg.handle;
    cvCi.viewType               = VK_IMAGE_VIEW_TYPE_2D;
    cvCi.format                 = cDesc.format;
    cvCi.subresourceRange       = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    REQUIRE(vk.vkCreateImageView(device.Handle(), &cvCi, nullptr, &cView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use   = rhi::MemoryUse::GpuToCpu;
    rbDesc.name  = "m2-steady-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    auto renderAt = [&](uint32_t animTimeMs, uint64_t frameSerial, bool doUpload, std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 1u);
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
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.animTimeMs    = animTimeMs;
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { 1ull };
        (void)renderer.DrawOpaque(cmd, slot->index, ctx, bits);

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
    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u];
    };

    // Send a SINGLE steady-rate M2AN at timeMs=0; host anchors baseSceneTimeMs on Frame 1 (1000 ms).
    NativeM2AnimRecord steady{};
    steady.slotId   = 0u;
    steady.seqIndex = 0u;
    steady.timeMs   = 0u;
    steady.flags    = kNativeM2AnimUseCustomTime | kNativeM2AnimSteadyRate;
    renderer.UpsertAnimStates({ &steady, 1u });

    std::vector<uint8_t> px;
    // Frame 1 (scene=1000 ms): t=0 -> x=-1.2 -> px 12.
    renderAt(1000u, 1u, true, px);
    CHECK(redAt(px, 12u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Frame 2 (scene=1500 ms, NO new M2AN): t=500 ms -> x=0.0 -> px 32.
    renderAt(1500u, 2u, false, px);
    CHECK(redAt(px, 32u, 32u) > 150u);
    CHECK(redAt(px, 12u, 32u) == 0u);

    // Frame 3 (scene=2000 ms, NO new M2AN): t=1000 ms -> x=+1.2 -> px 51.
    renderAt(2000u, 3u, false, px);
    CHECK(redAt(px, 51u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Frame 4: pause at t=500 ms (non-steady M2AN) and advance scene to 2800 ms -> stays frozen at px 32.
    NativeM2AnimRecord frozen{};
    frozen.slotId   = 0u;
    frozen.seqIndex = 0u;
    frozen.timeMs   = 500u;
    frozen.flags    = kNativeM2AnimUseCustomTime;
    renderer.UpsertAnimStates({ &frozen, 1u });
    renderAt(2800u, 4u, false, px);
    CHECK(redAt(px, 32u, 32u) > 150u);
    CHECK(redAt(px, 51u, 32u) == 0u);

    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(cImg);

    CHECK(logs.errors == 0u);
    CHECK(logs.warnings == 0u);
}
