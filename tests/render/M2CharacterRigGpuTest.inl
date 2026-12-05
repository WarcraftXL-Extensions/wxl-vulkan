// Part of M2CharacterGpuTest.cpp: bones of a followed collection matched by CRC, the face bones override,
// and PFDC physics.

namespace {

    /// Builds a 2-bone skinned MD21 model with configurable bone CRCs, physics flag, and optional PFDC chunk.
    std::vector<uint8_t> BuildRiggedQuadMd21(const std::string& texFile,
                                             uint8_t skinnedBoneIndex,
                                             uint32_t bone0Crc,
                                             uint32_t bone1Crc,
                                             bool bone1Physics,
                                             float bone0PivotY,
                                             float bone1PivotY,
                                             float quadCenterY,
                                             bool attachPfdc) {
        BinWriter md20;
        md20.Reserve(0x138u);
        md20.PutAt<uint32_t>(0x00u, kTagMD20);
        md20.PutAt<uint32_t>(0x04u, 272u);
        md20.PutAt<uint32_t>(0x44u, 1u);
        md20.PutAt<float>(0xA0u, -3.0f); md20.PutAt<float>(0xA4u, -3.0f); md20.PutAt<float>(0xA8u, -3.0f);
        md20.PutAt<float>(0xACu,  3.0f); md20.PutAt<float>(0xB0u,  3.0f); md20.PutAt<float>(0xB4u,  3.0f);
        md20.PutAt<float>(0xB8u,  5.0f);

        // 1 sequence (inline, duration 1000 ms)
        const size_t seqOff = md20.Reserve(0x40u);
        md20.PutAt<uint32_t>(seqOff + 0x04u, 1000u);
        md20.PutAt<uint32_t>(seqOff + 0x0Cu, M2SequenceFlags::InlineData);
        md20.PutAt<uint16_t>(seqOff + 0x3Cu, 0xFFFFu);
        md20.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(seqOff));

        // 2 bones (0x58 bytes each): bone 0 root, bone 1 child of 0.
        const size_t boneOff = md20.Reserve(2u * 0x58u);
        // Bone 0
        md20.PutAt<int32_t>(boneOff + 0x00u, -1);
        md20.PutAt<uint32_t>(boneOff + 0x04u, M2BoneFlags::Transformed);
        md20.PutAt<int16_t>(boneOff + 0x08u, -1);
        md20.PutAt<uint32_t>(boneOff + 0x0Cu, bone0Crc);
        md20.PutAt<int16_t>(boneOff + 0x12u, -1);
        md20.PutAt<int16_t>(boneOff + 0x26u, -1);
        md20.PutAt<int16_t>(boneOff + 0x3Au, -1);
        md20.PutAt<float>(boneOff + 0x50u, bone0PivotY);

        // Bone 1 (0x400 = M2BoneFlag::Physics)
        const size_t b1 = boneOff + 0x58u;
        md20.PutAt<int32_t>(b1 + 0x00u, -1);
        md20.PutAt<uint32_t>(b1 + 0x04u, M2BoneFlags::Transformed | (bone1Physics ? 0x400u : 0u));
        md20.PutAt<int16_t>(b1 + 0x08u, 0);
        md20.PutAt<uint32_t>(b1 + 0x0Cu, bone1Crc);
        md20.PutAt<int16_t>(b1 + 0x12u, -1);
        md20.PutAt<int16_t>(b1 + 0x26u, -1);
        md20.PutAt<int16_t>(b1 + 0x3Au, -1);
        md20.PutAt<float>(b1 + 0x50u, bone1PivotY);
        md20.PatchArray(0x2Cu, 2u, static_cast<uint32_t>(boneOff));

        // 4 vertices skinned to skinnedBoneIndex
        M2Vertex verts[4] = {};
        const float q[4][2] = { { -0.28f, -0.28f }, { 0.28f, -0.28f }, { 0.28f, 0.28f }, { -0.28f, 0.28f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0]         = q[i][0];
            verts[i].pos[1]         = q[i][1] + quadCenterY;
            verts[i].boneWeights[0] = 255u;
            verts[i].boneIndices[0] = skinnedBoneIndex;
            verts[i].normal[2]      = 1.0f;
            verts[i].uv0[0]         = 0.5f;
            verts[i].uv0[1]         = 0.5f;
        }
        md20.Align(4u);
        const size_t vOff = md20.AppendBytes(verts, sizeof(verts));
        md20.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        const size_t matOff = md20.Reserve(4u);
        md20.PutAt<uint16_t>(matOff + 0x00u, 0x05u);
        md20.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        const size_t fnOff = md20.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        md20.Align(4u);
        const size_t texOff = md20.Reserve(0x10u);
        md20.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(fnOff));
        md20.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0  = 0u;
        const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
        md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = md20.AppendBytes(&tu0, 2u);
        md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        BinWriter file;
        file.AppendChunk(kTagMD21, md20.buf);

        if (attachPfdc) {
            BinWriter pfdc;
            auto pushSub = [&](const char tag[4], const void* payload, uint32_t sz) {
                pfdc.AppendBytes(tag, 4u);
                pfdc.Append<uint32_t>(sz);
                if (sz > 0u) pfdc.AppendBytes(payload, sz);
            };
            const uint32_t ver = 1u;
            pushSub("SYHP", &ver, 4u);
            uint8_t        body[28] = {};
            const uint16_t bIdx     = 1u;
            const float    mass     = 1.5f;
            const float    drag     = 0.05f;
            std::memcpy(body + 2u, &bIdx, 2u);
            std::memcpy(body + 16u, &mass, 4u);
            std::memcpy(body + 20u, &drag, 4u);
            pushSub("4YDB", body, sizeof(body));
            uint16_t join[4] = { 0u, 0u, 0u, 0u };
            pushSub("NIOJ", join, sizeof(join));
            uint8_t     shj[28] = {};
            const float coneRad = 1.0f;
            std::memcpy(shj + 24u, &coneRad, 4u);
            pushSub("2JHS", shj, sizeof(shj));
            file.AppendChunk(kTagPFDC, pfdc.buf);
        }

        return file.buf;
    }

} // namespace

TEST_CASE("M2Renderer GPU Follow collection bone CRC matching, FaceBones override, and PFDC physics") {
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

    // Parent model: bone 0 (CRC 0xAAA1, root), bone 1 (CRC 0xBBB2, chest).
    // Follow child model: bone 0 (CRC 0xBBB2, matches parent bone 1!), bone 1 (PFDC pendulum hanging below bone 0).
    // Child quad is skinned to child bone 1 (at y=-0.6 below pivot y=0.0).
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Armor.blp")]     = MakeSolidBlp2(240u, 200u, 40u);
    vfs[NormalizeM2Path("Character\\Parent.m2")]     = BuildRiggedQuadMd21(
        "Textures\\Armor.blp", 0u, 0xAAA1u, 0xBBB2u, false, 0.5f, 0.0f, 1.5f, false);
    vfs[NormalizeM2Path("Character\\Parent00.skin")] = BuildSingleQuadSkin();
    vfs[NormalizeM2Path("Character\\FollowCape.m2")] = BuildRiggedQuadMd21(
        "Textures\\Armor.blp", 1u, 0xBBB2u, 0xCCC3u, true, 0.0f, -0.5f, -1.2f, true);
    vfs[NormalizeM2Path("Character\\FollowCape00.skin")] = BuildSingleQuadSkin();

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

    const uint64_t parentKey = cache.RequestModel({ 0u, "Character\\Parent.m2", {}, {}, {} });
    const uint64_t followKey = cache.RequestModel({ 0u, "Character\\FollowCape.m2", {}, {}, {} });
    const auto     dl        = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 2u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 2u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2follow-color";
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
    rbDesc.name  = "m2follow-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    float idMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = parentKey;
    PackNativeM2Matrix(idMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = followKey;
    PackNativeM2Matrix(idMat, insts[1]);
    renderer.UpsertInstances(insts);

    // Bind slot 1 as a Follow collection of parent slot 0.
    NativeM2SplitAnimRecord followRec{};
    followRec.slotId           = 1u;
    followRec.flags            = kNativeM2SplitFollowParent;
    followRec.followParentSlot = 0u;
    renderer.UpsertSplitAnims({ &followRec, 1u });

    // Apply a FaceBones/procedural override shifting parent bone 1 (CRC 0xBBB2) by +1.0 in X.
    NativeM2BoneOverrideEntry faceOv{};
    faceOv.boneIndex       = 1u;
    faceOv.flags           = 0u;
    const float shiftX[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 1.0f,0,0,1 };
    PackNativeM2BoneMatrix(shiftX, faceOv);
    renderer.UpsertBoneOverrides(0u, { &faceOv, 1u });

    auto renderFrame = [&](uint64_t frameSerial, uint32_t animTimeMs, bool doUpload, float windStrength,
                           std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 2u);
            const GpuM2Model* followModel = cache.Get(followKey);
            REQUIRE(followModel != nullptr);
            CHECK(followModel->physicsRig.valid);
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
        ctx.windDir[0]    = 1.0f;
        ctx.windStrength  = windStrength;
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { 0x3ull };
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

    // Frame 1 (zero wind): Follow cape inherits parent bone 1's +1.0 X FaceBones shift -> centered at x=+1.0 (px 48), y=-1.2 (px 51).
    std::vector<uint8_t> px0;
    renderFrame(1u, 1000u, true, 0.0f, px0);
    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u];
    };
    CHECK(redAt(px0, 48u, 51u) > 150u); // shifted to x=+1.0 via Follow CRC match + parent FaceBones override!
    CHECK(redAt(px0, 32u, 51u) == 0u);  // origin x=0.0 is empty!

    // Step 25 frames with strong +X wind: PFDC pendulum deflects child cape centroid further right in +X.
    auto computeCentroidX = [&](const std::vector<uint8_t>& bgra) -> float {
        double sumX = 0.0;
        double cnt  = 0.0;
        for (uint32_t y = 26u; y < kH; ++y) {
            for (uint32_t x = 0u; x < kW; ++x) {
                if (redAt(bgra, x, y) > 100u) {
                    sumX += static_cast<double>(x);
                    cnt += 1.0;
                }
            }
        }
        return (cnt > 0.0) ? static_cast<float>(sumX / cnt) : 0.0f;
    };

    const float restCentroidX = computeCentroidX(px0);
    std::vector<uint8_t> pxWind;
    for (uint32_t f = 2u; f <= 26u; ++f) {
        renderFrame(f, 1000u + (f - 1u) * 16u, false, 4.0f, pxWind);
    }
    const float windCentroidX = computeCentroidX(pxWind);
    CHECK(windCentroidX > restCentroidX + 1.0f);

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
