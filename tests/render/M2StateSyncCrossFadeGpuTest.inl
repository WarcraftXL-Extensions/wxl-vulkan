// Part of M2StateSyncGpuTest.cpp: per-instance submesh visibility masks and the cross-fade of sequences
// streamed from external .skel and .anim files.

namespace {

    /// Builds a 2-submesh MD20 model: submesh 0 quad on left (x in [-1.4, -0.4]), submesh 1 quad on right (x in [+0.4, +1.4]).
    std::vector<uint8_t> BuildTwoSubmeshM2(const std::string& texFile) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u);
        w.PutAt<float>(0xA0u, -2.0f); w.PutAt<float>(0xA4u, -1.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  2.0f); w.PutAt<float>(0xB0u,  1.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  2.5f);

        M2Vertex verts[8] = {};
        const float leftPos[4][2]  = { { -1.4f, -0.4f }, { -0.4f, -0.4f }, { -0.4f, 0.4f }, { -1.4f, 0.4f } };
        const float rightPos[4][2] = { {  0.4f, -0.4f }, {  1.4f, -0.4f }, {  1.4f, 0.4f }, {  0.4f, 0.4f } };
        for (int i = 0; i < 4; ++i) {
            verts[i].pos[0] = leftPos[i][0]; verts[i].pos[1] = leftPos[i][1]; verts[i].normal[2] = 1.0f;
            verts[i].uv0[0] = 0.5f; verts[i].uv0[1] = 0.5f;
            verts[4 + i].pos[0] = rightPos[i][0]; verts[4 + i].pos[1] = rightPos[i][1]; verts[4 + i].normal[2] = 1.0f;
            verts[4 + i].uv0[0] = 0.5f; verts[4 + i].uv0[1] = 0.5f;
        }
        w.Align(4u);
        const size_t vOff = w.AppendBytes(verts, sizeof(verts));
        w.PatchArray(0x3Cu, 8u, static_cast<uint32_t>(vOff));

        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0x00u, 0x05u); // Unlit | TwoSided
        w.PutAt<uint16_t>(matOff + 0x02u, 0u);    // Opaque
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        const size_t fnOff  = w.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        w.Align(4u);
        const size_t texOff = w.Reserve(0x10u);
        w.PatchArray(texOff + 0x08u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(fnOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        const uint16_t lut0 = 0u;
        const size_t   tlOff = w.AppendBytes(&lut0, 2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = w.AppendBytes(&tu0, 2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));
        return w.buf;
    }

    std::vector<uint8_t> BuildTwoSubmeshSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const uint16_t vLut[8]  = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
        const uint16_t tris[12] = { 0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u, 4u, 6u, 7u };
        const size_t   vOff = w.AppendBytes(vLut, sizeof(vLut));
        w.PatchArray(0x04u, 8u, static_cast<uint32_t>(vOff));
        const size_t iOff = w.AppendBytes(tris, sizeof(tris));
        w.PatchArray(0x0Cu, 12u, static_cast<uint32_t>(iOff));
        const size_t bOff = w.Reserve(8u * 4u);
        w.PatchArray(0x14u, 8u, static_cast<uint32_t>(bOff));
        w.Align(4u);

        const size_t smOff = w.Reserve(2u * 0x30u);
        w.PutAt<uint16_t>(smOff + 0x00u, 0u);  w.PutAt<uint16_t>(smOff + 0x04u, 0u); w.PutAt<uint16_t>(smOff + 0x06u, 4u);
        w.PutAt<uint16_t>(smOff + 0x08u, 0u);  w.PutAt<uint16_t>(smOff + 0x0Au, 6u);
        const size_t sm1 = smOff + 0x30u;
        w.PutAt<uint16_t>(sm1 + 0x00u, 101u);  w.PutAt<uint16_t>(sm1 + 0x04u, 4u);   w.PutAt<uint16_t>(sm1 + 0x06u, 4u);
        w.PutAt<uint16_t>(sm1 + 0x08u, 6u);    w.PutAt<uint16_t>(sm1 + 0x0Au, 6u);
        w.PatchArray(0x1Cu, 2u, static_cast<uint32_t>(smOff));

        const size_t btOff = w.Reserve(2u * 0x18u);
        w.PutAt<uint16_t>(btOff + 0x04u, 0u); w.PutAt<uint16_t>(btOff + 0x08u, 0xFFFFu); w.PutAt<uint16_t>(btOff + 0x0Eu, 1u);
        const size_t bt1 = btOff + 0x18u;
        w.PutAt<uint16_t>(bt1 + 0x04u, 1u);   w.PutAt<uint16_t>(bt1 + 0x08u, 0xFFFFu);   w.PutAt<uint16_t>(bt1 + 0x0Eu, 1u);
        w.PatchArray(0x24u, 2u, static_cast<uint32_t>(btOff));
        return w.buf;
    }

    /// Builds an MD21 quad referencing an external skeleton via SKID (zero inline bones in the MD21 payload).
    std::vector<uint8_t> BuildMd21SkidQuad(const std::string& texFile, uint32_t skelFdid) {
        BinWriter md20;
        md20.Reserve(0x138u);
        md20.PutAt<uint32_t>(0x00u, kTagMD20);
        md20.PutAt<uint32_t>(0x04u, 272u);
        md20.PutAt<uint32_t>(0x44u, 1u);
        md20.PutAt<float>(0xA0u, -2.5f); md20.PutAt<float>(0xA4u, -2.0f); md20.PutAt<float>(0xA8u, -1.0f);
        md20.PutAt<float>(0xACu,  2.5f); md20.PutAt<float>(0xB0u,  2.0f); md20.PutAt<float>(0xB4u,  1.0f);
        md20.PutAt<float>(0xB8u,  3.5f);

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

        const uint16_t lut0 = 0u;
        const size_t   tlOff = md20.AppendBytes(&lut0, 2u);
        md20.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        const int16_t tu0   = 0;
        const size_t  tuOff = md20.AppendBytes(&tu0, 2u);
        md20.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        BinWriter file;
        file.AppendChunk(kTagMD21, md20.buf);
        BinWriter skid;
        skid.Append<uint32_t>(skelFdid);
        file.AppendChunk(kTagSKID, skid.buf);
        return file.buf;
    }

    /// Builds a child .skel with SKPD pointing to parentSkelFdid (0 inline bones -> inherits parent).
    std::vector<uint8_t> BuildChildSkel(uint32_t parentSkelFdid) {
        BinWriter file;
        {
            BinWriter c;
            c.Reserve(16u);
            const char* name = "ChildSkel";
            const size_t off = c.AppendBytes(name, std::strlen(name) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(name) + 1u), static_cast<uint32_t>(off));
            file.AppendChunk(kTagSKL1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(16u);
            c.PutAt<uint32_t>(8u, parentSkelFdid);
            file.AppendChunk(kTagSKPD, c.buf);
        }
        return file.buf;
    }

    /// Builds a parent .skel with 1 bone and 2 sequences:
    ///   Seq 0 (inline, id=0, var=0): translates (0, 0, 0)
    ///   Seq 1 (external AFID, id=4, var=0): translates (+1.2, 0, 0) via external chunked AFSB .anim
    std::vector<uint8_t> BuildParentSkelAndExternalAnim(uint32_t animFdid, std::vector<uint8_t>& outAnimBytes) {
        // Build chunked AFSB .anim payload: times[2]={0, 1000} at offset 0, vals[2]={(+1.2,0,0), (+1.2,0,0)} at offset 8.
        BinWriter afsb;
        const uint32_t extTimes[2] = { 0u, 1000u };
        const M2Vec3   extVals[2]  = { { 1.2f, 0.0f, 0.0f }, { 1.2f, 0.0f, 0.0f } };
        const uint32_t extTimeOff  = static_cast<uint32_t>(afsb.AppendBytes(extTimes, sizeof(extTimes)));
        const uint32_t extValOff   = static_cast<uint32_t>(afsb.AppendBytes(extVals, sizeof(extVals)));
        BinWriter animFile;
        animFile.AppendChunk(kTagAFSB, afsb.buf);
        outAnimBytes = std::move(animFile.buf);

        BinWriter file;
        {
            BinWriter c;
            c.Reserve(16u);
            const char* name = "ParentSkel";
            const size_t off = c.AppendBytes(name, std::strlen(name) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(name) + 1u), static_cast<uint32_t>(off));
            file.AppendChunk(kTagSKL1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(32u);
            const size_t sOff = c.Reserve(2u * 0x40u);
            // Seq 0: Stand (inline)
            c.PutAt<uint16_t>(sOff + 0x00u, 0u);
            c.PutAt<uint32_t>(sOff + 0x04u, 1000u);
            c.PutAt<uint32_t>(sOff + 0x0Cu, M2SequenceFlags::InlineData);
            c.PutAt<uint16_t>(sOff + 0x3Cu, 0xFFFFu);
            // Seq 1: Walk (external .anim, InlineData cleared)
            const size_t s1 = sOff + 0x40u;
            c.PutAt<uint16_t>(s1 + 0x00u, 4u);
            c.PutAt<uint16_t>(s1 + 0x02u, 0u);
            c.PutAt<uint32_t>(s1 + 0x04u, 1000u);
            c.PutAt<uint32_t>(s1 + 0x0Cu, 0u);
            c.PutAt<uint16_t>(s1 + 0x3Cu, 0xFFFFu);
            c.PatchArray(8u, 2u, static_cast<uint32_t>(sOff));
            file.AppendChunk(kTagSKS1, c.buf);
        }
        {
            BinWriter c;
            c.Reserve(16u);
            const size_t bOff = c.Reserve(0x58u);
            c.PutAt<int32_t>(bOff + 0x00u, -1);
            c.PutAt<uint32_t>(bOff + 0x04u, M2BoneFlags::Transformed);
            c.PutAt<int16_t>(bOff + 0x08u, -1);
            c.PutAt<uint32_t>(bOff + 0x0Cu, 0x11223344u);
            c.PutAt<uint16_t>(bOff + 0x10u, 1u); // Linear translation
            c.PutAt<int16_t>(bOff + 0x12u, -1);
            c.PutAt<int16_t>(bOff + 0x26u, -1);
            c.PutAt<int16_t>(bOff + 0x3Au, -1);

            const uint32_t t0[1] = { 0u };
            const M2Vec3   v0[1] = { { 0.0f, 0.0f, 0.0f } };
            const size_t   t0Off = c.AppendBytes(t0, sizeof(t0));
            const size_t   v0Off = c.AppendBytes(v0, sizeof(v0));

            c.Align(4u);
            const size_t tArr = c.Reserve(16u);
            c.PatchArray(tArr + 0u, 1u, static_cast<uint32_t>(t0Off));
            c.PatchArray(tArr + 8u, 2u, extTimeOff);
            const size_t vArr = c.Reserve(16u);
            c.PatchArray(vArr + 0u, 1u, static_cast<uint32_t>(v0Off));
            c.PatchArray(vArr + 8u, 2u, extValOff);

            c.PatchArray(bOff + 0x14u, 2u, static_cast<uint32_t>(tArr));
            c.PatchArray(bOff + 0x1Cu, 2u, static_cast<uint32_t>(vArr));
            c.PatchArray(0u, 1u, static_cast<uint32_t>(bOff));
            file.AppendChunk(kTagSKB1, c.buf);
        }
        {
            BinWriter c;
            c.Append<uint16_t>(4u);
            c.Append<uint16_t>(0u);
            c.Append<uint32_t>(animFdid);
            file.AppendChunk(kTagAFID, c.buf);
        }
        return file.buf;
    }

} // namespace

TEST_CASE("M2Renderer GPU per-instance submesh visibility masks and async skel/anim cross-fade") {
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

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    std::vector<uint8_t> extAnimBytes;
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\Bright.blp")]     = MakeSolidBlp2(240u, 80u, 40u);
    vfs[NormalizeM2Path("World\\TwoSub.m2")]         = BuildTwoSubmeshM2("Textures\\Bright.blp");
    vfs[NormalizeM2Path("World\\TwoSub00.skin")]     = BuildTwoSubmeshSkin();
    vfs[NormalizeM2Path("Creature\\ExtUnit.m2")]     = BuildMd21SkidQuad("Textures\\Bright.blp", 9001u);
    vfs[NormalizeM2Path("Creature\\ExtUnit00.skin")] = BuildSingleQuadSkin();
    vfs[NormalizeM2Path("fdid\\9001.skel")]          = BuildChildSkel(9002u);
    vfs[NormalizeM2Path("fdid\\9002.skel")]          = BuildParentSkelAndExternalAnim(9100u, extAnimBytes);
    vfs[NormalizeM2Path("fdid\\9100.anim")]          = extAnimBytes;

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

    const uint64_t twoSubKey = cache.RequestModel({ 0u, "World\\TwoSub.m2", {}, {}, {} });
    const uint64_t extKey    = cache.RequestModel({ 0u, "Creature\\ExtUnit.m2", {}, {}, {} });

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 2u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 2u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc     cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2sync-color";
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
    rbDesc.name  = "m2sync-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    float idMat[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1 };
    NativeM2InstanceRecord insts[2] = {};
    insts[0].slotId = 0u; insts[0].flags = kNativeM2InstActive; insts[0].modelKey = twoSubKey;
    PackNativeM2Matrix(idMat, insts[0]);
    insts[1].slotId = 1u; insts[1].flags = kNativeM2InstActive; insts[1].modelKey = extKey;
    PackNativeM2Matrix(idMat, insts[1]);
    renderer.UpsertInstances(insts);

    auto renderPass = [&](uint64_t visBitMask, uint64_t frameSerial, bool doUpload, M2DrawStats& outStats,
                          std::vector<uint8_t>& outRgba) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;
        if (doUpload) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 2u);
            const GpuM2Model* extModel = cache.Get(extKey);
            REQUIRE(extModel != nullptr);
            CHECK(extModel->hasSkeleton);
            CHECK(extModel->isAnimated);
            CHECK(extModel->skeleton.bones.size() == 1u);
            CHECK(extModel->skeleton.sequences.size() == 2u);
            CHECK(cache.Stats().modelsWithSkel == 1u);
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
        ctx.proj[0]       = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f; // ortho [-2, +2]
        ctx.flipClipY     = true;
        ctx.frameSerial   = frameSerial;
        ctx.enableAnimLod = false;

        const uint64_t bits[1] = { visBitMask };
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

        outRgba.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outRgba.data(), rb.mapped, outRgba.size());
    };

    auto redAt = [&](const std::vector<uint8_t>& bgra, uint32_t x, uint32_t y) -> uint8_t {
        return bgra[(static_cast<size_t>(y) * kW + x) * 4u + 2u]; // BGRA -> index 2 is R
    };

    // Part A: Per-instance submesh visibility mask filtering (ortho [-2, +2] -> x=-0.9 is px 17, x=+0.9 is px 46).
    M2DrawStats          st{};
    std::vector<uint8_t> px;

    renderPass(1ull << 0u, 1u, /*doUpload=*/true, st, px);
    CHECK(st.indirectDraws == 2u);
    CHECK(redAt(px, 17u, 32u) > 150u);
    CHECK(redAt(px, 46u, 32u) > 150u);

    // Hide submesh 1 (keep only bit 0): left quad renders, right quad produces 0 pixels.
    renderer.SetInstanceSubmeshMask(0u, 0x1ull, 0ull);
    renderPass(1ull << 0u, 2u, false, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(redAt(px, 17u, 32u) > 150u);
    CHECK(redAt(px, 46u, 32u) == 0u);

    // Hide submesh 0 (keep only bit 1): left quad produces 0 pixels, right quad renders.
    renderer.SetInstanceSubmeshMask(0u, 0x2ull, 0ull);
    renderPass(1ull << 0u, 3u, false, st, px);
    CHECK(st.indirectDraws == 1u);
    CHECK(redAt(px, 17u, 32u) == 0u);
    CHECK(redAt(px, 46u, 32u) > 150u);

    // Part B: Async external .anim streaming + live sequence & cross-fade sync on slot 1 (SKID->SKPD skeleton).
    // Select external Seq 1 (translates quad center from x=0.0 -> px 32 to x=+1.2 -> px 51).
    NativeM2AnimRecord animRec{};
    animRec.slotId   = 1u;
    animRec.seqIndex = 1u;
    animRec.timeMs   = 500u;
    animRec.flags    = kNativeM2AnimUseCustomTime;
    renderer.UpsertAnimStates({ &animRec, 1u });

    // First draw triggers async .anim load (falls back cleanly to bind pose at x=0 -> px 32 without blocking).
    renderPass(1ull << 1u, 4u, false, st, px);
    CHECK(redAt(px, 32u, 32u) > 150u);

    // Wait for worker to finish parsing fdid\9100.anim.
    const auto animDl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.DrainReadyAnims() == 0u && cache.Stats().externalAnimsLoaded == 0u &&
           std::chrono::steady_clock::now() < animDl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().externalAnimsLoaded == 1u);

    // Next draw evaluates external Seq 1 -> quad shifts to x=+1.2 (px 51), center (px 32) becomes empty.
    renderPass(1ull << 1u, 5u, false, st, px);
    CHECK(redAt(px, 51u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);

    // Cross-fade 50% between Seq 1 (+1.2) and Seq 0 (0.0): smoothstep(0.5)=0.5 -> quad centers at x=+0.6 (px 41).
    animRec.prevSeqIndex = 0u;
    animRec.prevTimeMs   = 0u;
    animRec.blendWeight  = 0.5f;
    animRec.flags        = kNativeM2AnimUseCustomTime | kNativeM2AnimHasBlend;
    renderer.UpsertAnimStates({ &animRec, 1u });

    renderPass(1ull << 1u, 6u, false, st, px);
    CHECK(redAt(px, 41u, 32u) > 150u);
    CHECK(redAt(px, 32u, 32u) == 0u);
    CHECK(redAt(px, 54u, 32u) == 0u);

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
