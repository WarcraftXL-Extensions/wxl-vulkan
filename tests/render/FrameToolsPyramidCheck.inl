// SPDX-License-Identifier: GPL-3.0-or-later
// Part of FrameToolsGpuTest.cpp: the scene colour pyramid (13-tap downsample, mips 0 to 3 read back) on the GPU,
// before and after a resize of its source. The GPU case of FrameToolsGpuPassTest.inl runs it.

namespace {

    // Section 3 of the FrameTools GPU case, on the case's device, frames, tools and target pool.
    void CheckSceneColorPyramidResize(rhi::Device& device, rhi::Allocator& allocator, core::Frames& frames,
                                      FrameTools& tools, TargetPool& pool) {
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

} // namespace
