// SPDX-License-Identifier: GPL-3.0-or-later
// The HDR post-process passes added to the frame graph (PostProcess::AddPasses): the bloom prefilter, its downsample
// and upsample chain, and the tonemap into the output target.

#include "wxl/vulkan/render/frame/PostProcess.hpp"

#include <array>
#include <format>

namespace wxl::vulkan::render::frame {

    namespace {
        struct PostProcessPush {
            uint32_t srcSlot = core::kNoSlot;
            uint32_t bloomSlot = core::kNoSlot;
            uint32_t normalSlot = core::kNoSlot;
            uint32_t motionSlot = core::kNoSlot;
            uint32_t samplerSlot = core::kNoSlot;
            uint32_t tonemapOperator = 0;
            uint32_t debugView = 0;
            uint32_t frameIndex = 0;
            float invSrcSize[2] = { 1.0f, 1.0f };
            float invDstSize[2] = { 1.0f, 1.0f };
            float exposure = 1.0f;
            float bloomStrength = 0.0f;
            float bloomThreshold = 1.0f;
            float bloomKnee = 0.5f;
            float ditherStrength = 1.0f;
            float filterRadius = 1.0f;
            uint32_t linearDepthSlot = core::kNoSlot;
            uint32_t stencilSlot = core::kNoSlot;
            uint64_t autoExposureAddress = 0;
        };
        static_assert(sizeof(PostProcessPush) == 88 && sizeof(PostProcessPush) <= core::kPushBytes,
                      "PostProcessPush layout must match PostProcess.hlsl and fit within kPushBytes");

        constexpr const char* kBloomTargetNames[kMaxBloomMips] = {
            "post-bloom-mip0",
            "post-bloom-mip1",
            "post-bloom-mip2",
            "post-bloom-mip3",
            "post-bloom-mip4",
        };

        constexpr const char* kDownsamplePassNames[kMaxBloomMips] = {
            "post-bloom-prefilter",
            "post-bloom-down-1",
            "post-bloom-down-2",
            "post-bloom-down-3",
            "post-bloom-down-4",
        };

        constexpr const char* kUpsamplePassNames[kMaxBloomMips] = {
            "post-bloom-up-0",
            "post-bloom-up-1",
            "post-bloom-up-2",
            "post-bloom-up-3",
            "post-bloom-up-4",
        };

        void RecordFullscreenPass(const VolkDeviceTable& vk,
                                  VkCommandBuffer cmd,
                                  VkPipelineLayout layout,
                                  VkDescriptorSet bindlessSet,
                                  VkPipeline pipeline,
                                  const Target& dst,
                                  bool loadExisting,
                                  const PostProcessPush& push) {
            if (!pipeline || !dst.view) {
                return;
            }

            VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color.imageView = dst.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = loadExisting ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
            rendering.renderArea = { { 0, 0 }, { dst.desc.width, dst.desc.height } };
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &color;

            vk.vkCmdBeginRendering(cmd, &rendering);

            const VkViewport viewport = {
                0.0f, 0.0f,
                static_cast<float>(dst.desc.width),
                static_cast<float>(dst.desc.height),
                0.0f, 1.0f,
            };
            const VkRect2D scissor = { { 0, 0 }, { dst.desc.width, dst.desc.height } };
            vk.vkCmdSetViewport(cmd, 0, 1, &viewport);
            vk.vkCmdSetScissor(cmd, 0, 1, &scissor);

            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);
            vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vk.vkCmdDraw(cmd, 3, 1, 0, 0);

            vk.vkCmdEndRendering(cmd);
        }
    } // namespace

    Result<uint32_t> PostProcess::AddPasses(FrameGraph& graph,
                                            TargetPool& targets,
                                            TargetHandle hdrColor,
                                            TargetHandle sdrOut,
                                            const PostProcessParams& params,
                                            TargetHandle normalRoughness,
                                            TargetHandle motionVectors,
                                            TargetHandle linearDepth,
                                            TargetHandle depthStencil) {
        const Target* hdr = targets.Get(hdrColor);
        const Target* sdr = targets.Get(sdrOut);
        if (!hdr || !hdr->image.handle) {
            return Error("PostProcess::AddPasses: invalid hdrColor target");
        }
        if (!sdr || !sdr->image.handle) {
            return Error("PostProcess::AddPasses: invalid sdrOut target");
        }

        const uint32_t fullW = hdr->desc.width;
        const uint32_t fullH = hdr->desc.height;
        const uint32_t mipCount = EffectiveBloomMips(fullW, fullH, params);

        std::array<TargetHandle, kMaxBloomMips> bloomHandles = {};
        bloomHandles.fill(kInvalidTarget);

        for (uint32_t i = 0; i < mipCount; ++i) {
            const TargetDesc mipDesc = TargetDesc::BloomLevel(
                fullW, fullH, i, VK_FORMAT_R16G16B16A16_SFLOAT, kBloomTargetNames[i]);
            auto mipRes = targets.Ensure(kBloomTargetNames[i], mipDesc);
            if (!mipRes) {
                return mipRes.Failure();
            }
            bloomHandles[i] = mipRes.Value();
        }

        const VkPipeline tonemapPipe = TonemapPipelineFor(sdr->desc.format);
        if (!tonemapPipe) {
            return Error(std::format("PostProcess::AddPasses: failed to build tonemap pipeline for format {}",
                                     static_cast<int>(sdr->desc.format)));
        }

        uint32_t passesAdded = 0;
        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const uint32_t linearSampler = m_linearSampler;

        // 1. Bloom prefilter (hdrColor -> bloom[0])
        if (mipCount > 0u) {
            const TargetHandle dstHandle = bloomHandles[0];
            const VkPipeline prePipe = m_bloomPrefilterPipeline;
            graph.AddPass({
                kDownsamplePassNames[0],
                {
                    { hdrColor, ResourceUse::ReadSampledFragment },
                    { dstHandle, ResourceUse::WriteColor },
                },
                [&vk, layout, bindlessSet, prePipe, linearSampler, hdrColor, dstHandle, params](const FrameContext& fc) {
                    const Target* src = fc.targets ? fc.targets->Get(hdrColor) : nullptr;
                    const Target* dst = fc.targets ? fc.targets->Get(dstHandle) : nullptr;
                    if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                        return;
                    }
                    PostProcessPush push;
                    push.srcSlot = src->bindlessSlot;
                    push.samplerSlot = linearSampler;
                    push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                    push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                    push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                    push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                    push.bloomThreshold = params.bloomThreshold;
                    push.bloomKnee = params.bloomKnee;
                    RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, prePipe, *dst, false, push);
                },
            });
            ++passesAdded;
        }

        // 2. Bloom downsample chain (bloom[i-1] -> bloom[i])
        for (uint32_t i = 1u; i < mipCount; ++i) {
            const TargetHandle srcHandle = bloomHandles[i - 1u];
            const TargetHandle dstHandle = bloomHandles[i];
            const VkPipeline downPipe = m_bloomDownsamplePipeline;
            graph.AddPass({
                kDownsamplePassNames[i],
                {
                    { srcHandle, ResourceUse::ReadSampledFragment },
                    { dstHandle, ResourceUse::WriteColor },
                },
                [&vk, layout, bindlessSet, downPipe, linearSampler, srcHandle, dstHandle](const FrameContext& fc) {
                    const Target* src = fc.targets ? fc.targets->Get(srcHandle) : nullptr;
                    const Target* dst = fc.targets ? fc.targets->Get(dstHandle) : nullptr;
                    if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                        return;
                    }
                    PostProcessPush push;
                    push.srcSlot = src->bindlessSlot;
                    push.samplerSlot = linearSampler;
                    push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                    push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                    push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                    push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                    RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, downPipe, *dst, false, push);
                },
            });
            ++passesAdded;
        }

        // 3. Bloom additive tent upsample chain (bloom[i] -> bloom[i-1])
        for (uint32_t i = mipCount; i > 1u; --i) {
            const uint32_t srcIdx = i - 1u;
            const uint32_t dstIdx = i - 2u;
            const TargetHandle srcHandle = bloomHandles[srcIdx];
            const TargetHandle dstHandle = bloomHandles[dstIdx];
            const VkPipeline upPipe = m_bloomUpsamplePipeline;
            graph.AddPass({
                kUpsamplePassNames[srcIdx],
                {
                    { srcHandle, ResourceUse::ReadSampledFragment },
                    { dstHandle, ResourceUse::WriteColor },
                },
                [&vk, layout, bindlessSet, upPipe, linearSampler, srcHandle, dstHandle](const FrameContext& fc) {
                    const Target* src = fc.targets ? fc.targets->Get(srcHandle) : nullptr;
                    const Target* dst = fc.targets ? fc.targets->Get(dstHandle) : nullptr;
                    if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                        return;
                    }
                    PostProcessPush push;
                    push.srcSlot = src->bindlessSlot;
                    push.samplerSlot = linearSampler;
                    push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                    push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                    push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                    push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                    push.filterRadius = 1.0f;
                    RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, upPipe, *dst, true, push);
                },
            });
            ++passesAdded;
        }

        // 4. Final tonemap + bloom composite + sRGB encode + IGN dithering (hdrColor + bloom[0] -> sdrOut)
        const TargetHandle bloomFinal = mipCount > 0u ? bloomHandles[0] : kInvalidTarget;
        std::vector<PassUsage> tonemapUsages;
        tonemapUsages.reserve(7);
        tonemapUsages.push_back({ hdrColor, ResourceUse::ReadSampledFragment });
        if (bloomFinal != kInvalidTarget) {
            tonemapUsages.push_back({ bloomFinal, ResourceUse::ReadSampledFragment });
        }
        if (normalRoughness != kInvalidTarget && targets.Get(normalRoughness)) {
            tonemapUsages.push_back({ normalRoughness, ResourceUse::ReadSampledFragment });
        }
        if (motionVectors != kInvalidTarget && targets.Get(motionVectors)) {
            tonemapUsages.push_back({ motionVectors, ResourceUse::ReadSampledFragment });
        }
        if (linearDepth != kInvalidTarget && targets.Get(linearDepth)) {
            tonemapUsages.push_back({ linearDepth, ResourceUse::ReadSampledFragment });
        }
        if (depthStencil != kInvalidTarget && targets.Get(depthStencil)) {
            tonemapUsages.push_back({ depthStencil, ResourceUse::ReadSampledFragment });
        }
        tonemapUsages.push_back({ sdrOut, ResourceUse::WriteColor });

        graph.AddPass({
            "post-tonemap",
            std::move(tonemapUsages),
            [&vk, layout, bindlessSet, tonemapPipe, linearSampler, hdrColor, bloomFinal, normalRoughness,
             motionVectors, linearDepth, depthStencil, sdrOut, params](const FrameContext& fc) {
                const Target* src = fc.targets ? fc.targets->Get(hdrColor) : nullptr;
                const Target* dst = fc.targets ? fc.targets->Get(sdrOut) : nullptr;
                if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                    return;
                }
                const Target* blm = (bloomFinal != kInvalidTarget) ? fc.targets->Get(bloomFinal) : nullptr;
                const Target* nrm = (normalRoughness != kInvalidTarget) ? fc.targets->Get(normalRoughness) : nullptr;
                const Target* mot = (motionVectors != kInvalidTarget) ? fc.targets->Get(motionVectors) : nullptr;
                const Target* lin = (linearDepth != kInvalidTarget) ? fc.targets->Get(linearDepth) : nullptr;
                const Target* ds = (depthStencil != kInvalidTarget) ? fc.targets->Get(depthStencil) : nullptr;

                PostProcessPush push;
                push.srcSlot = src->bindlessSlot;
                push.bloomSlot = blm ? blm->bindlessSlot : core::kNoSlot;
                push.normalSlot = nrm ? nrm->bindlessSlot : core::kNoSlot;
                push.motionSlot = mot ? mot->bindlessSlot : core::kNoSlot;
                push.samplerSlot = linearSampler;
                push.tonemapOperator = static_cast<uint32_t>(params.tonemapOperator);
                push.debugView = params.debugView;
                push.frameIndex = static_cast<uint32_t>(fc.frameIndex);
                push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                push.exposure = params.exposure;
                push.bloomStrength = params.bloomStrength;
                push.bloomThreshold = params.bloomThreshold;
                push.bloomKnee = params.bloomKnee;
                push.ditherStrength = params.ditherStrength;
                push.filterRadius = 1.0f;
                push.linearDepthSlot = lin ? lin->bindlessSlot : core::kNoSlot;
                push.stencilSlot = ds ? ds->stencilBindlessSlot : core::kNoSlot;
                push.autoExposureAddress = params.autoExposureAddress;

                RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, tonemapPipe, *dst, false, push);
            },
        });
        ++passesAdded;

        return passesAdded;
    }

} // namespace wxl::vulkan::render::frame
