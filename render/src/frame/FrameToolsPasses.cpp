// Frame graph passes for half-resolution depth, bilateral upsample and the scene color pyramid.

#include "wxl/vulkan/render/frame/FrameTools.hpp"

#include <format>

namespace wxl::vulkan::render::frame {

    namespace {
        struct FrameToolsPush {
            uint32_t srcSlot = core::kNoSlot;
            uint32_t halfDepthSlot = core::kNoSlot;
            uint32_t fullDepthSlot = core::kNoSlot;
            uint32_t normalSlot = core::kNoSlot;
            uint32_t stencilSlot = core::kNoSlot;
            uint32_t samplerSlot = core::kNoSlot;
            uint32_t srcWidth = 1u;
            uint32_t srcHeight = 1u;
            uint32_t dstWidth = 1u;
            uint32_t dstHeight = 1u;
            uint32_t stencilMask = 0xFFu;
            uint32_t flags = 0u;
            float invSrcSize[2] = { 1.0f, 1.0f };
            float invDstSize[2] = { 1.0f, 1.0f };
            float depthWeight = 32.0f;
            float normalPower = 16.0f;
            float pad0 = 0.0f;
            float pad1 = 0.0f;
        };
        static_assert(sizeof(FrameToolsPush) == 80 && sizeof(FrameToolsPush) <= core::kPushBytes,
                      "FrameToolsPush layout must match FrameTools.hlsl and fit within kPushBytes");

        constexpr const char* kScenePyramidTargetNames[kMaxScenePyramidMips] = {
            "scene-pyramid-mip-0",
            "scene-pyramid-mip-1",
            "scene-pyramid-mip-2",
            "scene-pyramid-mip-3",
            "scene-pyramid-mip-4",
        };

        constexpr const char* kScenePyramidPassNames[kMaxScenePyramidMips] = {
            "scene-pyramid-down-0",
            "scene-pyramid-down-1",
            "scene-pyramid-down-2",
            "scene-pyramid-down-3",
            "scene-pyramid-down-4",
        };

        void RecordFullscreenPass(const VolkDeviceTable& vk,
                                  VkCommandBuffer cmd,
                                  VkPipelineLayout layout,
                                  VkDescriptorSet bindlessSet,
                                  VkPipeline pipeline,
                                  const Target& dst,
                                  bool loadExisting,
                                  const FrameToolsPush& push) {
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

        // Ensures depth/stencil targets sampled through Bindless (which registers descriptors with
        // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) are transitioned from DEPTH_STENCIL_READ_ONLY_OPTIMAL
        // to SHADER_READ_ONLY_OPTIMAL before sampling so Vulkan 1.3 validation stays strictly clean.
        void EnsureDepthSampledLayout(const VolkDeviceTable& vk, VkCommandBuffer cmd, Target* target) {
            if (!target || !target->image.handle || !target->desc.isDepth) {
                return;
            }
            if (target->state.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                return;
            }
            VkImageAspectFlags aspect = 0;
            if (FormatHasDepth(target->desc.format)) {
                aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            if (FormatHasStencil(target->desc.format)) {
                aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            if (aspect == 0) {
                aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            }

            VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.srcStageMask = target->state.stage ? target->state.stage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            barrier.srcAccessMask = target->state.access;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout = target->state.layout;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = target->image.handle;
            barrier.subresourceRange = { aspect, 0, target->desc.mips, 0, target->desc.layers };

            VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &barrier;
            vk.vkCmdPipelineBarrier2(cmd, &dep);

            target->state = {
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            };
        }
    } // namespace

    const char* ScenePyramidTargetName(uint32_t level) {
        return level < kMaxScenePyramidMips ? kScenePyramidTargetNames[level] : kScenePyramidTargetNames[0];
    }

    Result<TargetHandle> FrameTools::AddHalfResDepthPass(FrameGraph& graph,
                                                         TargetPool& targets,
                                                         TargetHandle fullDepth,
                                                         std::string_view halfDepthName) {
        const Target* srcDepth = targets.Get(fullDepth);
        if (!srcDepth || !srcDepth->image.handle) {
            return Error("FrameTools::AddHalfResDepthPass: invalid fullDepth target");
        }

        const TargetDesc halfDesc = HalfResDepthDesc(srcDepth->desc.width, srcDepth->desc.height, kHalfResDepthTargetName);
        auto halfRes = targets.Ensure(halfDepthName, halfDesc);
        if (!halfRes) {
            return halfRes.Failure();
        }
        const TargetHandle halfDepth = halfRes.Value();

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const VkPipeline pipe = m_halfResDepthPipeline;
        const uint32_t linearSampler = m_linearSampler;

        graph.AddPass({
            "frame-tools-half-res-depth",
            {
                { fullDepth, ResourceUse::ReadSampledFragment },
                { halfDepth, ResourceUse::WriteColor },
            },
            [&vk, layout, bindlessSet, pipe, linearSampler, fullDepth, halfDepth](const FrameContext& fc) {
                Target* src = fc.targets ? fc.targets->Get(fullDepth) : nullptr;
                const Target* dst = fc.targets ? fc.targets->Get(halfDepth) : nullptr;
                if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                    return;
                }
                EnsureDepthSampledLayout(vk, fc.commands, src);

                FrameToolsPush push;
                push.srcSlot = src->bindlessSlot;
                push.samplerSlot = linearSampler;
                push.srcWidth = src->desc.width;
                push.srcHeight = src->desc.height;
                push.dstWidth = dst->desc.width;
                push.dstHeight = dst->desc.height;
                push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);

                RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, false, push);
            },
        });

        return halfDepth;
    }

    Result<uint32_t> FrameTools::AddBilateralUpsamplePass(FrameGraph& graph,
                                                          TargetPool& targets,
                                                          TargetHandle halfColor,
                                                          TargetHandle halfDepth,
                                                          TargetHandle fullDepth,
                                                          TargetHandle dstOut,
                                                          const BilateralUpsampleParams& params,
                                                          TargetHandle normalRoughness,
                                                          TargetHandle depthStencilForStencil) {
        const Target* tHalfColor = targets.Get(halfColor);
        const Target* tHalfDepth = targets.Get(halfDepth);
        const Target* tFullDepth = targets.Get(fullDepth);
        const Target* tDst = targets.Get(dstOut);
        if (!tHalfColor || !tHalfColor->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid halfColor target");
        }
        if (!tHalfDepth || !tHalfDepth->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid halfDepth target");
        }
        if (!tFullDepth || !tFullDepth->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid fullDepth target");
        }
        if (!tDst || !tDst->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid dstOut target");
        }

        const VkPipeline pipe = BilateralPipelineFor(tDst->desc.format, params.additiveBlend);
        if (!pipe) {
            return Error(std::format("FrameTools::AddBilateralUpsamplePass: failed to create pipeline for format {}",
                                     static_cast<int>(tDst->desc.format)));
        }

        // Resolve stencil source: explicit depthStencilForStencil, else fall back to fullDepth if it has a stencil aspect.
        TargetHandle resolvedStencil = depthStencilForStencil;
        if (resolvedStencil == kInvalidTarget && params.stencilMask != 0u && tFullDepth->stencilBindlessSlot != core::kNoSlot) {
            resolvedStencil = fullDepth;
        }

        std::vector<PassUsage> usages;
        usages.reserve(6);
        usages.push_back({ halfColor, ResourceUse::ReadSampledFragment });
        usages.push_back({ halfDepth, ResourceUse::ReadSampledFragment });
        usages.push_back({ fullDepth, ResourceUse::ReadSampledFragment });
        if (normalRoughness != kInvalidTarget && targets.Get(normalRoughness)) {
            usages.push_back({ normalRoughness, ResourceUse::ReadSampledFragment });
        }
        if (resolvedStencil != kInvalidTarget && resolvedStencil != fullDepth && targets.Get(resolvedStencil)) {
            usages.push_back({ resolvedStencil, ResourceUse::ReadSampledFragment });
        }
        usages.push_back({ dstOut, ResourceUse::WriteColor });

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const uint32_t linearSampler = m_linearSampler;

        const uint32_t passIndex = graph.AddPass({
            "frame-tools-bilateral-upsample",
            std::move(usages),
            [&vk, layout, bindlessSet, pipe, linearSampler, halfColor, halfDepth, fullDepth,
             dstOut, normalRoughness, resolvedStencil, params](const FrameContext& fc) {
                const Target* hc = fc.targets ? fc.targets->Get(halfColor) : nullptr;
                const Target* hd = fc.targets ? fc.targets->Get(halfDepth) : nullptr;
                Target* fd = fc.targets ? fc.targets->Get(fullDepth) : nullptr;
                const Target* dst = fc.targets ? fc.targets->Get(dstOut) : nullptr;
                if (!hc || !hd || !fd || !dst ||
                    hc->bindlessSlot == core::kNoSlot ||
                    hd->bindlessSlot == core::kNoSlot ||
                    fd->bindlessSlot == core::kNoSlot) {
                    return;
                }

                const Target* nrm = (normalRoughness != kInvalidTarget) ? fc.targets->Get(normalRoughness) : nullptr;
                Target* stn = (resolvedStencil != kInvalidTarget) ? fc.targets->Get(resolvedStencil) : nullptr;

                EnsureDepthSampledLayout(vk, fc.commands, fd);
                if (stn && stn != fd) {
                    EnsureDepthSampledLayout(vk, fc.commands, stn);
                }

                uint32_t stencilSlot = core::kNoSlot;
                if (stn && params.stencilMask != 0u) {
                    if (stn->stencilBindlessSlot != core::kNoSlot) {
                        stencilSlot = stn->stencilBindlessSlot;
                    } else if (stn->desc.format == VK_FORMAT_R8_UINT) {
                        stencilSlot = stn->bindlessSlot;
                    }
                }

                FrameToolsPush push;
                push.srcSlot = hc->bindlessSlot;
                push.halfDepthSlot = hd->bindlessSlot;
                push.fullDepthSlot = fd->bindlessSlot;
                push.normalSlot = nrm ? nrm->bindlessSlot : core::kNoSlot;
                push.stencilSlot = stencilSlot;
                push.samplerSlot = linearSampler;
                push.srcWidth = hc->desc.width;
                push.srcHeight = hc->desc.height;
                push.dstWidth = dst->desc.width;
                push.dstHeight = dst->desc.height;
                push.stencilMask = params.stencilMask;
                push.flags = (static_cast<uint32_t>(params.depthChannel) & 3u) << 1u;
                push.invSrcSize[0] = 1.0f / static_cast<float>(hc->desc.width);
                push.invSrcSize[1] = 1.0f / static_cast<float>(hc->desc.height);
                push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                push.depthWeight = params.depthWeight;
                push.normalPower = params.normalPower;

                RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, params.additiveBlend, push);
            },
        });

        return passIndex;
    }

    Result<SceneColorPyramidResult> FrameTools::AddSceneColorPyramidPasses(FrameGraph& graph,
                                                                           TargetPool& targets,
                                                                           TargetHandle opaqueHdrColor,
                                                                           const SceneColorPyramidParams& params) {
        const Target* hdr = targets.Get(opaqueHdrColor);
        if (!hdr || !hdr->image.handle) {
            return Error("FrameTools::AddSceneColorPyramidPasses: invalid opaqueHdrColor target");
        }

        const uint32_t fullW = hdr->desc.width;
        const uint32_t fullH = hdr->desc.height;
        const uint32_t mipCount = ComputeBloomMipCount(fullW, fullH, params.mipCount);

        SceneColorPyramidResult result;
        result.mipCount = mipCount;
        if (mipCount == 0u) {
            return result;
        }

        const VkFormat pyramidFormat = hdr->desc.format;
        const VkPipeline pipe = PyramidPipelineFor(pyramidFormat);
        if (!pipe) {
            return Error(std::format("FrameTools::AddSceneColorPyramidPasses: failed to create pipeline for format {}",
                                     static_cast<int>(pyramidFormat)));
        }

        for (uint32_t i = 0u; i < mipCount; ++i) {
            TargetDesc mipDesc = TargetDesc::BloomLevel(fullW, fullH, i, pyramidFormat, kScenePyramidTargetNames[i]);
            mipDesc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            auto mipRes = targets.Ensure(kScenePyramidTargetNames[i], mipDesc);
            if (!mipRes) {
                return mipRes.Failure();
            }
            result.mips[i] = mipRes.Value();
        }

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const uint32_t linearSampler = m_linearSampler;

        for (uint32_t i = 0u; i < mipCount; ++i) {
            const TargetHandle srcHandle = (i == 0u) ? opaqueHdrColor : result.mips[i - 1u];
            const TargetHandle dstHandle = result.mips[i];
            const uint32_t passFlags = (i == 0u && params.karisFirstMip) ? 1u : 0u;

            graph.AddPass({
                kScenePyramidPassNames[i],
                {
                    { srcHandle, ResourceUse::ReadSampledFragment },
                    { dstHandle, ResourceUse::WriteColor },
                },
                [&vk, layout, bindlessSet, pipe, linearSampler, srcHandle, dstHandle, passFlags](const FrameContext& fc) {
                    const Target* src = fc.targets ? fc.targets->Get(srcHandle) : nullptr;
                    const Target* dst = fc.targets ? fc.targets->Get(dstHandle) : nullptr;
                    if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                        return;
                    }
                    FrameToolsPush push;
                    push.srcSlot = src->bindlessSlot;
                    push.samplerSlot = linearSampler;
                    push.srcWidth = src->desc.width;
                    push.srcHeight = src->desc.height;
                    push.dstWidth = dst->desc.width;
                    push.dstHeight = dst->desc.height;
                    push.flags = passFlags;
                    push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                    push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                    push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                    push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);

                    RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, false, push);
                },
            });
            ++result.passesAdded;
        }

        return result;
    }

} // namespace wxl::vulkan::render::frame
