// Modern Vulkan 1.3 HDR Post-Process pipeline implementation.

#include "wxl/vulkan/render/frame/PostProcess.hpp"

#include <array>
#include <cstring>
#include <format>

#include "kPostBloomDownsamplePs.hpp"
#include "kPostBloomPrefilterPs.hpp"
#include "kPostBloomUpsamplePs.hpp"
#include "kPostProcessVs.hpp"
#include "kPostTonemapPs.hpp"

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

    Result<VkShaderModule> PostProcess::CreateShaderModule(const uint32_t* words, size_t bytes, const char* label) {
        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = bytes;
        info.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("PostProcess: vkCreateShaderModule({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return mod;
    }

    Result<VkPipeline> PostProcess::CreateFullscreenPipeline(VkShaderModule vs, VkShaderModule ps, const char* psEntry,
                                                             VkFormat colorFormat, bool additiveBlend, const char* label) {
        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "VsFullscreen";

        stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = ps;
        stages[1].pName = psEntry;

        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depthStencil = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

        VkPipelineColorBlendAttachmentState blendAttachment = {};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (additiveBlend) {
            blendAttachment.blendEnable = VK_TRUE;
            blendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
            blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
        }

        VkPipelineColorBlendStateCreateInfo colorBlend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        colorBlend.attachmentCount = 1;
        colorBlend.pAttachments = &blendAttachment;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamicState.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamicState.pDynamicStates = dynamics;

        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &colorFormat;

        VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        info.pNext = &rendering;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depthStencil;
        info.pColorBlendState = &colorBlend;
        info.pDynamicState = &dynamicState;
        info.layout = m_pipelineLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateGraphicsPipelines(
            m_device->Handle(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        if (vr != VK_SUCCESS || !pipeline) {
            return Error(std::format("PostProcess: vkCreateGraphicsPipelines({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    Result<std::unique_ptr<PostProcess>> PostProcess::Create(rhi::Device& device, core::Bindless& bindless) {
        std::unique_ptr<PostProcess> post(new PostProcess());
        post->m_device = &device;
        post->m_bindless = &bindless;

        core::SamplerKey linearClamp;
        linearClamp.magFilter = VK_FILTER_LINEAR;
        linearClamp.minFilter = VK_FILTER_LINEAR;
        linearClamp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        linearClamp.addressU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.anisotropy = 1;
        post->m_linearSampler = bindless.Sampler(linearClamp);
        if (post->m_linearSampler == core::kNoSlot) {
            return Error("PostProcess::Create: failed to allocate linear clamp sampler in Bindless");
        }

        const VkDescriptorSetLayout bindlessLayout = bindless.Layout();
        const VkPushConstantRange pushRange = { VK_SHADER_STAGE_ALL, 0, core::kPushBytes };
        VkPipelineLayoutCreateInfo layoutInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &bindlessLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;

        const VkResult lr = device.Vk().vkCreatePipelineLayout(device.Handle(), &layoutInfo, nullptr, &post->m_pipelineLayout);
        if (lr != VK_SUCCESS || !post->m_pipelineLayout) {
            return Error(std::format("PostProcess::Create: vkCreatePipelineLayout failed ({})", static_cast<int>(lr)), lr);
        }

        auto vsRes = post->CreateShaderModule(kPostProcessVs, sizeof(kPostProcessVs), "VsFullscreen");
        if (!vsRes) {
            return vsRes.Failure();
        }
        post->m_vsModule = vsRes.Value();

        auto preRes = post->CreateShaderModule(kPostBloomPrefilterPs, sizeof(kPostBloomPrefilterPs), "PsBloomPrefilter");
        auto downRes = post->CreateShaderModule(kPostBloomDownsamplePs, sizeof(kPostBloomDownsamplePs), "PsBloomDownsample");
        auto upRes = post->CreateShaderModule(kPostBloomUpsamplePs, sizeof(kPostBloomUpsamplePs), "PsBloomUpsample");
        auto toneRes = post->CreateShaderModule(kPostTonemapPs, sizeof(kPostTonemapPs), "PsTonemap");

        auto destroyTemp = [&](VkShaderModule& m) {
            if (m) {
                device.Vk().vkDestroyShaderModule(device.Handle(), m, nullptr);
                m = VK_NULL_HANDLE;
            }
        };

        if (!preRes || !downRes || !upRes || !toneRes) {
            VkShaderModule mPre = preRes ? preRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mDown = downRes ? downRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mUp = upRes ? upRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mTone = toneRes ? toneRes.Value() : VK_NULL_HANDLE;
            destroyTemp(mPre);
            destroyTemp(mDown);
            destroyTemp(mUp);
            destroyTemp(mTone);
            if (!preRes) return preRes.Failure();
            if (!downRes) return downRes.Failure();
            if (!upRes) return upRes.Failure();
            return toneRes.Failure();
        }

        VkShaderModule preMod = preRes.Value();
        VkShaderModule downMod = downRes.Value();
        VkShaderModule upMod = upRes.Value();
        post->m_tonemapModule = toneRes.Value();

        auto pPre = post->CreateFullscreenPipeline(
            post->m_vsModule, preMod, "PsBloomPrefilter", VK_FORMAT_R16G16B16A16_SFLOAT, false, "post-bloom-prefilter");
        auto pDown = post->CreateFullscreenPipeline(
            post->m_vsModule, downMod, "PsBloomDownsample", VK_FORMAT_R16G16B16A16_SFLOAT, false, "post-bloom-downsample");
        auto pUp = post->CreateFullscreenPipeline(
            post->m_vsModule, upMod, "PsBloomUpsample", VK_FORMAT_R16G16B16A16_SFLOAT, true, "post-bloom-upsample");
        auto pTone = post->CreateFullscreenPipeline(
            post->m_vsModule, post->m_tonemapModule, "PsTonemap", VK_FORMAT_B8G8R8A8_UNORM, false, "post-tonemap-bgra8");

        destroyTemp(preMod);
        destroyTemp(downMod);
        destroyTemp(upMod);

        if (!pPre || !pDown || !pUp || !pTone) {
            if (pPre) post->m_bloomPrefilterPipeline = pPre.Value();
            if (pDown) post->m_bloomDownsamplePipeline = pDown.Value();
            if (pUp) post->m_bloomUpsamplePipeline = pUp.Value();
            if (pTone) post->m_tonemapPipelines.emplace(VK_FORMAT_B8G8R8A8_UNORM, pTone.Value());
            if (!pPre) return pPre.Failure();
            if (!pDown) return pDown.Failure();
            if (!pUp) return pUp.Failure();
            return pTone.Failure();
        }

        post->m_bloomPrefilterPipeline = pPre.Value();
        post->m_bloomDownsamplePipeline = pDown.Value();
        post->m_bloomUpsamplePipeline = pUp.Value();
        post->m_tonemapPipelines.emplace(VK_FORMAT_B8G8R8A8_UNORM, pTone.Value());

        return post;
    }

    PostProcess::~PostProcess() {
        if (!m_device) {
            return;
        }
        const VolkDeviceTable& vk = m_device->Vk();
        VkDevice dev = m_device->Handle();

        if (m_bloomPrefilterPipeline) {
            vk.vkDestroyPipeline(dev, m_bloomPrefilterPipeline, nullptr);
        }
        if (m_bloomDownsamplePipeline) {
            vk.vkDestroyPipeline(dev, m_bloomDownsamplePipeline, nullptr);
        }
        if (m_bloomUpsamplePipeline) {
            vk.vkDestroyPipeline(dev, m_bloomUpsamplePipeline, nullptr);
        }
        for (auto& [fmt, pipe] : m_tonemapPipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        if (m_tonemapModule) {
            vk.vkDestroyShaderModule(dev, m_tonemapModule, nullptr);
        }
        if (m_vsModule) {
            vk.vkDestroyShaderModule(dev, m_vsModule, nullptr);
        }
        if (m_pipelineLayout) {
            vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        }
    }

    VkPipeline PostProcess::TonemapPipelineFor(VkFormat format) {
        if (const auto it = m_tonemapPipelines.find(format); it != m_tonemapPipelines.end()) {
            return it->second;
        }
        auto res = CreateFullscreenPipeline(m_vsModule, m_tonemapModule, "PsTonemap", format, false, "post-tonemap-dynamic");
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_tonemapPipelines.emplace(format, pipe);
        return pipe;
    }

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
