// Modern Vulkan 1.3 HDR Post-Process pipeline implementation: shader modules, fullscreen pipelines, creation,
// teardown and the tonemap pipeline per output format. The frame graph passes are in PostProcessPasses.cpp.

#include "wxl/vulkan/render/frame/PostProcess.hpp"

#include <format>

#include "kPostBloomDownsamplePs.hpp"
#include "kPostBloomPrefilterPs.hpp"
#include "kPostBloomUpsamplePs.hpp"
#include "kPostProcessVs.hpp"
#include "kPostTonemapPs.hpp"

namespace wxl::vulkan::render::frame {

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

} // namespace wxl::vulkan::render::frame
