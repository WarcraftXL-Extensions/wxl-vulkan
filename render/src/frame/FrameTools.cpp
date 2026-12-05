// Shared Vulkan 1.3 frame utility passes: shader modules, fullscreen pipelines and lifetime.

#include "wxl/vulkan/render/frame/FrameTools.hpp"

#include <format>

#include "kFrameToolsBilateralUpsamplePs.hpp"
#include "kFrameToolsColorPyramidDownsamplePs.hpp"
#include "kFrameToolsHalfResDepthPs.hpp"
#include "kFrameToolsVs.hpp"

namespace wxl::vulkan::render::frame {

    Result<VkShaderModule> FrameTools::CreateShaderModule(const uint32_t* words, size_t bytes, const char* label) {
        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = bytes;
        info.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("FrameTools: vkCreateShaderModule({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return mod;
    }

    Result<VkPipeline> FrameTools::CreateFullscreenPipeline(VkShaderModule vs, VkShaderModule ps, const char* psEntry,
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
            return Error(std::format("FrameTools: vkCreateGraphicsPipelines({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    Result<std::unique_ptr<FrameTools>> FrameTools::Create(rhi::Device& device,
                                                           rhi::Allocator& allocator,
                                                           core::Bindless& bindless,
                                                           core::Frames* frames) {
        std::unique_ptr<FrameTools> tools(new FrameTools());
        tools->m_device = &device;
        tools->m_allocator = &allocator;
        tools->m_bindless = &bindless;
        tools->m_frames = frames;

        core::SamplerKey linearClamp;
        linearClamp.magFilter = VK_FILTER_LINEAR;
        linearClamp.minFilter = VK_FILTER_LINEAR;
        linearClamp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        linearClamp.addressU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.anisotropy = 1;
        tools->m_linearSampler = bindless.Sampler(linearClamp);
        if (tools->m_linearSampler == core::kNoSlot) {
            return Error("FrameTools::Create: failed to allocate linear clamp sampler in Bindless");
        }

        const VkDescriptorSetLayout bindlessLayout = bindless.Layout();
        const VkPushConstantRange pushRange = { VK_SHADER_STAGE_ALL, 0, core::kPushBytes };
        VkPipelineLayoutCreateInfo layoutInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &bindlessLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;

        const VkResult lr = device.Vk().vkCreatePipelineLayout(device.Handle(), &layoutInfo, nullptr, &tools->m_pipelineLayout);
        if (lr != VK_SUCCESS || !tools->m_pipelineLayout) {
            return Error(std::format("FrameTools::Create: vkCreatePipelineLayout failed ({})", static_cast<int>(lr)), lr);
        }

        auto vsRes = tools->CreateShaderModule(kFrameToolsVs, sizeof(kFrameToolsVs), "VsFullscreen");
        if (!vsRes) {
            return vsRes.Failure();
        }
        tools->m_vsModule = vsRes.Value();

        auto depthRes = tools->CreateShaderModule(kFrameToolsHalfResDepthPs, sizeof(kFrameToolsHalfResDepthPs), "PsHalfResDepth");
        auto bilatRes = tools->CreateShaderModule(kFrameToolsBilateralUpsamplePs, sizeof(kFrameToolsBilateralUpsamplePs), "PsBilateralUpsample");
        auto pyrRes = tools->CreateShaderModule(kFrameToolsColorPyramidDownsamplePs, sizeof(kFrameToolsColorPyramidDownsamplePs), "PsColorPyramidDownsample");

        auto destroyTemp = [&](VkShaderModule& m) {
            if (m) {
                device.Vk().vkDestroyShaderModule(device.Handle(), m, nullptr);
                m = VK_NULL_HANDLE;
            }
        };

        if (!depthRes || !bilatRes || !pyrRes) {
            VkShaderModule mDepth = depthRes ? depthRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mBilat = bilatRes ? bilatRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mPyr = pyrRes ? pyrRes.Value() : VK_NULL_HANDLE;
            destroyTemp(mDepth);
            destroyTemp(mBilat);
            destroyTemp(mPyr);
            if (!depthRes) return depthRes.Failure();
            if (!bilatRes) return bilatRes.Failure();
            return pyrRes.Failure();
        }

        VkShaderModule depthMod = depthRes.Value();
        tools->m_bilateralModule = bilatRes.Value();
        tools->m_pyramidModule = pyrRes.Value();

        auto pDepth = tools->CreateFullscreenPipeline(
            tools->m_vsModule, depthMod, "PsHalfResDepth", VK_FORMAT_R32G32B32A32_SFLOAT, false, "frame-tools-half-res-depth");
        auto pBilat = tools->CreateFullscreenPipeline(
            tools->m_vsModule, tools->m_bilateralModule, "PsBilateralUpsample",
            VK_FORMAT_R16G16B16A16_SFLOAT, false, "frame-tools-bilateral-rgba16f");
        auto pPyr = tools->CreateFullscreenPipeline(
            tools->m_vsModule, tools->m_pyramidModule, "PsColorPyramidDownsample",
            VK_FORMAT_R16G16B16A16_SFLOAT, false, "frame-tools-pyramid-rgba16f");

        destroyTemp(depthMod);

        if (!pDepth || !pBilat || !pPyr) {
            if (pDepth) tools->m_halfResDepthPipeline = pDepth.Value();
            if (pBilat) tools->m_bilateralPipelines.emplace(PipelineKey{ VK_FORMAT_R16G16B16A16_SFLOAT, false }, pBilat.Value());
            if (pPyr) tools->m_pyramidPipelines.emplace(VK_FORMAT_R16G16B16A16_SFLOAT, pPyr.Value());
            if (!pDepth) return pDepth.Failure();
            if (!pBilat) return pBilat.Failure();
            return pPyr.Failure();
        }

        tools->m_halfResDepthPipeline = pDepth.Value();
        tools->m_bilateralPipelines.emplace(PipelineKey{ VK_FORMAT_R16G16B16A16_SFLOAT, false }, pBilat.Value());
        tools->m_pyramidPipelines.emplace(VK_FORMAT_R16G16B16A16_SFLOAT, pPyr.Value());

        return tools;
    }

    FrameTools::~FrameTools() {
        if (m_allocator) {
            for (rhi::Buffer& buf : m_retainedStagingBuffers) {
                if (buf.handle) {
                    m_allocator->Destroy(buf);
                }
            }
            m_retainedStagingBuffers.clear();
        }

        if (!m_device) {
            return;
        }
        const VolkDeviceTable& vk = m_device->Vk();
        VkDevice dev = m_device->Handle();

        if (m_halfResDepthPipeline) {
            vk.vkDestroyPipeline(dev, m_halfResDepthPipeline, nullptr);
        }
        for (auto& [key, pipe] : m_bilateralPipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        for (auto& [fmt, pipe] : m_pyramidPipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        if (m_pyramidModule) {
            vk.vkDestroyShaderModule(dev, m_pyramidModule, nullptr);
        }
        if (m_bilateralModule) {
            vk.vkDestroyShaderModule(dev, m_bilateralModule, nullptr);
        }
        if (m_vsModule) {
            vk.vkDestroyShaderModule(dev, m_vsModule, nullptr);
        }
        if (m_pipelineLayout) {
            vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        }
    }

    VkPipeline FrameTools::BilateralPipelineFor(VkFormat format, bool additiveBlend) {
        const PipelineKey key{ format, additiveBlend };
        if (const auto it = m_bilateralPipelines.find(key); it != m_bilateralPipelines.end()) {
            return it->second;
        }
        auto res = CreateFullscreenPipeline(
            m_vsModule, m_bilateralModule, "PsBilateralUpsample", format, additiveBlend, "frame-tools-bilateral-dynamic");
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_bilateralPipelines.emplace(key, pipe);
        return pipe;
    }

    VkPipeline FrameTools::PyramidPipelineFor(VkFormat format) {
        if (const auto it = m_pyramidPipelines.find(format); it != m_pyramidPipelines.end()) {
            return it->second;
        }
        auto res = CreateFullscreenPipeline(
            m_vsModule, m_pyramidModule, "PsColorPyramidDownsample", format, false, "frame-tools-pyramid-dynamic");
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_pyramidPipelines.emplace(format, pipe);
        return pipe;
    }

} // namespace wxl::vulkan::render::frame
