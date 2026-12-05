// The graphics pipelines made from their descriptions (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"

namespace wxl::vulkan::render::core {

    namespace {
        bool FormatHasStencil(VkFormat format) {
            return format == VK_FORMAT_D24_UNORM_S8_UINT ||
                   format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                   format == VK_FORMAT_D16_UNORM_S8_UINT ||
                   format == VK_FORMAT_S8_UINT;
        }
    }

    VkPipeline Pipelines::Build(const GraphicsPipelineDesc& desc, bool* cacheHit, VkShaderModule vertexModule, VkShaderModule fragmentModule,
                                PipelineRefusal* refusal) {
        auto fail = [refusal](const char* what, VkResult result) -> VkPipeline {
            if (refusal) {
                refusal->what = what;
                refusal->result = result;
            }
            return VK_NULL_HANDLE;
        };
        // Constant i of a stage is word i of its list: one map serves both stages.
        VkSpecializationMapEntry entries[kMaxSpecialization];

        for (uint32_t i = 0; i < kMaxSpecialization; i++) {
            entries[i] = { i, i * 4, 4 };
        }

        const ShaderCode* codes[2] = { &desc.vertex, &desc.fragment };
        const VkShaderStageFlagBits kinds[2] = { VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT };
        VkSpecializationInfo specialization[2] = {};
        VkPipelineShaderStageCreateInfo stages[2] = {};

        for (uint32_t i = 0; i < 2; i++) {
            stages[i] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[i].stage = kinds[i];
            const VkShaderModule given = i == 0 ? vertexModule : fragmentModule;
            VkResult moduleResult = VK_SUCCESS;
            stages[i].module = given ? given : Module(*codes[i], &moduleResult);
            stages[i].pName = codes[i]->entry;

            if (!stages[i].module) {
                return fail(i == 0 ? "vkCreateShaderModule (vertex)" : "vkCreateShaderModule (pixel)", moduleResult);
            }

            if (codes[i]->constantCount > kMaxSpecialization) {
                m_device->Log().Error("render: pipeline {} has more than {} specialization constants", desc.name ? desc.name : "?", kMaxSpecialization);
                return fail("more specialization constants than kMaxSpecialization", VK_ERROR_INITIALIZATION_FAILED);
            }

            if (codes[i]->constantCount) {
                specialization[i].mapEntryCount = codes[i]->constantCount;
                specialization[i].pMapEntries = entries;
                specialization[i].dataSize = codes[i]->constantCount * 4;
                specialization[i].pData = codes[i]->constants;
                stages[i].pSpecializationInfo = &specialization[i];
            }
        }


        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vertexInput.vertexBindingDescriptionCount = desc.vertexLayout.bindingCount;
        vertexInput.pVertexBindingDescriptions = desc.vertexLayout.bindings;
        vertexInput.vertexAttributeDescriptionCount = desc.vertexLayout.attributeCount;
        vertexInput.pVertexAttributeDescriptions = desc.vertexLayout.attributes;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = desc.topology;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = desc.polygonMode;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = desc.samples;
        multisample.alphaToCoverageEnable = desc.alphaToCoverage;

        VkPipelineDepthStencilStateCreateInfo depth = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depth.front.compareMask = 0xFFu;
        depth.back.compareMask  = 0xFFu;

        VkPipelineColorBlendAttachmentState blends[kMaxColorTargets] = {};

        for (uint32_t i = 0; i < desc.colorCount && i < kMaxColorTargets; i++) {
            const BlendTarget& from = desc.blend[i];
            blends[i].blendEnable = from.enable;
            blends[i].srcColorBlendFactor = from.srcColor;
            blends[i].dstColorBlendFactor = from.dstColor;
            blends[i].colorBlendOp = from.colorOp;
            blends[i].srcAlphaBlendFactor = from.srcAlpha;
            blends[i].dstAlphaBlendFactor = from.dstAlpha;
            blends[i].alphaBlendOp = from.alphaOp;
            blends[i].colorWriteMask = from.writeMask;
        }

        VkPipelineColorBlendStateCreateInfo blend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        blend.attachmentCount = desc.colorCount;
        blend.pAttachments = blends;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dynamic = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamic.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamic.pDynamicStates = dynamics;

        // Whether the driver found the pipeline whole in the cache (core in Vulkan 1.3).
        VkPipelineCreationFeedback feedback = {};
        VkPipelineCreationFeedback stageFeedback[2] = {};
        VkPipelineCreationFeedbackCreateInfo feedbackInfo = { VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO };
        feedbackInfo.pPipelineCreationFeedback = &feedback;
        feedbackInfo.pipelineStageCreationFeedbackCount = 2;
        feedbackInfo.pPipelineStageCreationFeedbacks = stageFeedback;

        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.pNext = &feedbackInfo;
        rendering.colorAttachmentCount = desc.colorCount;
        rendering.pColorAttachmentFormats = desc.colorFormats;
        rendering.depthAttachmentFormat = desc.depthFormat;
        rendering.stencilAttachmentFormat = FormatHasStencil(desc.depthFormat) ? desc.depthFormat : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        info.pNext = &rendering;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = m_layout;

        VkPipeline pipeline = VK_NULL_HANDLE;

        const VkResult made = m_device->Vk().vkCreateGraphicsPipelines(m_device->Handle(), m_cache, 1, &info, nullptr, &pipeline);

        if (made != VK_SUCCESS || !pipeline) {
            // A failed create may still hand back a handle for the pipelines it made: none here (one asked for).
            return fail("vkCreateGraphicsPipelines", made != VK_SUCCESS ? made : VK_ERROR_UNKNOWN);
        }

        if (cacheHit) {
            *cacheHit = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) &&
                        (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
        }
        return pipeline;
    }

} // namespace wxl::vulkan::render::core
