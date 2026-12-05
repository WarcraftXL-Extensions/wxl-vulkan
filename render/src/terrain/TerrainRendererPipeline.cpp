// TerrainRenderer shader module and graphics pipeline creation.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"

#include <cstddef>
#include <format>

namespace wxl::vulkan::render::terrain {

    Result<VkShaderModule> TerrainRenderer::CreateShaderModule(const uint32_t* words, size_t bytes, const char* label) {
        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = bytes;
        info.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("TerrainRenderer: vkCreateShaderModule({}) failed ({})",
                                     label, static_cast<int>(vr)), vr);
        }
        return mod;
    }

    Result<VkPipeline> TerrainRenderer::CreateTerrainPipeline(const PipelineKey& key) {
        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = m_vsModule;
        stages[0].pName = "VsTerrain";

        stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = m_psModule;
        stages[1].pName = "PsTerrain";

        VkVertexInputBindingDescription binding = {};
        binding.binding = 0u;
        binding.stride = sizeof(world::TerrainVertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[4] = {};
        attrs[0] = { 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(world::TerrainVertex, pos)) };
        attrs[1] = { 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(world::TerrainVertex, normal)) };
        attrs[2] = { 2u, 0u, VK_FORMAT_R32G32_SFLOAT,    static_cast<uint32_t>(offsetof(world::TerrainVertex, uv)) };
        attrs[3] = { 3u, 0u, VK_FORMAT_R32G32_SFLOAT,    static_cast<uint32_t>(offsetof(world::TerrainVertex, alphaUv)) };

        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vertexInput.vertexBindingDescriptionCount = 1u;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = 4u;
        vertexInput.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1u;
        viewport.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depthStencil = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_TRUE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        depthStencil.stencilTestEnable = frame::FormatHasStencil(key.depthFormat) ? VK_TRUE : VK_FALSE;

        VkPipelineColorBlendAttachmentState blendAttachments[2] = {};
        for (auto& b : blendAttachments) {
            b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            b.blendEnable = VK_FALSE;
        }

        VkPipelineColorBlendStateCreateInfo colorBlend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        colorBlend.attachmentCount = 2u;
        colorBlend.pAttachments = blendAttachments;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dynamicState = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamicState.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamicState.pDynamicStates = dynamics;

        const VkFormat colorFormats[2] = { key.hdrFormat, key.normalFormat };
        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.colorAttachmentCount = 2u;
        rendering.pColorAttachmentFormats = colorFormats;
        rendering.depthAttachmentFormat = key.depthFormat;
        rendering.stencilAttachmentFormat = frame::FormatHasStencil(key.depthFormat) ? key.depthFormat : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        info.pNext = &rendering;
        info.stageCount = 2u;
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
            m_device->Handle(), VK_NULL_HANDLE, 1u, &info, nullptr, &pipeline);
        if (vr != VK_SUCCESS || !pipeline) {
            return Error(std::format("TerrainRenderer: vkCreateGraphicsPipelines failed ({})",
                                     static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    VkPipeline TerrainRenderer::PipelineFor(VkFormat hdrFormat, VkFormat normalFormat, VkFormat depthFormat) {
        const PipelineKey key{ hdrFormat, normalFormat, depthFormat };
        if (const auto it = m_pipelines.find(key); it != m_pipelines.end()) {
            return it->second;
        }
        auto res = CreateTerrainPipeline(key);
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_pipelines.emplace(key, pipe);
        return pipe;
    }

} // namespace wxl::vulkan::render::terrain
