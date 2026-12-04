/// Pipeline creation, shader modules, and growable per-frame VMA ring buffers for M2Renderer.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "m2/M2RendererInternal.hpp"

#include <algorithm>
#include <cstring>

#include "kM2Ps.hpp"
#include "kM2Vs.hpp"

namespace wxl::vulkan::render::m2 {

    using namespace detail;

    M2Renderer::M2Renderer(rhi::Device& device,
                           rhi::Allocator& allocator,
                           core::Bindless& bindless,
                           M2AssetCache& cache,
                           core::Frames* defaultFrames)
        : m_device(&device),
          m_allocator(&allocator),
          m_bindless(&bindless),
          m_cache(&cache),
          m_defaultFrames(defaultFrames) {}

    M2Renderer::~M2Renderer() {
        Shutdown(m_defaultFrames);
    }

    void M2Renderer::RetireBuffer(rhi::Buffer& buf, core::Frames* frames) {
        if (!buf.handle) {
            return;
        }
        rhi::Allocator* alloc = m_allocator;
        rhi::Buffer     dead  = buf;
        buf                   = {};
        if (frames) {
            frames->Defer([alloc, dead]() mutable { alloc->Destroy(dead); });
        } else {
            alloc->Destroy(dead);
        }
    }

    void M2Renderer::Shutdown(core::Frames* frames) {
        if (!m_device || !m_allocator) {
            return;
        }
        core::Frames* activeFrames = frames ? frames : m_defaultFrames;
        const auto&   vk           = m_device->Vk();

        for (FrameBuffers& fb : m_frameBuffers) {
            RetireBuffer(fb.uniforms, activeFrames);
            RetireBuffer(fb.instances, activeFrames);
            RetireBuffer(fb.indirect, activeFrames);
            RetireBuffer(fb.bones, activeFrames);
            RetireBuffer(fb.texOverrides, activeFrames);
            RetireBuffer(fb.materials, activeFrames);
            fb.uniformCapacity     = 0u;
            fb.uniformCursor       = 0u;
            fb.instanceCapacity    = 0u;
            fb.instanceCursor      = 0u;
            fb.indirectCapacity    = 0u;
            fb.indirectCursor      = 0u;
            fb.boneCapacity        = 0u;
            fb.boneCursor          = 0u;
            fb.texOverrideCapacity = 0u;
            fb.texOverrideCursor   = 0u;
            fb.materialCapacity    = 0u;
            fb.materialCursor      = 0u;
            fb.frameSerial         = UINT64_MAX;
        }

        for (PipelineSet& ps : m_pipelineSets) {
            for (VkPipeline& p : ps.pipelines) {
                if (p != VK_NULL_HANDLE) {
                    vk.vkDestroyPipeline(m_device->Handle(), p, nullptr);
                    p = VK_NULL_HANDLE;
                }
            }
            for (VkPipeline& p : ps.transparentPipelines) {
                if (p != VK_NULL_HANDLE) {
                    vk.vkDestroyPipeline(m_device->Handle(), p, nullptr);
                    p = VK_NULL_HANDLE;
                }
            }
        }
        m_pipelineSets.clear();

        if (m_psModule != VK_NULL_HANDLE) {
            vk.vkDestroyShaderModule(m_device->Handle(), m_psModule, nullptr);
            m_psModule = VK_NULL_HANDLE;
        }
        if (m_vsModule != VK_NULL_HANDLE) {
            vk.vkDestroyShaderModule(m_device->Handle(), m_vsModule, nullptr);
            m_vsModule = VK_NULL_HANDLE;
        }

        ClearInstances();
    }

    bool M2Renderer::EnsureShaderModules() {
        if (m_vsModule != VK_NULL_HANDLE && m_psModule != VK_NULL_HANDLE) {
            return true;
        }
        const auto& vk = m_device->Vk();
        if (m_vsModule == VK_NULL_HANDLE) {
            VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
            ci.codeSize = sizeof(kM2Vs);
            ci.pCode    = kM2Vs;
            if (vk.vkCreateShaderModule(m_device->Handle(), &ci, nullptr, &m_vsModule) != VK_SUCCESS) {
                return false;
            }
        }
        if (m_psModule == VK_NULL_HANDLE) {
            VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
            ci.codeSize = sizeof(kM2Ps);
            ci.pCode    = kM2Ps;
            if (vk.vkCreateShaderModule(m_device->Handle(), &ci, nullptr, &m_psModule) != VK_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    const M2Renderer::PipelineSet* M2Renderer::EnsurePipelines(VkFormat colorFormat, VkFormat depthFormat) {
        for (const PipelineSet& existing : m_pipelineSets) {
            if (existing.colorFormat == colorFormat && existing.depthFormat == depthFormat) {
                return &existing;
            }
        }
        if (!EnsureShaderModules()) {
            return nullptr;
        }

        PipelineSet set;
        set.colorFormat = colorFormat;
        set.depthFormat = depthFormat;

        VkVertexInputBindingDescription binding = {};
        binding.binding   = 0u;
        binding.stride    = sizeof(vulkan::m2::M2Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[6] = {};
        attrs[0] = { 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, pos)) };
        attrs[1] = { 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, normal)) };
        attrs[2] = { 2u, 0u, VK_FORMAT_R32G32_SFLOAT, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, uv0)) };
        attrs[3] = { 3u, 0u, VK_FORMAT_R32G32_SFLOAT, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, uv1)) };
        attrs[4] = { 4u, 0u, VK_FORMAT_R8G8B8A8_UNORM, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, boneWeights)) };
        attrs[5] = { 5u, 0u, VK_FORMAT_R8G8B8A8_UINT, static_cast<uint32_t>(offsetof(vulkan::m2::M2Vertex, boneIndices)) };

        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vertexInput.vertexBindingDescriptionCount   = 1u;
        vertexInput.pVertexBindingDescriptions      = &binding;
        vertexInput.vertexAttributeDescriptionCount = 6u;
        vertexInput.pVertexAttributeDescriptions    = attrs;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1u;
        viewport.scissorCount  = 1u;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        const bool hasStencil = FormatHasStencil(depthFormat);
        VkPipelineDepthStencilStateCreateInfo depthStencil = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depthStencil.depthTestEnable   = VK_TRUE;
        depthStencil.depthWriteEnable  = VK_TRUE;
        depthStencil.depthCompareOp    = VK_COMPARE_OP_LESS_OR_EQUAL;
        depthStencil.stencilTestEnable = hasStencil ? VK_TRUE : VK_FALSE;

        VkPipelineColorBlendAttachmentState blendAtt = {};
        blendAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        blendAtt.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo colorBlend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        colorBlend.attachmentCount = 1u;
        colorBlend.pAttachments    = &blendAtt;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dynamicState = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamicState.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamicState.pDynamicStates    = dynamics;

        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.colorAttachmentCount    = 1u;
        rendering.pColorAttachmentFormats = &colorFormat;
        rendering.depthAttachmentFormat   = depthFormat;
        rendering.stencilAttachmentFormat = hasStencil ? depthFormat : VK_FORMAT_UNDEFINED;

        const auto& vk = m_device->Vk();
        struct SpecData {
            uint32_t alphaTest   = 0u;
            uint32_t transparent = 0u;
        };
        const VkSpecializationMapEntry specEntries[2] = {
            { 0u, static_cast<uint32_t>(offsetof(SpecData, alphaTest)), sizeof(uint32_t) },
            { 1u, static_cast<uint32_t>(offsetof(SpecData, transparent)), sizeof(uint32_t) },
        };

        auto destroyPartial = [&](uint32_t opaqueDone, uint32_t transpDone) {
            for (uint32_t j = 0u; j < opaqueDone; ++j) {
                vk.vkDestroyPipeline(m_device->Handle(), set.pipelines[j], nullptr);
                set.pipelines[j] = VK_NULL_HANDLE;
            }
            for (uint32_t j = 0u; j < transpDone; ++j) {
                vk.vkDestroyPipeline(m_device->Handle(), set.transparentPipelines[j], nullptr);
                set.transparentPipelines[j] = VK_NULL_HANDLE;
            }
        };

        for (uint32_t v = 0u; v < kPipelineVariants; ++v) {
            const SpecData spec{ (v >= 2u) ? 1u : 0u, 0u };
            const bool     twoSided = (v & 1u) != 0u;

            VkSpecializationInfo specInfo = {};
            specInfo.mapEntryCount = 2u;
            specInfo.pMapEntries   = specEntries;
            specInfo.dataSize      = sizeof(spec);
            specInfo.pData         = &spec;

            VkPipelineShaderStageCreateInfo stages[2] = {};
            stages[0]        = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = m_vsModule;
            stages[0].pName  = "VsM2";

            stages[1]                     = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[1].stage               = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module              = m_psModule;
            stages[1].pName               = "PsM2";
            stages[1].pSpecializationInfo = &specInfo;

            VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode    = twoSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            raster.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth   = 1.0f;

            VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
            ci.pNext               = &rendering;
            ci.stageCount          = 2u;
            ci.pStages             = stages;
            ci.pVertexInputState   = &vertexInput;
            ci.pInputAssemblyState = &inputAssembly;
            ci.pViewportState      = &viewport;
            ci.pRasterizationState = &raster;
            ci.pMultisampleState   = &multisample;
            ci.pDepthStencilState  = &depthStencil;
            ci.pColorBlendState    = &colorBlend;
            ci.pDynamicState       = &dynamicState;
            ci.layout              = m_bindless->PipelineLayout();

            if (vk.vkCreateGraphicsPipelines(m_device->Handle(), VK_NULL_HANDLE, 1u, &ci, nullptr, &set.pipelines[v]) != VK_SUCCESS) {
                destroyPartial(v, 0u);
                return nullptr;
            }
        }

        // Build 10 transparent pipelines (blendMode 2..6 x 2 twoSided) with depthWrite OFF and dynamic depthTest.
        VkPipelineDepthStencilStateCreateInfo transpDepthStencil = depthStencil;
        transpDepthStencil.depthWriteEnable = VK_FALSE;

        const VkDynamicState transpDynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo transpDynamicState = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        transpDynamicState.dynamicStateCount = static_cast<uint32_t>(sizeof(transpDynamics) / sizeof(transpDynamics[0]));
        transpDynamicState.pDynamicStates    = transpDynamics;

        const SpecData transpSpec{ 0u, 1u };
        VkSpecializationInfo transpSpecInfo = {};
        transpSpecInfo.mapEntryCount = 2u;
        transpSpecInfo.pMapEntries   = specEntries;
        transpSpecInfo.dataSize      = sizeof(transpSpec);
        transpSpecInfo.pData         = &transpSpec;

        for (uint32_t tv = 0u; tv < kTransparentVariants; ++tv) {
            const uint32_t blendMode = 2u + (tv >> 1u);
            const bool     twoSided  = (tv & 1u) != 0u;

            VkPipelineColorBlendAttachmentState tbAtt = {};
            tbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            tbAtt.blendEnable    = VK_TRUE;
            tbAtt.colorBlendOp   = VK_BLEND_OP_ADD;
            tbAtt.alphaBlendOp   = VK_BLEND_OP_ADD;
            switch (blendMode) {
                case 2u: // AlphaBlend
                    tbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                    tbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                    tbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    tbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                    break;
                case 3u: // NoAlphaAdd
                    tbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    tbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    tbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                    tbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    break;
                case 4u: // Add
                    tbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                    tbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    tbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                    tbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    break;
                case 5u: // Mod
                    tbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
                    tbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
                    tbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
                    tbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                    break;
                case 6u: // Mod2x
                default:
                    tbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
                    tbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
                    tbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
                    tbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                    break;
            }

            VkPipelineColorBlendStateCreateInfo transpBlend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
            transpBlend.attachmentCount = 1u;
            transpBlend.pAttachments    = &tbAtt;

            VkPipelineShaderStageCreateInfo stages[2] = {};
            stages[0]        = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = m_vsModule;
            stages[0].pName  = "VsM2";

            stages[1]                     = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[1].stage               = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module              = m_psModule;
            stages[1].pName               = "PsM2";
            stages[1].pSpecializationInfo = &transpSpecInfo;

            VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
            raster.polygonMode = VK_POLYGON_MODE_FILL;
            raster.cullMode    = twoSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            raster.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            raster.lineWidth   = 1.0f;

            VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
            ci.pNext               = &rendering;
            ci.stageCount          = 2u;
            ci.pStages             = stages;
            ci.pVertexInputState   = &vertexInput;
            ci.pInputAssemblyState = &inputAssembly;
            ci.pViewportState      = &viewport;
            ci.pRasterizationState = &raster;
            ci.pMultisampleState   = &multisample;
            ci.pDepthStencilState  = &transpDepthStencil;
            ci.pColorBlendState    = &transpBlend;
            ci.pDynamicState       = &transpDynamicState;
            ci.layout              = m_bindless->PipelineLayout();

            if (vk.vkCreateGraphicsPipelines(m_device->Handle(), VK_NULL_HANDLE, 1u, &ci, nullptr,
                                             &set.transparentPipelines[tv]) != VK_SUCCESS) {
                destroyPartial(kPipelineVariants, tv);
                return nullptr;
            }
        }

        m_pipelineSets.push_back(set);
        return &m_pipelineSets.back();
    }

    bool M2Renderer::EnsureFrameBuffers(FrameBuffers& fb,
                                        uint64_t neededUniforms,
                                        uint32_t neededInstances,
                                        uint32_t neededIndirects,
                                        uint32_t neededBones,
                                        uint32_t neededTexOverrides,
                                        uint32_t neededMaterials,
                                        core::Frames* frames) {
        auto growBuffer = [&](rhi::Buffer& buf, uint64_t& cap, uint64_t cursor, uint64_t needed,
                              uint64_t initialCap, uint64_t stride, VkBufferUsageFlags usage,
                              const char* name, bool optionalEmpty) -> bool {
            if (optionalEmpty && needed == 0u) {
                return true;
            }
            if (needed <= cap && buf.handle) {
                return true;
            }
            const uint64_t newCap = (std::max)(initialCap, (std::max)(needed, cap * 2u));
            rhi::BufferDesc d;
            d.size  = newCap * stride;
            d.usage = usage;
            d.use   = rhi::MemoryUse::CpuToGpu;
            d.name  = name;
            auto res = m_allocator->CreateBuffer(d);
            if (!res) {
                return false;
            }
            if (buf.handle && cursor > 0u && buf.mapped && res.Value().mapped) {
                std::memcpy(res.Value().mapped, buf.mapped, static_cast<size_t>(cursor * stride));
            }
            RetireBuffer(buf, frames);
            buf = res.Value();
            cap = newCap;
            return true;
        };

        constexpr VkBufferUsageFlags kSsboBda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        uint64_t instCap   = fb.instanceCapacity;
        uint64_t indirCap  = fb.indirectCapacity;
        uint64_t boneCap   = fb.boneCapacity;
        uint64_t texCap    = fb.texOverrideCapacity;
        uint64_t matCap    = fb.materialCapacity;

        const bool ok =
            growBuffer(fb.uniforms, fb.uniformCapacity, fb.uniformCursor, neededUniforms,
                       kInitialUniformBlocks, kUniformBlockBytes, kSsboBda, "m2-frame-uniforms", false) &&
            growBuffer(fb.instances, instCap, fb.instanceCursor, neededInstances,
                       kInitialInstances, sizeof(M2GpuInstance), kSsboBda, "m2-instances", false) &&
            growBuffer(fb.indirect, indirCap, fb.indirectCursor, neededIndirects,
                       kInitialIndirects, sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                       "m2-indirect", false) &&
            growBuffer(fb.bones, boneCap, fb.boneCursor, neededBones,
                       kInitialBones, sizeof(animation::BoneMat3x4), kSsboBda, "m2-bones", true) &&
            growBuffer(fb.texOverrides, texCap, fb.texOverrideCursor, neededTexOverrides,
                       kInitialTexOverrides, sizeof(uint32_t), kSsboBda, "m2-tex-overrides", true) &&
            growBuffer(fb.materials, matCap, fb.materialCursor, neededMaterials,
                       kInitialMaterials, sizeof(M2GpuMaterialState), kSsboBda, "m2-materials", true);

        fb.instanceCapacity    = static_cast<uint32_t>(instCap);
        fb.indirectCapacity    = static_cast<uint32_t>(indirCap);
        fb.boneCapacity        = static_cast<uint32_t>(boneCap);
        fb.texOverrideCapacity = static_cast<uint32_t>(texCap);
        fb.materialCapacity    = static_cast<uint32_t>(matCap);
        return ok;
    }

} // namespace wxl::vulkan::render::m2
