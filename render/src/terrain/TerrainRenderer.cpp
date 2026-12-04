// Native Vulkan 1.3 ADT Terrain Renderer implementation.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>

#include "kTerrainPs.hpp"
#include "kTerrainVs.hpp"

namespace wxl::vulkan::render::terrain {

    namespace {

        constexpr uint64_t kFrameUniformsStride = 512u;

        struct alignas(16) TerrainFrameUniforms {
            float viewProj[16] = {};
            float view[16] = {};
            float cameraPos[3] = { 0.0f, 0.0f, 0.0f };
            float heightBlendSharpness = 0.2f;
            float sunDir[3] = { 0.35f, 0.45f, 0.82f };
            float sunIntensity = 2.4f;
            float sunColor[3] = { 1.0f, 0.95f, 0.85f };
            float ambientIntensity = 0.45f;
            float skyAmbient[3] = { 0.32f, 0.48f, 0.72f };
            float fogStart = 250.0f;
            float groundAmbient[3] = { 0.18f, 0.15f, 0.12f };
            float fogEnd = 900.0f;
            float fogColor[3] = { 0.55f, 0.68f, 0.82f };
            float fogDensity = 0.0f;
            uint64_t lightGridLightsAddr = 0u;
            uint64_t lightGridHeadersAddr = 0u;
            uint64_t lightGridIndicesAddr = 0u;
            float invScreenWidth = 1.0f / 1920.0f;
            float invScreenHeight = 1.0f / 1080.0f;
            uint32_t lightGridTilesX = 0u;
            uint32_t lightGridTilesY = 0u;
            uint32_t lightGridSlicesZ = 0u;
            uint32_t lightGridActiveLights = 0u;
            float lightGridSliceScale = 0.0f;
            float lightGridSliceBias = 0.0f;
            float nearZ = 0.2f;
            float farZ = 1000.0f;
        };
        static_assert(sizeof(TerrainFrameUniforms) == 288,
                      "TerrainFrameUniforms must be 288 bytes to match Terrain.hlsl");
        static_assert(sizeof(TerrainFrameUniforms) <= kFrameUniformsStride);

        struct TerrainPush {
            uint64_t frameUniformsAddress = 0u;
            uint64_t chunkMetaAddress = 0u;
            uint32_t repeatSampler = core::kNoSlot;
            uint32_t clampSampler = core::kNoSlot;
            uint32_t tileFlags = 0u;
            uint32_t pad0 = 0u;
        };
        static_assert(sizeof(TerrainPush) == 32 && sizeof(TerrainPush) <= core::kPushBytes,
                      "TerrainPush must match Terrain.hlsl and fit within kPushBytes");

        constexpr VkShaderStageFlags kTerrainPushStages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        constexpr float kDefaultLayerColors[4][4] = {
            { 0.24f, 0.44f, 0.14f, 0.86f }, // Layer 0: grass
            { 0.42f, 0.30f, 0.18f, 0.90f }, // Layer 1: dirt
            { 0.38f, 0.36f, 0.35f, 0.78f }, // Layer 2: rock
            { 0.80f, 0.84f, 0.90f, 0.65f }, // Layer 3: snow
        };

        void Normalize3(float v[3]) noexcept {
            const float lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if (lenSq > 1.0e-12f) {
                const float inv = 1.0f / std::sqrt(lenSq);
                v[0] *= inv;
                v[1] *= inv;
                v[2] *= inv;
            } else {
                v[0] = 0.0f;
                v[1] = 0.0f;
                v[2] = 1.0f;
            }
        }

    } // namespace

    // -------------------------------------------------------------------------
    // GrassPool
    // -------------------------------------------------------------------------

    GrassPool::GrassPool(rhi::Allocator& allocator, core::Frames* frames)
        : m_allocator(&allocator), m_frames(frames) {}

    GrassPool::~GrassPool() {
        Clear();
    }

    Result<GrassTileHandle> GrassPool::AllocateTile(uint32_t maxInstances, const char* label) {
        if (maxInstances == 0u) {
            return Error("GrassPool::AllocateTile: maxInstances must be > 0");
        }

        rhi::BufferDesc instDesc;
        instDesc.size = static_cast<uint64_t>(maxInstances) * sizeof(GrassInstance);
        instDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        instDesc.use = rhi::MemoryUse::CpuToGpu;
        instDesc.name = label ? label : "terrain-grass-instances";

        auto instRes = m_allocator->CreateBuffer(instDesc);
        if (!instRes) {
            return Error(std::format("GrassPool::AllocateTile: {}", instRes.Failure().what),
                         instRes.Failure().code);
        }

        rhi::BufferDesc drawDesc;
        drawDesc.size = sizeof(VkDrawIndirectCommand);
        drawDesc.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        drawDesc.use = rhi::MemoryUse::CpuToGpu;
        drawDesc.name = "terrain-grass-indirect";

        auto drawRes = m_allocator->CreateBuffer(drawDesc);
        if (!drawRes) {
            rhi::Buffer tmp = instRes.Value();
            m_allocator->Destroy(tmp);
            return Error(std::format("GrassPool::AllocateTile: {}", drawRes.Failure().what),
                         drawRes.Failure().code);
        }

        if (drawRes.Value().mapped) {
            const VkDrawIndirectCommand zeroCmd = {};
            std::memcpy(drawRes.Value().mapped, &zeroCmd, sizeof(zeroCmd));
            m_allocator->Flush(drawRes.Value());
        }

        GrassTileBuffer slot;
        slot.instances = instRes.Value();
        slot.drawIndirect = drawRes.Value();
        slot.capacity = maxInstances;
        slot.count = 0u;
        slot.alive = true;

        for (uint32_t i = 0; i < m_tiles.size(); ++i) {
            if (!m_tiles[i].alive) {
                m_tiles[i] = std::move(slot);
                return i;
            }
        }
        const GrassTileHandle handle = static_cast<GrassTileHandle>(m_tiles.size());
        m_tiles.push_back(std::move(slot));
        return handle;
    }

    Result<uint32_t> GrassPool::UploadInstances(GrassTileHandle handle,
                                                std::span<const GrassInstance> instances,
                                                uint32_t verticesPerBlade) {
        if (handle >= m_tiles.size() || !m_tiles[handle].alive) {
            return Error("GrassPool::UploadInstances: invalid handle");
        }
        GrassTileBuffer& slot = m_tiles[handle];
        const uint32_t count = static_cast<uint32_t>((std::min<size_t>)(instances.size(), slot.capacity));
        if (count > 0u && slot.instances.mapped) {
            std::memcpy(slot.instances.mapped, instances.data(), static_cast<size_t>(count) * sizeof(GrassInstance));
            m_allocator->Flush(slot.instances);
        }
        if (slot.drawIndirect.mapped) {
            VkDrawIndirectCommand cmd = {};
            cmd.vertexCount = verticesPerBlade;
            cmd.instanceCount = count;
            cmd.firstVertex = 0u;
            cmd.firstInstance = 0u;
            std::memcpy(slot.drawIndirect.mapped, &cmd, sizeof(cmd));
            m_allocator->Flush(slot.drawIndirect);
        }
        slot.count = count;
        return count;
    }

    void GrassPool::RetireSlot(GrassTileBuffer& slot) {
        if (!slot.alive && !slot.instances.handle && !slot.drawIndirect.handle) {
            return;
        }
        rhi::Buffer inst = slot.instances;
        rhi::Buffer draw = slot.drawIndirect;
        slot.instances = {};
        slot.drawIndirect = {};
        slot.capacity = 0u;
        slot.count = 0u;
        slot.alive = false;

        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [alloc, inst, draw]() mutable {
            if (draw.handle) {
                alloc->Destroy(draw);
            }
            if (inst.handle) {
                alloc->Destroy(inst);
            }
        };

        if (m_frames) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    void GrassPool::FreeTile(GrassTileHandle handle) {
        if (handle < m_tiles.size()) {
            RetireSlot(m_tiles[handle]);
        }
    }

    const GrassTileBuffer* GrassPool::Get(GrassTileHandle handle) const {
        if (handle >= m_tiles.size() || !m_tiles[handle].alive) {
            return nullptr;
        }
        return &m_tiles[handle];
    }

    void GrassPool::Clear() {
        for (GrassTileBuffer& slot : m_tiles) {
            RetireSlot(slot);
        }
        m_tiles.clear();
    }

    uint32_t GrassPool::ActiveCount() const noexcept {
        uint32_t n = 0u;
        for (const GrassTileBuffer& slot : m_tiles) {
            if (slot.alive) {
                ++n;
            }
        }
        return n;
    }

    // -------------------------------------------------------------------------
    // TerrainRenderer
    // -------------------------------------------------------------------------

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

    Result<std::unique_ptr<TerrainRenderer>> TerrainRenderer::Create(rhi::Device& device,
                                                                     rhi::Allocator& allocator,
                                                                     core::Bindless& bindless,
                                                                     core::Frames* frames) {
        std::unique_ptr<TerrainRenderer> tr(new TerrainRenderer());
        tr->m_device = &device;
        tr->m_allocator = &allocator;
        tr->m_bindless = &bindless;
        tr->m_frames = frames;
        tr->m_grassPool = std::make_unique<GrassPool>(allocator, frames);

        core::SamplerKey repeatKey;
        repeatKey.magFilter = VK_FILTER_LINEAR;
        repeatKey.minFilter = VK_FILTER_LINEAR;
        repeatKey.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        repeatKey.addressU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        repeatKey.addressV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        repeatKey.addressW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        repeatKey.anisotropy = 16;
        tr->m_repeatSampler = bindless.Sampler(repeatKey);

        core::SamplerKey clampKey;
        clampKey.magFilter = VK_FILTER_LINEAR;
        clampKey.minFilter = VK_FILTER_LINEAR;
        clampKey.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        clampKey.addressU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        clampKey.addressV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        clampKey.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        clampKey.anisotropy = 1;
        tr->m_clampSampler = bindless.Sampler(clampKey);

        if (tr->m_repeatSampler == core::kNoSlot || tr->m_clampSampler == core::kNoSlot) {
            return Error("TerrainRenderer::Create: failed to allocate bindless samplers");
        }

        const VkDescriptorSetLayout bindlessLayout = bindless.Layout();
        const VkPushConstantRange pushRange = { kTerrainPushStages, 0u, core::kPushBytes };
        VkPipelineLayoutCreateInfo layoutInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1u;
        layoutInfo.pSetLayouts = &bindlessLayout;
        layoutInfo.pushConstantRangeCount = 1u;
        layoutInfo.pPushConstantRanges = &pushRange;

        const VkResult lr = device.Vk().vkCreatePipelineLayout(
            device.Handle(), &layoutInfo, nullptr, &tr->m_pipelineLayout);
        if (lr != VK_SUCCESS || !tr->m_pipelineLayout) {
            return Error(std::format("TerrainRenderer::Create: vkCreatePipelineLayout failed ({})",
                                     static_cast<int>(lr)), lr);
        }

        auto vsRes = tr->CreateShaderModule(kTerrainVs, sizeof(kTerrainVs), "VsTerrain");
        if (!vsRes) {
            return vsRes.Failure();
        }
        tr->m_vsModule = vsRes.Value();

        auto psRes = tr->CreateShaderModule(kTerrainPs, sizeof(kTerrainPs), "PsTerrain");
        if (!psRes) {
            return psRes.Failure();
        }
        tr->m_psModule = psRes.Value();

        rhi::BufferDesc uboDesc;
        uboDesc.size = static_cast<uint64_t>(core::kMaxFramesInFlight) * kFrameUniformsStride;
        uboDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        uboDesc.use = rhi::MemoryUse::CpuToGpu;
        uboDesc.name = "terrain-frame-uniforms";

        auto uboRes = allocator.CreateBuffer(uboDesc);
        if (!uboRes) {
            return Error(std::format("TerrainRenderer::Create: {}", uboRes.Failure().what),
                         uboRes.Failure().code);
        }
        tr->m_frameUniformsBuffer = uboRes.Value();

        return tr;
    }

    TerrainRenderer::~TerrainRenderer() {
        // Clean up any staging buffers for uploads that were never flushed.
        for (PendingUpload& up : m_pendingUploads) {
            if (up.vertexStaging.handle) m_allocator->Destroy(up.vertexStaging);
            if (up.indexStaging.handle) m_allocator->Destroy(up.indexStaging);
            if (up.metaStaging.handle) m_allocator->Destroy(up.metaStaging);
            if (up.alphaStaging.handle) m_allocator->Destroy(up.alphaStaging);
        }
        m_pendingUploads.clear();

        ClearTiles();
        if (m_grassPool) {
            m_grassPool->Clear();
        }

        if (m_allocator && m_frameUniformsBuffer.handle) {
            m_allocator->Destroy(m_frameUniformsBuffer);
        }

        if (!m_device) {
            return;
        }
        const VolkDeviceTable& vk = m_device->Vk();
        VkDevice dev = m_device->Handle();

        for (auto& [key, pipe] : m_pipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        m_pipelines.clear();

        if (m_psModule) {
            vk.vkDestroyShaderModule(dev, m_psModule, nullptr);
        }
        if (m_vsModule) {
            vk.vkDestroyShaderModule(dev, m_vsModule, nullptr);
        }
        if (m_pipelineLayout) {
            vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        }
    }

    Result<TileHandle> TerrainRenderer::UploadTile(const world::AdtTileData& tile, const TileUploadDesc& desc) {
        std::vector<world::TerrainVertex> allVertices(world::kChunksPerTile * world::kVerticesPerChunk);
        std::vector<uint32_t> allIndices;
        allIndices.reserve(world::kChunksPerTile * world::kMaxIndicesPerChunk);

        std::vector<world::TerrainVertex> chunkVerts;
        std::vector<uint32_t> chunkIndices;

        std::array<ChunkDrawMeta, world::kChunksPerTile> metas = {};

        for (uint32_t chunkIdx = 0; chunkIdx < world::kChunksPerTile; ++chunkIdx) {
            ChunkDrawMeta& meta = metas[chunkIdx];
            meta = {};
            meta.vertexOffset = static_cast<int32_t>(chunkIdx * world::kVerticesPerChunk);
            meta.alphaLayer = chunkIdx;
            if (desc.enableHeightBlend) {
                meta.flags |= ChunkMetaFlags::HeightBlend;
            }

            if (!tile.IsChunkValid(chunkIdx)) {
                continue;
            }

            const world::AdtChunkData& ch = tile.chunks[chunkIdx];
            world::BuildChunkMesh(ch, chunkVerts, chunkIndices);

            std::memcpy(allVertices.data() + static_cast<size_t>(chunkIdx) * world::kVerticesPerChunk,
                        chunkVerts.data(),
                        world::kVerticesPerChunk * sizeof(world::TerrainVertex));

            meta.firstIndex = static_cast<uint32_t>(allIndices.size());
            meta.indexCount = static_cast<uint32_t>(chunkIndices.size());
            allIndices.insert(allIndices.end(), chunkIndices.begin(), chunkIndices.end());

            const uint32_t layerCount = std::clamp<uint32_t>(ch.layerCount, 1u, world::kMaxLayersPerChunk);
            meta.layerCount = layerCount;
            for (uint32_t l = 0; l < world::kMaxLayersPerChunk; ++l) {
                const uint32_t texId = (l < ch.layerCount) ? ch.layers[l].textureId : l;
                if (texId < desc.materials.size()) {
                    const TileLayerMaterial& mat = desc.materials[texId];
                    meta.textureSlots[l] = mat.textureSlot;
                    meta.layerTint[l][0] = mat.color[0];
                    meta.layerTint[l][1] = mat.color[1];
                    meta.layerTint[l][2] = mat.color[2];
                    meta.layerTint[l][3] = mat.roughness;
                } else {
                    const uint32_t paletteIdx = texId & 3u;
                    meta.textureSlots[l] = core::kNoSlot;
                    meta.layerTint[l][0] = kDefaultLayerColors[paletteIdx][0];
                    meta.layerTint[l][1] = kDefaultLayerColors[paletteIdx][1];
                    meta.layerTint[l][2] = kDefaultLayerColors[paletteIdx][2];
                    meta.layerTint[l][3] = kDefaultLayerColors[paletteIdx][3];
                }
            }
        }

        if (allIndices.empty()) {
            allIndices.push_back(0u);
        }

        const uint64_t vertexBytes = static_cast<uint64_t>(allVertices.size()) * sizeof(world::TerrainVertex);
        const uint64_t indexBytes = static_cast<uint64_t>(allIndices.size()) * sizeof(uint32_t);
        const uint64_t metaBytes = static_cast<uint64_t>(metas.size()) * sizeof(ChunkDrawMeta);
        const uint64_t alphaBytes = static_cast<uint64_t>(world::kChunksPerTile) * world::kAlphaMapBytes * 4u;

        TerrainTileGpu gpu;
        gpu.tileX = tile.tileX;
        gpu.tileY = tile.tileY;
        gpu.totalIndices = static_cast<uint32_t>(allIndices.size());

        PendingUpload pending;
        pending.vertexBytes = vertexBytes;
        pending.indexBytes = indexBytes;
        pending.metaBytes = metaBytes;

        auto cleanupAll = [&]() {
            if (pending.vertexStaging.handle) m_allocator->Destroy(pending.vertexStaging);
            if (pending.indexStaging.handle) m_allocator->Destroy(pending.indexStaging);
            if (pending.metaStaging.handle) m_allocator->Destroy(pending.metaStaging);
            if (pending.alphaStaging.handle) m_allocator->Destroy(pending.alphaStaging);
            if (gpu.alphaBindlessSlot != core::kNoSlot && m_frames) {
                m_bindless->RemoveImage(gpu.alphaBindlessSlot, *m_frames);
            }
            if (gpu.alphaArrayView) {
                m_device->Vk().vkDestroyImageView(m_device->Handle(), gpu.alphaArrayView, nullptr);
            }
            if (gpu.alphaArrayImage.handle) m_allocator->Destroy(gpu.alphaArrayImage);
            if (gpu.indirectBuffer.handle) m_allocator->Destroy(gpu.indirectBuffer);
            if (gpu.chunkMetaBuffer.handle) m_allocator->Destroy(gpu.chunkMetaBuffer);
            if (gpu.indexBuffer.handle) m_allocator->Destroy(gpu.indexBuffer);
            if (gpu.vertexBuffer.handle) m_allocator->Destroy(gpu.vertexBuffer);
            if (gpu.grassHandle != kInvalidGrassTile) m_grassPool->FreeTile(gpu.grassHandle);
        };

        // 1. Allocate coalesced GpuOnly vertex, index, and ChunkDrawMeta buffers.
        auto makeBuf = [&](uint64_t size, VkBufferUsageFlags usage, rhi::MemoryUse mem, const char* name)
            -> Result<rhi::Buffer> {
            rhi::BufferDesc d;
            d.size = size;
            d.usage = usage;
            d.use = mem;
            d.name = name;
            return m_allocator->CreateBuffer(d);
        };

        auto vbRes = makeBuf(vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             rhi::MemoryUse::GpuOnly, "terrain-tile-vb");
        if (!vbRes) { cleanupAll(); return vbRes.Failure(); }
        gpu.vertexBuffer = vbRes.Value();

        auto ibRes = makeBuf(indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             rhi::MemoryUse::GpuOnly, "terrain-tile-ib");
        if (!ibRes) { cleanupAll(); return ibRes.Failure(); }
        gpu.indexBuffer = ibRes.Value();

        auto mbRes = makeBuf(metaBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             rhi::MemoryUse::GpuOnly, "terrain-tile-chunk-meta");
        if (!mbRes) { cleanupAll(); return mbRes.Failure(); }
        gpu.chunkMetaBuffer = mbRes.Value();

        const uint64_t indirectBytes = static_cast<uint64_t>(core::kMaxFramesInFlight) *
                                       world::kChunksPerTile * sizeof(VkDrawIndexedIndirectCommand);
        auto indRes = makeBuf(indirectBytes, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                              rhi::MemoryUse::CpuToGpu, "terrain-tile-indirect");
        if (!indRes) { cleanupAll(); return indRes.Failure(); }
        gpu.indirectBuffer = indRes.Value();

        // 2. Allocate 256-layer 64x64 RGBA8_UNORM alpha-splat + MCSH shadow array texture & bindless slot.
        rhi::ImageDesc alphaImgDesc;
        alphaImgDesc.type = VK_IMAGE_TYPE_2D;
        alphaImgDesc.format = VK_FORMAT_R8G8B8A8_UNORM;
        alphaImgDesc.width = world::kAlphaMapResolution;
        alphaImgDesc.height = world::kAlphaMapResolution;
        alphaImgDesc.mips = 1u;
        alphaImgDesc.layers = world::kChunksPerTile;
        alphaImgDesc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        alphaImgDesc.name = "terrain-tile-alpha-array";

        auto imgRes = m_allocator->CreateImage(alphaImgDesc);
        if (!imgRes) { cleanupAll(); return imgRes.Failure(); }
        gpu.alphaArrayImage = imgRes.Value();

        VkImageViewCreateInfo viewInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        viewInfo.image = gpu.alphaArrayImage.handle;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
        viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, world::kChunksPerTile };
        const VkResult vr = m_device->Vk().vkCreateImageView(
            m_device->Handle(), &viewInfo, nullptr, &gpu.alphaArrayView);
        if (vr != VK_SUCCESS || !gpu.alphaArrayView) {
            cleanupAll();
            return Error(std::format("TerrainRenderer::UploadTile: vkCreateImageView failed ({})",
                                     static_cast<int>(vr)), vr);
        }

        gpu.alphaBindlessSlot = m_bindless->AddImage(gpu.alphaArrayView);
        if (gpu.alphaBindlessSlot == core::kNoSlot) {
            cleanupAll();
            return Error("TerrainRenderer::UploadTile: bindless image slots exhausted");
        }

        for (ChunkDrawMeta& meta : metas) {
            meta.alphaSlot = gpu.alphaBindlessSlot;
        }
        gpu.chunkMeta = metas;

        // 3. Allocate staging buffers and pack CPU data.
        auto vsRes = makeBuf(vertexBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             rhi::MemoryUse::CpuToGpuSystem, "terrain-vb-stage");
        if (!vsRes) { cleanupAll(); return vsRes.Failure(); }
        pending.vertexStaging = vsRes.Value();

        auto isRes = makeBuf(indexBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             rhi::MemoryUse::CpuToGpuSystem, "terrain-ib-stage");
        if (!isRes) { cleanupAll(); return isRes.Failure(); }
        pending.indexStaging = isRes.Value();

        auto msRes = makeBuf(metaBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             rhi::MemoryUse::CpuToGpuSystem, "terrain-meta-stage");
        if (!msRes) { cleanupAll(); return msRes.Failure(); }
        pending.metaStaging = msRes.Value();

        auto asRes = makeBuf(alphaBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             rhi::MemoryUse::CpuToGpuSystem, "terrain-alpha-stage");
        if (!asRes) { cleanupAll(); return asRes.Failure(); }
        pending.alphaStaging = asRes.Value();

        std::memcpy(pending.vertexStaging.mapped, allVertices.data(), static_cast<size_t>(vertexBytes));
        std::memcpy(pending.indexStaging.mapped, allIndices.data(), static_cast<size_t>(indexBytes));
        std::memcpy(pending.metaStaging.mapped, metas.data(), static_cast<size_t>(metaBytes));

        // Pack 256 layers x 64x64 RGBA8 (R=alpha1, G=alpha2, B=alpha3, A=MCSH lit factor).
        auto* alphaDst = static_cast<uint8_t*>(pending.alphaStaging.mapped);
        for (uint32_t chunkIdx = 0; chunkIdx < world::kChunksPerTile; ++chunkIdx) {
            uint8_t* layerDst = alphaDst + static_cast<size_t>(chunkIdx) * world::kAlphaMapBytes * 4u;
            const world::AdtChunkData& ch = tile.chunks[chunkIdx];
            const bool valid = tile.IsChunkValid(chunkIdx);
            for (uint32_t px = 0; px < world::kAlphaMapBytes; ++px) {
                uint8_t shadowLit = 255u;
                if (valid && ch.hasShadowMap) {
                    const uint32_t byteIdx = px >> 3u;
                    const uint32_t bitIdx = px & 7u;
                    const bool shadowed = ((ch.shadowMap[byteIdx] >> bitIdx) & 1u) != 0u;
                    shadowLit = shadowed ? 0u : 255u;
                }
                layerDst[px * 4u + 0u] = valid ? ch.alphaMaps[0][px] : 0u;
                layerDst[px * 4u + 1u] = valid ? ch.alphaMaps[1][px] : 0u;
                layerDst[px * 4u + 2u] = valid ? ch.alphaMaps[2][px] : 0u;
                layerDst[px * 4u + 3u] = shadowLit;
            }
        }

        m_allocator->Flush(pending.vertexStaging);
        m_allocator->Flush(pending.indexStaging);
        m_allocator->Flush(pending.metaStaging);
        m_allocator->Flush(pending.alphaStaging);

        // 4. Populate 64-byte aligned BoundsSoA for SIMD frustum culling.
        world::BuildTileBoundsSoA(tile, gpu.bounds);

        // 5. Optional GrassPool allocation for this tile.
        if (desc.grassInstanceCapacity > 0u) {
            auto gRes = m_grassPool->AllocateTile(desc.grassInstanceCapacity, "terrain-tile-grass");
            if (!gRes) {
                cleanupAll();
                return gRes.Failure();
            }
            gpu.grassHandle = gRes.Value();
        }

        gpu.alive = true;
        gpu.uploadPending = true;

        TileHandle handle = kInvalidTile;
        for (uint32_t i = 0; i < m_tiles.size(); ++i) {
            if (!m_tiles[i].alive) {
                m_tiles[i] = std::move(gpu);
                handle = i;
                break;
            }
        }
        if (handle == kInvalidTile) {
            handle = static_cast<TileHandle>(m_tiles.size());
            m_tiles.push_back(std::move(gpu));
        }

        pending.tileHandle = handle;
        m_pendingUploads.push_back(pending);
        return handle;
    }

    void TerrainRenderer::DiscardPendingUploadsFor(TileHandle handle) {
        auto it = m_pendingUploads.begin();
        while (it != m_pendingUploads.end()) {
            if (it->tileHandle == handle) {
                if (it->vertexStaging.handle) m_allocator->Destroy(it->vertexStaging);
                if (it->indexStaging.handle) m_allocator->Destroy(it->indexStaging);
                if (it->metaStaging.handle) m_allocator->Destroy(it->metaStaging);
                if (it->alphaStaging.handle) m_allocator->Destroy(it->alphaStaging);
                it = m_pendingUploads.erase(it);
            } else {
                ++it;
            }
        }
    }

    void TerrainRenderer::RetireTile(TerrainTileGpu& tile) {
        if (!tile.alive && !tile.vertexBuffer.handle && !tile.alphaArrayImage.handle) {
            return;
        }
        if (tile.grassHandle != kInvalidGrassTile && m_grassPool) {
            m_grassPool->FreeTile(tile.grassHandle);
            tile.grassHandle = kInvalidGrassTile;
        }
        if (tile.alphaBindlessSlot != core::kNoSlot && m_bindless && m_frames) {
            m_bindless->RemoveImage(tile.alphaBindlessSlot, *m_frames);
        }

        rhi::Buffer vb = tile.vertexBuffer;
        rhi::Buffer ib = tile.indexBuffer;
        rhi::Buffer mb = tile.chunkMetaBuffer;
        rhi::Buffer ind = tile.indirectBuffer;
        rhi::Image img = tile.alphaArrayImage;
        VkImageView view = tile.alphaArrayView;

        tile.vertexBuffer = {};
        tile.indexBuffer = {};
        tile.chunkMetaBuffer = {};
        tile.indirectBuffer = {};
        tile.alphaArrayImage = {};
        tile.alphaArrayView = VK_NULL_HANDLE;
        tile.alphaBindlessSlot = core::kNoSlot;
        tile.bounds.Clear();
        tile.totalIndices = 0u;
        tile.uploadPending = false;
        tile.alive = false;

        rhi::Device* dev = m_device;
        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [dev, alloc, vb, ib, mb, ind, img, view]() mutable {
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
            if (ind.handle) alloc->Destroy(ind);
            if (mb.handle) alloc->Destroy(mb);
            if (ib.handle) alloc->Destroy(ib);
            if (vb.handle) alloc->Destroy(vb);
        };

        if (m_frames) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    void TerrainRenderer::RemoveTile(TileHandle handle) {
        if (handle >= m_tiles.size()) {
            return;
        }
        DiscardPendingUploadsFor(handle);
        RetireTile(m_tiles[handle]);
    }

    void TerrainRenderer::ClearTiles() {
        for (PendingUpload& up : m_pendingUploads) {
            if (up.vertexStaging.handle) m_allocator->Destroy(up.vertexStaging);
            if (up.indexStaging.handle) m_allocator->Destroy(up.indexStaging);
            if (up.metaStaging.handle) m_allocator->Destroy(up.metaStaging);
            if (up.alphaStaging.handle) m_allocator->Destroy(up.alphaStaging);
        }
        m_pendingUploads.clear();

        for (TerrainTileGpu& tile : m_tiles) {
            RetireTile(tile);
        }
        m_tiles.clear();
    }

    const TerrainTileGpu* TerrainRenderer::GetTile(TileHandle handle) const {
        if (handle >= m_tiles.size() || !m_tiles[handle].alive) {
            return nullptr;
        }
        return &m_tiles[handle];
    }

    uint32_t TerrainRenderer::LoadedTileCount() const noexcept {
        uint32_t count = 0u;
        for (const TerrainTileGpu& tile : m_tiles) {
            if (tile.alive) {
                ++count;
            }
        }
        return count;
    }

    void TerrainRenderer::FlushPendingUploads(VkCommandBuffer cmd) {
        if (m_pendingUploads.empty()) {
            return;
        }

        const VolkDeviceTable& vk = m_device->Vk();
        std::vector<VkImageMemoryBarrier2> preImageBarriers;
        std::vector<VkImageMemoryBarrier2> postImageBarriers;
        preImageBarriers.reserve(m_pendingUploads.size());
        postImageBarriers.reserve(m_pendingUploads.size());

        for (const PendingUpload& up : m_pendingUploads) {
            if (up.tileHandle >= m_tiles.size() || !m_tiles[up.tileHandle].alive) {
                continue;
            }
            const TerrainTileGpu& tile = m_tiles[up.tileHandle];
            VkImageMemoryBarrier2 pre = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            pre.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            pre.srcAccessMask = VK_ACCESS_2_NONE;
            pre.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            pre.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre.image = tile.alphaArrayImage.handle;
            pre.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, world::kChunksPerTile };
            preImageBarriers.push_back(pre);
        }

        if (!preImageBarriers.empty()) {
            VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(preImageBarriers.size());
            dep.pImageMemoryBarriers = preImageBarriers.data();
            vk.vkCmdPipelineBarrier2(cmd, &dep);
        }

        for (PendingUpload& up : m_pendingUploads) {
            if (up.tileHandle < m_tiles.size() && m_tiles[up.tileHandle].alive) {
                TerrainTileGpu& tile = m_tiles[up.tileHandle];

                const VkBufferCopy vbCopy = { 0u, 0u, up.vertexBytes };
                const VkBufferCopy ibCopy = { 0u, 0u, up.indexBytes };
                const VkBufferCopy mbCopy = { 0u, 0u, up.metaBytes };
                vk.vkCmdCopyBuffer(cmd, up.vertexStaging.handle, tile.vertexBuffer.handle, 1u, &vbCopy);
                vk.vkCmdCopyBuffer(cmd, up.indexStaging.handle, tile.indexBuffer.handle, 1u, &ibCopy);
                vk.vkCmdCopyBuffer(cmd, up.metaStaging.handle, tile.chunkMetaBuffer.handle, 1u, &mbCopy);

                VkBufferImageCopy imgCopy = {};
                imgCopy.bufferOffset = 0u;
                imgCopy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, world::kChunksPerTile };
                imgCopy.imageExtent = { world::kAlphaMapResolution, world::kAlphaMapResolution, 1u };
                vk.vkCmdCopyBufferToImage(cmd, up.alphaStaging.handle, tile.alphaArrayImage.handle,
                                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &imgCopy);

                VkImageMemoryBarrier2 post = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
                post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                post.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                post.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                post.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post.image = tile.alphaArrayImage.handle;
                post.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, world::kChunksPerTile };
                postImageBarriers.push_back(post);

                tile.uploadPending = false;
            }

            rhi::Allocator* alloc = m_allocator;
            rhi::Buffer vs = up.vertexStaging;
            rhi::Buffer is = up.indexStaging;
            rhi::Buffer ms = up.metaStaging;
            rhi::Buffer as = up.alphaStaging;
            auto retireStaging = [alloc, vs, is, ms, as]() mutable {
                if (as.handle) alloc->Destroy(as);
                if (ms.handle) alloc->Destroy(ms);
                if (is.handle) alloc->Destroy(is);
                if (vs.handle) alloc->Destroy(vs);
            };
            if (m_frames) {
                m_frames->Defer(std::move(retireStaging));
            } else {
                // Without core::Frames, wait idle before releasing staging buffers.
                m_device->Vk().vkDeviceWaitIdle(m_device->Handle());
                retireStaging();
            }
        }
        m_pendingUploads.clear();

        VkMemoryBarrier2 bufBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        bufBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bufBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bufBarrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                                  VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                                  VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        bufBarrier.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                   VK_ACCESS_2_INDEX_READ_BIT |
                                   VK_ACCESS_2_SHADER_READ_BIT;

        VkDependencyInfo postDep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        postDep.memoryBarrierCount = 1u;
        postDep.pMemoryBarriers = &bufBarrier;
        postDep.imageMemoryBarrierCount = static_cast<uint32_t>(postImageBarriers.size());
        postDep.pImageMemoryBarriers = postImageBarriers.data();
        vk.vkCmdPipelineBarrier2(cmd, &postDep);
    }

    Result<uint32_t> TerrainRenderer::AddPass(frame::FrameGraph& graph, const TerrainPassDesc& desc) {
        if (desc.hdrColor == frame::kInvalidTarget ||
            desc.normalRoughness == frame::kInvalidTarget ||
            desc.depthStencil == frame::kInvalidTarget) {
            return Error("TerrainRenderer::AddPass: hdrColor, normalRoughness, and depthStencil targets are required");
        }

        graph.AddPass({
            "terrain-mrt",
            {
                { desc.hdrColor, frame::ResourceUse::WriteColor },
                { desc.normalRoughness, frame::ResourceUse::WriteColor },
                { desc.depthStencil, frame::ResourceUse::WriteDepth },
            },
            [this, desc](const frame::FrameContext& fc) {
                const frame::Target* hdr = fc.targets ? fc.targets->Get(desc.hdrColor) : nullptr;
                const frame::Target* nrm = fc.targets ? fc.targets->Get(desc.normalRoughness) : nullptr;
                const frame::Target* ds = fc.targets ? fc.targets->Get(desc.depthStencil) : nullptr;
                if (!hdr || !nrm || !ds || !hdr->view || !nrm->view || !ds->view) {
                    return;
                }

                // 1. Flush any staged ADT tile uploads before entering dynamic rendering.
                FlushPendingUploads(fc.commands);

                const VkPipeline pipeline = PipelineFor(hdr->desc.format, nrm->desc.format, ds->desc.format);
                if (!pipeline) {
                    return;
                }

                // 2. Upload per-frame uniforms into the ring slot for this frame.
                const uint32_t frameSlotIdx = static_cast<uint32_t>(fc.frameIndex % core::kMaxFramesInFlight);
                const uint64_t uboByteOffset = static_cast<uint64_t>(frameSlotIdx) * kFrameUniformsStride;

                TerrainFrameUniforms ubo;
                std::memcpy(ubo.viewProj, desc.viewProj, sizeof(ubo.viewProj));
                std::memcpy(ubo.view, desc.view, sizeof(ubo.view));
                std::memcpy(ubo.cameraPos, desc.cameraPos, sizeof(ubo.cameraPos));
                ubo.heightBlendSharpness = desc.heightBlendSharpness;
                std::memcpy(ubo.sunDir, desc.sunDir, sizeof(ubo.sunDir));
                Normalize3(ubo.sunDir);
                ubo.sunIntensity = desc.sunIntensity;
                std::memcpy(ubo.sunColor, desc.sunColor, sizeof(ubo.sunColor));
                ubo.ambientIntensity = desc.ambientIntensity;
                std::memcpy(ubo.skyAmbient, desc.skyAmbient, sizeof(ubo.skyAmbient));
                ubo.fogStart = desc.fogStart;
                std::memcpy(ubo.groundAmbient, desc.groundAmbient, sizeof(ubo.groundAmbient));
                ubo.fogEnd = desc.fogEnd;
                std::memcpy(ubo.fogColor, desc.fogColor, sizeof(ubo.fogColor));
                ubo.fogDensity = desc.fogDensity;
                ubo.invScreenWidth = 1.0f / static_cast<float>((std::max)(hdr->desc.width, 1u));
                ubo.invScreenHeight = 1.0f / static_cast<float>((std::max)(hdr->desc.height, 1u));
                ubo.nearZ = desc.nearZ;
                ubo.farZ = desc.farZ;

                if (desc.lightGrid && desc.lightGrid->ActiveLightCount() > 0u) {
                    const frame::LightGridConfig& lgCfg = desc.lightGrid->Config();
                    const frame::SliceParams sp = frame::ComputeSliceParams(desc.nearZ, desc.farZ, lgCfg.slicesZ);
                    ubo.lightGridLightsAddr = desc.lightGrid->LightsAddress();
                    ubo.lightGridHeadersAddr = desc.lightGrid->HeadersAddress();
                    ubo.lightGridIndicesAddr = desc.lightGrid->IndicesAddress();
                    ubo.lightGridTilesX = lgCfg.tilesX;
                    ubo.lightGridTilesY = lgCfg.tilesY;
                    ubo.lightGridSlicesZ = lgCfg.slicesZ;
                    ubo.lightGridActiveLights = desc.lightGrid->ActiveLightCount();
                    ubo.lightGridSliceScale = sp.scale;
                    ubo.lightGridSliceBias = sp.bias;
                }

                if (m_frameUniformsBuffer.mapped) {
                    std::memcpy(static_cast<uint8_t*>(m_frameUniformsBuffer.mapped) + uboByteOffset,
                                &ubo, sizeof(ubo));
                    m_allocator->Flush(m_frameUniformsBuffer);
                }

                // 3. SIMD frustum cull each resident tile's 256 chunks and fill indirect draw buffers.
                const world::Frustum frustum = world::Frustum::FromViewProjection(desc.viewProj);
                TerrainFrameStats stats;
                struct TileDrawBatch {
                    uint32_t tileIdx = 0u;
                    uint32_t drawCount = 0u;
                    uint64_t indirectOffset = 0u;
                };
                std::vector<TileDrawBatch> batches;
                batches.reserve(m_tiles.size());

                const uint64_t indirectSlotStride =
                    static_cast<uint64_t>(world::kChunksPerTile) * sizeof(VkDrawIndexedIndirectCommand);

                for (uint32_t ti = 0; ti < m_tiles.size(); ++ti) {
                    TerrainTileGpu& tile = m_tiles[ti];
                    if (!tile.alive || !tile.indirectBuffer.mapped) {
                        continue;
                    }
                    ++stats.loadedTiles;

                    world::CullVisible(tile.bounds, frustum,
                                       world::VisibilityBits::Visible,
                                       world::VisibilityBits::Culled,
                                       m_cullScratch,
                                       desc.scheduler);
                    stats.testedChunks += m_cullScratch.testedCount;

                    const uint64_t slotOffset = static_cast<uint64_t>(frameSlotIdx) * indirectSlotStride;
                    auto* dstCmds = reinterpret_cast<VkDrawIndexedIndirectCommand*>(
                        static_cast<uint8_t*>(tile.indirectBuffer.mapped) + slotOffset);

                    uint32_t drawCount = 0u;
                    for (uint32_t chunkIdx : m_cullScratch.indices) {
                        if (chunkIdx >= world::kChunksPerTile) {
                            continue;
                        }
                        const ChunkDrawMeta& meta = tile.chunkMeta[chunkIdx];
                        if (meta.indexCount == 0u) {
                            continue;
                        }
                        VkDrawIndexedIndirectCommand& cmd = dstCmds[drawCount++];
                        cmd.indexCount = meta.indexCount;
                        cmd.instanceCount = 1u;
                        cmd.firstIndex = meta.firstIndex;
                        cmd.vertexOffset = meta.vertexOffset;
                        cmd.firstInstance = 0u;
                        stats.drawnTriangles += meta.indexCount / 3u;
                    }

                    if (drawCount > 0u) {
                        m_allocator->Flush(tile.indirectBuffer);
                        stats.visibleChunks += drawCount;
                        batches.push_back({ ti, drawCount, slotOffset });
                    }
                }

                // 4. Begin MRT Vulkan 1.3 Dynamic Rendering pass (hdrColor + normalRoughness + depthStencil).
                const VolkDeviceTable& vk = m_device->Vk();
                const bool hasStencil = frame::FormatHasStencil(ds->desc.format);

                VkRenderingAttachmentInfo colors[2] = {};
                colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[0].imageView = hdr->view;
                colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[0].loadOp = desc.clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[0].clearValue.color = { {
                    desc.clearHdrColor[0], desc.clearHdrColor[1], desc.clearHdrColor[2], desc.clearHdrColor[3]
                } };

                colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[1].imageView = nrm->view;
                colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[1].loadOp = desc.clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[1].clearValue.color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

                VkRenderingAttachmentInfo depthAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                depthAtt.imageView = (hasStencil && ds->depthStencilView) ? ds->depthStencilView : ds->view;
                depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                depthAtt.loadOp = desc.clearDepthStencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depthAtt.clearValue.depthStencil = { desc.clearDepth, desc.clearStencil };

                VkRenderingAttachmentInfo stencilAtt = depthAtt;

                VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                rendering.renderArea = { { 0, 0 }, { hdr->desc.width, hdr->desc.height } };
                rendering.layerCount = 1u;
                rendering.colorAttachmentCount = 2u;
                rendering.pColorAttachments = colors;
                rendering.pDepthAttachment = &depthAtt;
                rendering.pStencilAttachment = hasStencil ? &stencilAtt : nullptr;

                vk.vkCmdBeginRendering(fc.commands, &rendering);

                // 5. Bind pipeline, bindless descriptor set, and Vulkan 1.3 dynamic state (including stencil stamp).
                const VkViewport viewport = {
                    0.0f, 0.0f,
                    static_cast<float>(hdr->desc.width),
                    static_cast<float>(hdr->desc.height),
                    0.0f, 1.0f,
                };
                const VkRect2D scissor = { { 0, 0 }, { hdr->desc.width, hdr->desc.height } };

                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                vk.vkCmdSetViewport(fc.commands, 0u, 1u, &viewport);
                vk.vkCmdSetScissor(fc.commands, 0u, 1u, &scissor);
                vk.vkCmdSetCullMode(fc.commands, desc.cullMode);
                vk.vkCmdSetDepthTestEnable(fc.commands, desc.depthTestEnable ? VK_TRUE : VK_FALSE);
                vk.vkCmdSetDepthWriteEnable(fc.commands, desc.depthWriteEnable ? VK_TRUE : VK_FALSE);

                if (hasStencil) {
                    vk.vkCmdSetStencilTestEnable(fc.commands, VK_TRUE);
                    vk.vkCmdSetStencilOp(fc.commands,
                                         VK_STENCIL_FACE_FRONT_AND_BACK,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_REPLACE,
                                         VK_STENCIL_OP_KEEP,
                                         VK_COMPARE_OP_ALWAYS);
                    vk.vkCmdSetStencilCompareMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilWriteMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilReference(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, desc.stencilCategory & 0xFFu);
                } else {
                    vk.vkCmdSetStencilTestEnable(fc.commands, VK_FALSE);
                    vk.vkCmdSetStencilOp(fc.commands,
                                         VK_STENCIL_FACE_FRONT_AND_BACK,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_KEEP,
                                         VK_COMPARE_OP_ALWAYS);
                    vk.vkCmdSetStencilCompareMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilWriteMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0x00u);
                    vk.vkCmdSetStencilReference(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
                }

                const VkDescriptorSet bindlessSet = m_bindless->Set();
                vk.vkCmdBindDescriptorSets(fc.commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           m_pipelineLayout, 0u, 1u, &bindlessSet, 0u, nullptr);

                const bool multiDraw = m_device->Enabled().multiDrawIndirect;
                const VkDeviceSize vbOffset = 0u;
                const uint64_t frameUniformsAddr = m_frameUniformsBuffer.address + uboByteOffset;

                for (const TileDrawBatch& batch : batches) {
                    const TerrainTileGpu& tile = m_tiles[batch.tileIdx];

                    vk.vkCmdBindVertexBuffers(fc.commands, 0u, 1u, &tile.vertexBuffer.handle, &vbOffset);
                    vk.vkCmdBindIndexBuffer(fc.commands, tile.indexBuffer.handle, 0u, VK_INDEX_TYPE_UINT32);

                    TerrainPush push;
                    push.frameUniformsAddress = frameUniformsAddr;
                    push.chunkMetaAddress = tile.chunkMetaBuffer.address;
                    push.repeatSampler = m_repeatSampler;
                    push.clampSampler = m_clampSampler;
                    push.tileFlags = 0u;
                    vk.vkCmdPushConstants(fc.commands, m_pipelineLayout, kTerrainPushStages,
                                          0u, sizeof(push), &push);

                    if (multiDraw) {
                        vk.vkCmdDrawIndexedIndirect(fc.commands,
                                                    tile.indirectBuffer.handle,
                                                    batch.indirectOffset,
                                                    batch.drawCount,
                                                    sizeof(VkDrawIndexedIndirectCommand));
                        ++stats.indirectDrawCalls;
                    } else {
                        for (uint32_t d = 0u; d < batch.drawCount; ++d) {
                            vk.vkCmdDrawIndexedIndirect(
                                fc.commands,
                                tile.indirectBuffer.handle,
                                batch.indirectOffset + static_cast<uint64_t>(d) * sizeof(VkDrawIndexedIndirectCommand),
                                1u,
                                sizeof(VkDrawIndexedIndirectCommand));
                            ++stats.indirectDrawCalls;
                        }
                    }
                }

                vk.vkCmdEndRendering(fc.commands);
                m_lastStats = stats;
            },
        });

        return 1u;
    }

} // namespace wxl::vulkan::render::terrain
