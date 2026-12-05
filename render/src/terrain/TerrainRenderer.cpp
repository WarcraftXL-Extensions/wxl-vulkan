// Native Vulkan 1.3 ADT Terrain Renderer implementation.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"
#include "terrain/TerrainRendererInternal.hpp"

#include <format>

#include "kTerrainPs.hpp"
#include "kTerrainVs.hpp"

namespace wxl::vulkan::render::terrain {

    using namespace detail;

    // -------------------------------------------------------------------------
    // TerrainRenderer
    // -------------------------------------------------------------------------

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

} // namespace wxl::vulkan::render::terrain
