// TerrainRenderer tile upload: CPU staging of ADT tile data and GPU copy recording.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::terrain {

    namespace {

        constexpr float kDefaultLayerColors[4][4] = {
            { 0.24f, 0.44f, 0.14f, 0.86f }, // Layer 0: grass
            { 0.42f, 0.30f, 0.18f, 0.90f }, // Layer 1: dirt
            { 0.38f, 0.36f, 0.35f, 0.78f }, // Layer 2: rock
            { 0.80f, 0.84f, 0.90f, 0.65f }, // Layer 3: snow
        };

    } // namespace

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

} // namespace wxl::vulkan::render::terrain
