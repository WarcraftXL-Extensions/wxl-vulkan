/// GPU batch table construction and staged model buffer/texture upload for M2AssetCache.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "m2/M2Combiner.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::m2 {

    void M2AssetCache::BuildGpuBatches(const StagedModel& staged,
                                       const GpuM2Model& gpuModel,
                                       std::vector<M2GpuBatch>& outBatches) const {
        outBatches.clear();
        uint32_t totalBatches = 0u;
        for (const GpuM2SkinLod& lod : staged.lods) {
            totalBatches += lod.batchCount;
        }
        outBatches.reserve(totalBatches);

        const auto& m = staged.model;
        for (uint32_t lodIdx = 0u; lodIdx < staged.lods.size(); ++lodIdx) {
            const GpuM2SkinLod& lod = staged.lods[lodIdx];
            for (const vulkan::m2::M2Batch& b : lod.batches) {
                M2GpuBatch gb{};
                gb.submeshIndex = b.submeshIndex;
                gb.skinLodIndex = static_cast<uint16_t>(lodIdx);
                if (b.submeshIndex < lod.submeshes.size()) {
                    const vulkan::m2::M2Submesh& sm = lod.submeshes[b.submeshIndex];
                    gb.indexStart = lod.indexOffset + sm.indexStart;
                    gb.indexCount = sm.indexCount;
                    gb.geosetId   = sm.geosetId;
                }
                if (b.materialIndex < m.materials.size()) {
                    gb.materialFlags = m.materials[b.materialIndex].flags;
                    gb.blendMode     = m.materials[b.materialIndex].blendMode;
                }
                gb.batchFlags    = b.flags;
                gb.priorityPlane = b.priorityPlane;
                gb.textureCount  = (std::min)(b.textureCount, static_cast<uint16_t>(4u));
                gb.colorIndex    = b.colorIndex;
                if (b.transparencyComboIndex < m.texTransparencyLookup.size()) {
                    gb.transparencyIndex = m.texTransparencyLookup[b.transparencyComboIndex];
                }
                if (b.texTransformComboIndex < m.texTransformLookup.size()) {
                    gb.texTransformIndex = m.texTransformLookup[b.texTransformComboIndex];
                }
                for (uint16_t t = 0u; t < gb.textureCount; ++t) {
                    const uint32_t tcIdx = static_cast<uint32_t>(b.texCoordComboIndex) + t;
                    if (tcIdx < m.texUnitLookup.size()) {
                        gb.texCoordSlots[t] = m.texUnitLookup[tcIdx];
                    }
                    const uint32_t tlIdx = static_cast<uint32_t>(b.textureComboIndex) + t;
                    if (tlIdx < m.texLookup.size()) {
                        const uint16_t modelTexIdx = m.texLookup[tlIdx];
                        gb.textureModelIndices[t]  = modelTexIdx;
                        if (modelTexIdx < gpuModel.textures.size()) {
                            gb.textureBindlessSlots[t] = gpuModel.textures[modelTexIdx].bindlessSlot;
                            gb.samplerBindlessSlots[t] = gpuModel.textures[modelTexIdx].samplerSlot;
                        }
                    }
                }

                bool skipBatch = false;
                detail::ResolveBatchCombiner(m, b, gb.blendMode, gb.shaderId, gb.texCoordSlots, skipBatch);
                if (skipBatch) {
                    gb.indexCount = 0u;
                }
                outBatches.push_back(gb);
            }
        }
    }

    bool M2AssetCache::FlushStagedModelUpload(StagedModel& staged,
                                              VkCommandBuffer cmd,
                                              core::Ring& staging,
                                              core::Frames* activeFrames,
                                              FlushResult& result,
                                              bool& anyBufferCopied) {
        if (!staged.ok) {
            m_errors[staged.modelKey] = staged.error;
            {
                std::lock_guard lock(m_mutex);
                m_states[staged.modelKey] = M2AssetState::Failed;
            }
            ++result.modelsFailed;
            return false;
        }
        if (m_models.contains(staged.modelKey)) {
            std::lock_guard lock(m_mutex);
            m_states[staged.modelKey] = M2AssetState::Ready;
            return true;
        }

        auto gpuModel                  = std::make_unique<GpuM2Model>();
        gpuModel->modelKey             = staged.modelKey;
        gpuModel->m2Path               = staged.m2Path;
        gpuModel->boundingSphereRadius = staged.model.boundingSphereRadius;
        gpuModel->globalFlags          = staged.model.globalFlags;
        std::memcpy(gpuModel->boundingBoxMin, staged.model.boundingBoxMin, sizeof(gpuModel->boundingBoxMin));
        std::memcpy(gpuModel->boundingBoxMax, staged.model.boundingBoxMax, sizeof(gpuModel->boundingBoxMax));

        gpuModel->textures.resize(staged.model.textures.size());
        for (size_t i = 0u; i < staged.model.textures.size(); ++i) {
            gpuModel->textures[i].type        = staged.model.textures[i].type;
            gpuModel->textures[i].flags       = staged.model.textures[i].flags;
            gpuModel->textures[i].samplerSlot = GetSamplerSlot(staged.model.textures[i].flags);
        }

        ankerl::unordered_dense::map<uint64_t, uint32_t> modelTexSlots;
        for (const PreparedTextureSlot& slot : staged.staticTextures) {
            if (slot.modelTextureIndex >= gpuModel->textures.size()) {
                continue;
            }
            GpuM2TextureRef& ref = gpuModel->textures[slot.modelTextureIndex];
            ref.textureKey       = slot.textureKey;

            if (auto localIt = modelTexSlots.find(slot.textureKey); localIt != modelTexSlots.end()) {
                ref.bindlessSlot = localIt->second;
                if (auto texIt = m_textures.find(slot.textureKey); texIt != m_textures.end()) {
                    ++texIt->second.refCount;
                    ++m_textureDedupHits;
                }
                continue;
            }
            if (auto texIt = m_textures.find(slot.textureKey); texIt != m_textures.end()) {
                ref.bindlessSlot = texIt->second.bindlessSlot;
                ++texIt->second.refCount;
                ++m_textureDedupHits;
                modelTexSlots.emplace(slot.textureKey, ref.bindlessSlot);
                continue;
            }
            if (slot.loaded) {
                uint32_t bindlessSlot  = core::kNoSlot;
                uint64_t uploadedBytes = 0u;
                if (UploadTexture(cmd, staging, activeFrames, slot.textureKey, slot.blp, bindlessSlot, uploadedBytes)) {
                    ref.bindlessSlot = bindlessSlot;
                    modelTexSlots.emplace(slot.textureKey, bindlessSlot);
                    ++result.texturesUploaded;
                    result.bytesUploaded += uploadedBytes;
                } else {
                    ++m_textureFailures;
                    if (m_firstTextureFailure.empty()) {
                        m_firstTextureFailure = std::format("'{}' (UploadTexture failed)", slot.normalizedPath);
                    }
                }
            } else if (!slot.alreadyResident) {
                ++m_textureFailures;
                if (m_firstTextureFailure.empty()) {
                    m_firstTextureFailure = !slot.failureReason.empty()
                                                ? slot.failureReason
                                                : std::format("'{}' (not loaded)", slot.normalizedPath);
                }
            }
        }

        std::vector<M2GpuBatch> gpuBatches;
        BuildGpuBatches(staged, *gpuModel, gpuBatches);

        const auto&    m       = staged.model;
        const uint64_t vbBytes = static_cast<uint64_t>(m.vertices.size()) * sizeof(vulkan::m2::M2Vertex);
        const uint64_t ibBytes = static_cast<uint64_t>(staged.concatenatedIndices.size()) * sizeof(uint32_t);
        const uint64_t bbBytes = static_cast<uint64_t>(gpuBatches.size()) * sizeof(M2GpuBatch);

        const bool vbOk = UploadBufferGpuOnly(
            cmd, staging, m.vertices.data(), vbBytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            "m2-vertices", gpuModel->vertexBuffer);
        const bool ibOk = vbOk && UploadBufferGpuOnly(
            cmd, staging, staged.concatenatedIndices.data(), ibBytes,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            "m2-indices", gpuModel->indexBuffer);
        const bool bbOk = ibOk && UploadBufferGpuOnly(
            cmd, staging, gpuBatches.data(), bbBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            "m2-batches", gpuModel->batchBuffer);

        if (!bbOk) {
            DestroyModelResources(*gpuModel, activeFrames);
            m_errors[staged.modelKey] = "GPU buffer allocation or staging upload failed";
            {
                std::lock_guard lock(m_mutex);
                m_states[staged.modelKey] = M2AssetState::Failed;
            }
            ++result.modelsFailed;
            return false;
        }

        if (vbBytes > 0u || ibBytes > 0u || bbBytes > 0u) {
            anyBufferCopied = true;
        }

        gpuModel->vertexCount = static_cast<uint32_t>(m.vertices.size());
        gpuModel->indexCount  = static_cast<uint32_t>(staged.concatenatedIndices.size());
        gpuModel->batchCount  = static_cast<uint32_t>(gpuBatches.size());
        gpuModel->gpuBytes    = vbBytes + ibBytes + bbBytes;
        gpuModel->lods        = std::move(staged.lods);
        gpuModel->cpuModel    = std::move(staged.model);
        gpuModel->cpuModel.vertices.clear();
        gpuModel->cpuModel.vertices.shrink_to_fit();
        gpuModel->skeleton    = std::move(staged.skeleton);
        gpuModel->physicsRig  = std::move(staged.physicsRig);
        gpuModel->hasSkeleton = staged.hasSkeleton;
        gpuModel->isAnimated  = staged.isAnimated;

        if (gpuModel->lods.size() > 1u) {
            ++m_modelsWithLods;
            m_totalLodSkins += static_cast<uint32_t>(gpuModel->lods.size() - 1u);
        }
        if (gpuModel->hasSkeleton) {
            ++m_modelsWithSkel;
        }
        m_gpuMeshBytes += gpuModel->gpuBytes;
        result.bytesUploaded += gpuModel->gpuBytes;
        ++result.modelsUploaded;

        const uint64_t key = staged.modelKey;
        m_models.emplace(key, std::move(gpuModel));
        {
            std::lock_guard lock(m_mutex);
            m_states[key] = M2AssetState::Ready;
        }
        return true;
    }

    FlushResult M2AssetCache::FlushPendingUploads(VkCommandBuffer cmd, core::Ring& staging, core::Frames* frames) {
        FlushResult   result;
        core::Frames* activeFrames = frames ? frames : m_defaultFrames;

        DrainReadyAnims();
        result.texturesUploaded += FlushStandaloneTextures(cmd, staging, activeFrames, result.bytesUploaded);

        std::vector<StagedModel> toProcess;
        {
            std::lock_guard lock(m_mutex);
            uint64_t        plannedBytes = 0u;
            while (!m_readyQueue.empty() && toProcess.size() < m_desc.maxModelsPerFlush) {
                const uint64_t nextBytes = m_readyQueue.front().estimatedUploadBytes;
                if (!toProcess.empty() && plannedBytes + nextBytes > m_desc.maxBytesPerFlush) {
                    break;
                }
                plannedBytes += nextBytes;
                toProcess.push_back(std::move(m_readyQueue.front()));
                m_readyQueue.pop_front();
            }
        }

        bool anyBufferCopied = false;
        for (StagedModel& staged : toProcess) {
            FlushStagedModelUpload(staged, cmd, staging, activeFrames, result, anyBufferCopied);
        }

        if (anyBufferCopied) {
            VkMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            barrier.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask  = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                    VK_ACCESS_2_INDEX_READ_BIT |
                                    VK_ACCESS_2_SHADER_READ_BIT;

            VkDependencyInfo dep   = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers    = &barrier;
            m_device->Vk().vkCmdPipelineBarrier2(cmd, &dep);
        }

        return result;
    }

} // namespace wxl::vulkan::render::m2
