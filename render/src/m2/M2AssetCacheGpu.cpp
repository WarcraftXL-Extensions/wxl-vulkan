/// GPU VMA buffer and texture upload, bindless sampler cache, and deferred destruction for M2AssetCache.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"

#include <cstring>
#include <vector>

namespace wxl::vulkan::render::m2 {

    namespace {

        void TransitionImage(const VolkDeviceTable& vk,
                             VkCommandBuffer cmd,
                             VkImage image,
                             VkImageLayout oldLayout,
                             VkImageLayout newLayout,
                             VkPipelineStageFlags2 srcStage,
                             VkAccessFlags2 srcAccess,
                             VkPipelineStageFlags2 dstStage,
                             VkAccessFlags2 dstAccess,
                             uint32_t mipCount) {
            VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.srcStageMask        = srcStage;
            barrier.srcAccessMask       = srcAccess;
            barrier.dstStageMask        = dstStage;
            barrier.dstAccessMask       = dstAccess;
            barrier.oldLayout           = oldLayout;
            barrier.newLayout           = newLayout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image               = image;
            barrier.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, mipCount, 0u, 1u };

            VkDependencyInfo dep        = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers    = &barrier;
            vk.vkCmdPipelineBarrier2(cmd, &dep);
        }

    } // namespace

    uint32_t M2AssetCache::GetSamplerSlot(uint32_t textureFlags) {
        const uint32_t idx = (textureFlags & (vulkan::m2::M2TextureFlags::WrapX | vulkan::m2::M2TextureFlags::WrapY));
        if (m_samplerSlots[idx] != core::kNoSlot) {
            return m_samplerSlots[idx];
        }
        core::SamplerKey key;
        key.magFilter  = VK_FILTER_LINEAR;
        key.minFilter  = VK_FILTER_LINEAR;
        key.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        key.addressU   = static_cast<uint8_t>((textureFlags & vulkan::m2::M2TextureFlags::WrapX)
                                                  ? VK_SAMPLER_ADDRESS_MODE_REPEAT
                                                  : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        key.addressV   = static_cast<uint8_t>((textureFlags & vulkan::m2::M2TextureFlags::WrapY)
                                                  ? VK_SAMPLER_ADDRESS_MODE_REPEAT
                                                  : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        key.addressW   = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        key.anisotropy = m_anisotropy;
        key.maxLod     = VK_LOD_CLAMP_NONE;
        m_samplerSlots[idx] = m_bindless->Sampler(key);
        return m_samplerSlots[idx];
    }

    bool M2AssetCache::UploadTexture(VkCommandBuffer cmd,
                                     core::Ring& staging,
                                     core::Frames* frames,
                                     uint64_t texKey,
                                     const core::PreparedBlp& blp,
                                     uint32_t& outBindlessSlot,
                                     uint64_t& outUploadedBytes) {
        outBindlessSlot  = core::kNoSlot;
        outUploadedBytes = 0u;
        if (blp.mips.empty() || blp.data.empty()) {
            return false;
        }

        const VolkDeviceTable& vk = m_device->Vk();

        rhi::ImageDesc desc;
        desc.format = blp.format;
        desc.width  = blp.width;
        desc.height = blp.height;
        desc.mips   = static_cast<uint32_t>(blp.mips.size());
        desc.layers = 1u;
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = "m2-static-blp";

        auto imgRes = m_allocator->CreateImage(desc);
        if (!imgRes) {
            return false;
        }
        rhi::Image img = imgRes.Value();

        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = img.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = blp.format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, desc.mips, 0u, 1u };
        VkImageView view    = VK_NULL_HANDLE;
        if (vk.vkCreateImageView(m_device->Handle(), &iv, nullptr, &view) != VK_SUCCESS) {
            m_allocator->Destroy(img);
            return false;
        }

        const uint32_t slot = m_bindless->AddImage(view);
        if (slot == core::kNoSlot) {
            vk.vkDestroyImageView(m_device->Handle(), view, nullptr);
            m_allocator->Destroy(img);
            return false;
        }

        const core::RingSpan sp = staging.Allocate(blp.data.size(), 16u);
        if (!sp.data) {
            if (frames) {
                m_bindless->RemoveImage(slot, *frames);
            }
            vk.vkDestroyImageView(m_device->Handle(), view, nullptr);
            m_allocator->Destroy(img);
            return false;
        }
        std::memcpy(sp.data, blp.data.data(), blp.data.size());

        TransitionImage(vk, cmd, img.handle,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        desc.mips);

        std::vector<VkBufferImageCopy> copies(blp.mips.size());
        for (uint32_t m = 0u; m < blp.mips.size(); ++m) {
            copies[m]                  = {};
            copies[m].bufferOffset     = sp.offset + blp.mips[m].offset;
            copies[m].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u };
            copies[m].imageExtent      = { blp.mips[m].width, blp.mips[m].height, 1u };
        }
        vk.vkCmdCopyBufferToImage(cmd, sp.buffer, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  static_cast<uint32_t>(copies.size()), copies.data());

        TransitionImage(vk, cmd, img.handle,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        desc.mips);

        CachedTexture entry;
        entry.image        = img;
        entry.view         = view;
        entry.bindlessSlot = slot;
        entry.bytes        = blp.data.size();
        entry.refCount     = 1u;
        m_textures.emplace(texKey, entry);
        m_gpuTextureBytes += entry.bytes;
        {
            std::lock_guard lock(m_mutex);
            m_residentTextureKeys.insert(texKey);
        }

        outBindlessSlot  = slot;
        outUploadedBytes = entry.bytes;
        return true;
    }

    bool M2AssetCache::UploadBufferGpuOnly(VkCommandBuffer cmd,
                                           core::Ring& staging,
                                           const void* srcData,
                                           uint64_t sizeBytes,
                                           VkBufferUsageFlags usage,
                                           const char* name,
                                           rhi::Buffer& outBuffer) {
        outBuffer = {};
        if (sizeBytes == 0u || !srcData) {
            return true;
        }

        rhi::BufferDesc desc;
        desc.size  = sizeBytes;
        desc.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        desc.use   = rhi::MemoryUse::GpuOnly;
        desc.name  = name;

        auto bufRes = m_allocator->CreateBuffer(desc);
        if (!bufRes) {
            return false;
        }
        const core::RingSpan sp = staging.Allocate(sizeBytes, 16u);
        if (!sp.data) {
            rhi::Buffer dead = bufRes.Value();
            m_allocator->Destroy(dead);
            return false;
        }
        std::memcpy(sp.data, srcData, static_cast<size_t>(sizeBytes));

        VkBufferCopy copy = {};
        copy.srcOffset    = sp.offset;
        copy.dstOffset    = 0u;
        copy.size         = sizeBytes;
        m_device->Vk().vkCmdCopyBuffer(cmd, sp.buffer, bufRes.Value().handle, 1u, &copy);

        outBuffer = bufRes.Value();
        return true;
    }

    void M2AssetCache::ReleaseTextureRef(uint64_t texKey, core::Frames* frames) {
        if (texKey == 0u) {
            return;
        }
        auto it = m_textures.find(texKey);
        if (it == m_textures.end()) {
            return;
        }
        if (it->second.refCount > 1u) {
            --it->second.refCount;
            return;
        }

        CachedTexture dead = it->second;
        m_gpuTextureBytes  = (m_gpuTextureBytes >= dead.bytes) ? (m_gpuTextureBytes - dead.bytes) : 0u;
        m_textures.erase(it);
        {
            std::lock_guard lock(m_mutex);
            m_residentTextureKeys.erase(texKey);
        }

        if (dead.bindlessSlot != core::kNoSlot && frames) {
            m_bindless->RemoveImage(dead.bindlessSlot, *frames);
        }
        rhi::Device*    dev   = m_device;
        rhi::Allocator* alloc = m_allocator;
        rhi::Image      img   = dead.image;
        VkImageView     view  = dead.view;
        auto destroyFn = [dev, alloc, img, view]() mutable {
            if (view != VK_NULL_HANDLE) {
                dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            }
            if (img.handle != VK_NULL_HANDLE) {
                alloc->Destroy(img);
            }
        };
        if (frames) {
            frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    void M2AssetCache::DestroyModelResources(GpuM2Model& model, core::Frames* frames) {
        for (const GpuM2TextureRef& ref : model.textures) {
            if (ref.bindlessSlot != core::kNoSlot && ref.textureKey != 0u) {
                ReleaseTextureRef(ref.textureKey, frames);
            }
        }
        model.textures.clear();

        rhi::Allocator* alloc = m_allocator;
        rhi::Buffer     vb    = model.vertexBuffer;
        rhi::Buffer     ib    = model.indexBuffer;
        rhi::Buffer     bb    = model.batchBuffer;
        model.vertexBuffer    = {};
        model.indexBuffer     = {};
        model.batchBuffer     = {};

        auto destroyBuffers = [alloc, vb, ib, bb]() mutable {
            if (bb.handle != VK_NULL_HANDLE) alloc->Destroy(bb);
            if (ib.handle != VK_NULL_HANDLE) alloc->Destroy(ib);
            if (vb.handle != VK_NULL_HANDLE) alloc->Destroy(vb);
        };
        if (frames) {
            frames->Defer(std::move(destroyBuffers));
        } else {
            destroyBuffers();
        }
    }

} // namespace wxl::vulkan::render::m2
