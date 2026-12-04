// SPDX-License-Identifier: GPL-3.0-or-later
// The resources of wxl.host.rhi on a session's device (Resources.hpp).

#include "api/Resources.hpp"

#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/core/Blp2.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::plugin::api
{
    namespace core = wxl::vulkan::render::core;

    namespace
    {
        /// The bindless set of the plugins: smaller than the replay's own (an estimate, not tuned).
        constexpr uint32_t kBindlessImages   = 4096;
        constexpr uint32_t kBindlessSamplers = 64;
        /// The kind of a sampler's handle (buffers are 1 and images 2, Resources.hpp).
        constexpr uint64_t kSamplerTag = 3ull;

        VkBufferUsageFlags BufferUsage(uint32_t flags)
        {
            // Every buffer can be the target of UploadBuffer.
            VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (flags & WXL_RHI_BUFFER_VERTEX) usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            if (flags & WXL_RHI_BUFFER_INDEX) usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
            if (flags & WXL_RHI_BUFFER_UNIFORM) usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            if (flags & WXL_RHI_BUFFER_STORAGE) usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            if (flags & WXL_RHI_BUFFER_INDIRECT) usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            if (flags & WXL_RHI_BUFFER_TRANSFER_SRC) usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            return usage;
        }

        VkImageUsageFlags ImageUsage(uint32_t flags)
        {
            VkImageUsageFlags usage = 0;
            if (flags & WXL_RHI_IMAGE_SAMPLED) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            if (flags & WXL_RHI_IMAGE_COLOR_ATTACHMENT) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            if (flags & WXL_RHI_IMAGE_DEPTH_STENCIL) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            if (flags & WXL_RHI_IMAGE_STORAGE) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (flags & WXL_RHI_IMAGE_TRANSFER_SRC) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (flags & WXL_RHI_IMAGE_TRANSFER_DST) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            return usage;
        }

        core::SamplerKey StockKey(uint32_t preset)
        {
            core::SamplerKey key;
            const auto clamp = [&key] {
                key.addressU = key.addressV = key.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            };
            const auto nearest = [&key] {
                key.magFilter  = VK_FILTER_NEAREST;
                key.minFilter  = VK_FILTER_NEAREST;
                key.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            };
            switch (preset)
            {
                case WXL_RHI_SAMPLER_LINEAR_CLAMP: clamp(); break;
                case WXL_RHI_SAMPLER_NEAREST_CLAMP: nearest(); clamp(); break;
                case WXL_RHI_SAMPLER_NEAREST_REPEAT: nearest(); break;
                case WXL_RHI_SAMPLER_ANISO16_REPEAT: key.anisotropy = 16; break;
                case WXL_RHI_SAMPLER_SHADOW_COMPARE:
                    clamp();
                    key.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    key.compare    = static_cast<uint8_t>(VK_COMPARE_OP_LESS_OR_EQUAL + 1);
                    break;
                default: break;  // WXL_RHI_SAMPLER_LINEAR_REPEAT: the key's defaults
            }
            return key;
        }
    }

    std::unique_ptr<Resources> Resources::Create(render::Context& context, std::string& error)
    {
        std::unique_ptr<Resources> resources(new Resources());
        resources->m_context   = &context;
        resources->m_device    = &context.Device();
        resources->m_allocator = &context.Allocator();
        core::BindlessDesc desc;
        desc.images   = kBindlessImages;
        desc.samplers = kBindlessSamplers;
        auto bindless = core::Bindless::Create(context.Device(), desc);
        if (!bindless)
        {
            error = bindless.Failure().what;
            return nullptr;
        }
        resources->m_bindless = std::move(bindless.Value());
        resources->m_stockSlots.fill(core::kNoSlot);
        return resources;
    }

    Resources::~Resources()
    {
        for (Upload& upload : m_uploads) m_allocator->Destroy(upload.staging);
        for (Retired& retired : m_retired) Free(retired);
        m_buffers.ForEachLive([this](BufferRecord& record) { m_allocator->Destroy(record.buffer); });
        m_images.ForEachLive([this](ImageRecord& record) {
            Retired retired;
            retired.image = record.image;
            retired.view  = record.view;
            retired.slot  = record.sampledSlot;
            Free(retired);
        });
    }

    void Resources::FillNativeHandles(WXL_RhiNativeHandles& out) const
    {
        out.graphicsQueueFamily    = m_device->GraphicsFamily();
        out.vkInstance             = m_context->Instance().Handle();
        out.vkPhysicalDevice       = m_device->Adapter().handle;
        out.vkDevice               = m_device->Handle();
        out.volkDeviceTable        = &m_device->Vk();
        out.vmaAllocator           = m_allocator->Handle();
        out.graphicsQueue          = m_device->GraphicsQueue();
        out.bindlessSetLayout      = m_bindless->Layout();
        out.bindlessPipelineLayout = m_bindless->PipelineLayout();
        out.bindlessSet            = m_bindless->Set();
    }

    WXL_RhiBufferHandle Resources::CreateBuffer(const WXL_RhiBufferDesc& desc)
    {
        if (desc.structSize < sizeof(WXL_RhiBufferDesc) || desc.byteSize == 0) return { 0ull };
        rhi::BufferDesc bufferDesc;
        bufferDesc.size  = desc.byteSize;
        bufferDesc.usage = BufferUsage(desc.usageFlags);
        bufferDesc.name  = desc.debugName;
        switch (desc.memoryUsage)
        {
            case WXL_RHI_MEMORY_GPU_ONLY: bufferDesc.use = rhi::MemoryUse::GpuOnly; break;
            case WXL_RHI_MEMORY_CPU_TO_GPU: bufferDesc.use = rhi::MemoryUse::CpuToGpu; break;
            case WXL_RHI_MEMORY_GPU_TO_CPU: bufferDesc.use = rhi::MemoryUse::GpuToCpu; break;
            default: return { 0ull };
        }
        auto made = m_allocator->CreateBuffer(bufferDesc);
        if (!made) return { 0ull };
        m_allocatedBytes += desc.byteSize;
        return { m_buffers.Allocate(BufferRecord{ made.Value(), desc.byteSize }) };
    }

    void Resources::DestroyBuffer(WXL_RhiBufferHandle handle)
    {
        BufferRecord record;
        if (!m_buffers.Release(handle.id, record)) return;
        Retired retired;
        retired.buffer = record.buffer;
        retired.bytes  = record.bytes;
        Retire(std::move(retired));
    }

    uint64_t Resources::ImageBytes(VkImage image) const
    {
        VkMemoryRequirements requirements{};
        m_device->Vk().vkGetImageMemoryRequirements(m_device->Handle(), image, &requirements);
        return requirements.size;
    }

    bool Resources::MakeImage(const rhi::ImageDesc& desc, uint32_t bindlessFlags, bool opaque, ImageRecord& out)
    {
        auto made = m_allocator->CreateImage(desc);
        if (!made) return false;
        out.image = made.Value();
        const bool depth = render::frame::FormatHasDepth(desc.format);
        out.aspect       = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        if (depth && render::frame::FormatHasStencil(desc.format)) out.aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image    = out.image.handle;
        view.viewType = desc.type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D
                        : desc.layers > 1             ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                      : VK_IMAGE_VIEW_TYPE_2D;
        view.format   = desc.format;
        if (opaque) view.components.a = VK_COMPONENT_SWIZZLE_ONE;
        // A view of a depth and stencil image is sampled for its depth.
        view.subresourceRange = { depth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT) : out.aspect, 0, desc.mips, 0,
                                  desc.layers };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &view, nullptr, &out.view) != VK_SUCCESS)
        {
            m_allocator->Destroy(out.image);
            return false;
        }
        if ((bindlessFlags & WXL_RHI_BINDLESS_SAMPLED_IMAGE) && (desc.usage & VK_IMAGE_USAGE_SAMPLED_BIT))
            out.sampledSlot = m_bindless->AddImage(out.view);
        out.bytes = ImageBytes(out.image.handle);
        m_allocatedBytes += out.bytes;
        return true;
    }

    WXL_RhiImageHandle Resources::CreateImage(const WXL_RhiImageDesc& desc)
    {
        if (desc.structSize < sizeof(WXL_RhiImageDesc) || desc.width == 0 || desc.height == 0) return { 0ull };
        rhi::ImageDesc imageDesc;
        imageDesc.type    = desc.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        imageDesc.format  = static_cast<VkFormat>(desc.vkFormat);
        imageDesc.width   = desc.width;
        imageDesc.height  = desc.height;
        imageDesc.depth   = (std::max)(desc.depth, 1u);
        imageDesc.mips    = (std::max)(desc.mipLevels, 1u);
        imageDesc.layers  = (std::max)(desc.arrayLayers, 1u);
        imageDesc.samples = static_cast<VkSampleCountFlagBits>(desc.sampleCount ? desc.sampleCount : 1u);
        imageDesc.usage   = ImageUsage(desc.usageFlags);
        imageDesc.name    = desc.debugName;
        ImageRecord record;
        if (!MakeImage(imageDesc, desc.bindlessFlags, false, record)) return { 0ull };
        return { m_images.Allocate(std::move(record)) };
    }

    void Resources::DestroyImage(WXL_RhiImageHandle handle)
    {
        ImageRecord record;
        if (!m_images.Release(handle.id, record)) return;
        Retired retired;
        retired.image = record.image;
        retired.view  = record.view;
        retired.slot  = record.sampledSlot;
        retired.bytes = record.bytes;
        Retire(std::move(retired));
    }

    void* Resources::GetRawBuffer(WXL_RhiBufferHandle handle, uint64_t* outDeviceAddress) const
    {
        const BufferRecord* record = m_buffers.Find(handle.id);
        if (outDeviceAddress) *outDeviceAddress = record ? record->buffer.address : 0ull;
        return record ? record->buffer.handle : nullptr;
    }

    void* Resources::GetRawImage(WXL_RhiImageHandle handle, void** outDefaultView) const
    {
        const ImageRecord* record = m_images.Find(handle.id);
        if (outDefaultView) *outDefaultView = record ? record->view : nullptr;
        return record ? record->image.handle : nullptr;
    }

    WXL_RhiBindlessIndex Resources::GetBindlessIndex(uint64_t handleId) const
    {
        if (const ImageRecord* record = m_images.Find(handleId)) return record->sampledSlot;
        if ((handleId >> 60u) == kSamplerTag) return static_cast<WXL_RhiBindlessIndex>(handleId & 0xFFFFFFFFull);
        // Buffers are read by their device address: no slot.
        return WXL_RHI_INVALID_BINDLESS;
    }

    WXL_RhiSamplerHandle Resources::GetStockSampler(uint32_t preset, WXL_RhiBindlessIndex* outBindless)
    {
        if (outBindless) *outBindless = WXL_RHI_INVALID_BINDLESS;
        if (preset >= WXL_RHI_SAMPLER_COUNT) return { 0ull };
        uint32_t& slot = m_stockSlots[preset];
        if (slot == core::kNoSlot) slot = m_bindless->Sampler(StockKey(preset));
        if (slot == core::kNoSlot) return { 0ull };
        if (outBindless) *outBindless = slot;
        return { (kSamplerTag << 60u) | (1ull << 32u) | slot };
    }

    bool Resources::MakeStaging(const void* data, uint64_t bytes, rhi::Buffer& out)
    {
        rhi::BufferDesc desc;
        desc.size  = bytes;
        desc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        desc.use   = rhi::MemoryUse::CpuToGpu;
        desc.name  = "wxl.host.rhi staging";
        auto made  = m_allocator->CreateBuffer(desc);
        if (!made || !made.Value().mapped) return false;
        out = made.Value();
        std::memcpy(out.mapped, data, static_cast<size_t>(bytes));
        m_allocator->Flush(out);
        m_stagingBytes += bytes;
        m_stagingHigh = (std::max)(m_stagingHigh, m_stagingBytes);
        return true;
    }

    bool Resources::UploadBuffer(WXL_RhiBufferHandle dst, uint64_t dstOffset, const void* src, uint64_t byteSize)
    {
        const BufferRecord* record = m_buffers.Find(dst.id);
        if (!record || !src || byteSize == 0 || dstOffset > record->bytes || byteSize > record->bytes - dstOffset) return false;
        Upload upload;
        if (!MakeStaging(src, byteSize, upload.staging)) return false;
        upload.dstBuffer = record->buffer.handle;
        upload.dstOffset = dstOffset;
        m_uploads.push_back(std::move(upload));
        return true;
    }

    bool Resources::UploadBlp2Image(const void* bytes, uint32_t byteSize, const char* debugName, WXL_RhiImageHandle& outImage,
                                    WXL_RhiBindlessIndex& outBindless)
    {
        outImage    = { 0ull };
        outBindless = WXL_RHI_INVALID_BINDLESS;
        core::PreparedBlp blp;
        if (!bytes || !core::PrepareBlpForGpu(static_cast<const uint8_t*>(bytes), byteSize, blp) || blp.mips.empty() ||
            blp.data.empty())
            return false;
        rhi::ImageDesc desc;
        desc.format = blp.format;
        desc.width  = blp.width;
        desc.height = blp.height;
        desc.mips   = static_cast<uint32_t>(blp.mips.size());
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = debugName;
        ImageRecord record;
        if (!MakeImage(desc, WXL_RHI_BINDLESS_SAMPLED_IMAGE, blp.forceOpaque, record)) return false;
        Upload upload;
        if (!MakeStaging(blp.data.data(), blp.data.size(), upload.staging))
        {
            Retired retired;
            retired.image = record.image;
            retired.view  = record.view;
            retired.slot  = record.sampledSlot;
            retired.bytes = record.bytes;
            Free(retired);
            return false;
        }
        upload.dstImage = record.image.handle;
        upload.mips     = desc.mips;
        for (uint32_t mip = 0; mip < desc.mips; ++mip)
        {
            VkBufferImageCopy region{};
            region.bufferOffset     = blp.mips[mip].offset;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 };
            region.imageExtent      = { blp.mips[mip].width, blp.mips[mip].height, 1 };
            upload.regions.push_back(region);
        }
        m_uploads.push_back(std::move(upload));
        outBindless = record.sampledSlot;
        outImage    = { m_images.Allocate(std::move(record)) };
        return outBindless != WXL_RHI_INVALID_BINDLESS;
    }

    void Resources::FillMemoryStats(WXL_RhiMemoryStats& out) const
    {
        out.liveBuffers           = m_buffers.LiveCount();
        out.liveImages            = m_images.LiveCount();
        out.retiredPending        = static_cast<uint32_t>(m_retired.size());
        out.allocatedBytes        = m_allocatedBytes;
        out.stagingUsedBytes      = m_stagingBytes;
        out.stagingHighWaterBytes = m_stagingHigh;
        out.stagingCapacityBytes  = 0;
    }

    void Resources::Retire(Retired retired) { m_retired.push_back(std::move(retired)); }

    void Resources::Free(Retired& retired)
    {
        const VolkDeviceTable& vk = m_device->Vk();
        if (retired.view) vk.vkDestroyImageView(m_device->Handle(), retired.view, nullptr);
        if (retired.slot != core::kNoSlot) m_bindless->FreeImage(retired.slot);
        if (retired.image.handle) m_allocator->Destroy(retired.image);
        if (retired.buffer.handle) m_allocator->Destroy(retired.buffer);
        uint64_t& counter = retired.staging ? m_stagingBytes : m_allocatedBytes;
        counter -= (std::min)(counter, retired.bytes);
        retired = {};
    }

    void Resources::Collect(uint64_t completed)
    {
        auto done = [completed](const Retired& r) { return r.after != 0 && r.after <= completed; };
        for (Retired& retired : m_retired)
            if (done(retired)) Free(retired);
        m_retired.erase(std::remove_if(m_retired.begin(), m_retired.end(),
                                       [](const Retired& r) { return !r.buffer.handle && !r.image.handle && !r.view; }),
                        m_retired.end());
    }

    void Resources::FrameBegun(VkCommandBuffer commands)
    {
        Collect(m_context->Graphics().Completed());
        RecordUploads(commands);
    }

    void Resources::FrameSubmitted(uint64_t value)
    {
        for (Retired& retired : m_retired)
            if (retired.after == 0) retired.after = value;
    }

    void Resources::RecordUploads(VkCommandBuffer commands)
    {
        if (m_uploads.empty()) return;
        const VolkDeviceTable&             vk = m_device->Vk();
        std::vector<VkImageMemoryBarrier2> before, after;
        for (const Upload& upload : m_uploads)
        {
            if (!upload.dstImage) continue;
            VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.image            = upload.dstImage;
            barrier.subresourceRange = { upload.aspect, 0, upload.mips, 0, upload.layers };
            barrier.srcStageMask     = VK_PIPELINE_STAGE_2_NONE;
            barrier.dstStageMask     = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.dstAccessMask    = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            before.push_back(barrier);
            barrier.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            after.push_back(barrier);
        }
        VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        if (!before.empty())
        {
            dependency.imageMemoryBarrierCount = static_cast<uint32_t>(before.size());
            dependency.pImageMemoryBarriers    = before.data();
            vk.vkCmdPipelineBarrier2(commands, &dependency);
        }
        for (Upload& upload : m_uploads)
        {
            if (upload.dstImage)
                vk.vkCmdCopyBufferToImage(commands, upload.staging.handle, upload.dstImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          static_cast<uint32_t>(upload.regions.size()), upload.regions.data());
            else
            {
                const VkBufferCopy region{ 0, upload.dstOffset, upload.staging.size };
                vk.vkCmdCopyBuffer(commands, upload.staging.handle, upload.dstBuffer, 1, &region);
            }
            Retired retired;
            retired.buffer  = upload.staging;
            retired.staging = true;
            retired.bytes   = upload.staging.size;
            Retire(std::move(retired));
        }
        // The buffers' bytes made visible to every later command; the images left for sampling.
        VkMemoryBarrier2 memory{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        memory.srcStageMask                = VK_PIPELINE_STAGE_2_COPY_BIT;
        memory.srcAccessMask               = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        memory.dstStageMask                = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        memory.dstAccessMask               = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        dependency                         = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dependency.memoryBarrierCount      = 1;
        dependency.pMemoryBarriers         = &memory;
        dependency.imageMemoryBarrierCount = static_cast<uint32_t>(after.size());
        dependency.pImageMemoryBarriers    = after.data();
        vk.vkCmdPipelineBarrier2(commands, &dependency);
        m_uploads.clear();
    }
}
