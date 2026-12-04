// SPDX-License-Identifier: GPL-3.0-or-later
// The resources of wxl.host.rhi (wxl/VulkanRhiApi.h) on one switch session's device: buffers and images through the
// renderer's allocator (rhi::Allocator), a bindless set of the plugin's own (core::Bindless: sampled images and
// samplers), the queued uploads, and the resources released by other plugins kept until the GPU is past them.
//
// Made when a session opens (VulkanApis::Attach), destroyed when it ends, with the device idle. Not thread-safe: its
// owner (VulkanApis) locks. The frame calls (FrameBegun, FrameSubmitted) come from the session's thread.

#pragma once

#include "api/HandlePool.hpp"

#include "wxl/VulkanRhiApi.h"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wxl::vulkan::render
{
    class Context;
}

namespace wxl::vulkan::plugin::api
{
    namespace rhi = wxl::vulkan::render::rhi;

    class Resources
    {
    public:
        /// The bindless set made on @p context's device. Null with @p error when the device refuses it.
        static std::unique_ptr<Resources> Create(render::Context& context, std::string& error);

        /// Destroys everything still held: the caller waited for the device to be idle.
        ~Resources();
        Resources(const Resources&)            = delete;
        Resources& operator=(const Resources&) = delete;

        // wxl.host.rhi
        void                 FillNativeHandles(WXL_RhiNativeHandles& out) const;
        WXL_RhiBufferHandle  CreateBuffer(const WXL_RhiBufferDesc& desc);
        void                 DestroyBuffer(WXL_RhiBufferHandle handle);
        WXL_RhiImageHandle   CreateImage(const WXL_RhiImageDesc& desc);
        void                 DestroyImage(WXL_RhiImageHandle handle);
        void*                GetRawBuffer(WXL_RhiBufferHandle handle, uint64_t* outDeviceAddress) const;
        void*                GetRawImage(WXL_RhiImageHandle handle, void** outDefaultView) const;
        WXL_RhiBindlessIndex GetBindlessIndex(uint64_t handleId) const;
        WXL_RhiSamplerHandle GetStockSampler(uint32_t preset, WXL_RhiBindlessIndex* outBindless);
        bool                 UploadBuffer(WXL_RhiBufferHandle dst, uint64_t dstOffset, const void* src, uint64_t byteSize);
        bool                 UploadBlp2Image(const void* bytes, uint32_t byteSize, const char* debugName, WXL_RhiImageHandle& outImage,
                                             WXL_RhiBindlessIndex& outBindless);
        void                 FillMemoryStats(WXL_RhiMemoryStats& out) const;

        /// At a frame's beginning, on @p commands: frees what the GPU is past, then records the queued uploads.
        void FrameBegun(VkCommandBuffer commands);
        /// The frame's submit: what was released or uploaded until now is freed once the GPU reaches @p value.
        void FrameSubmitted(uint64_t value);

        const rhi::Device& Device() const { return *m_device; }

    private:
        struct BufferRecord
        {
            rhi::Buffer buffer;
            uint64_t    bytes = 0;
        };

        struct ImageRecord
        {
            rhi::Image         image;
            VkImageView        view        = VK_NULL_HANDLE;
            VkImageAspectFlags aspect      = VK_IMAGE_ASPECT_COLOR_BIT;
            uint32_t           sampledSlot = render::core::kNoSlot;
            uint64_t           bytes       = 0;
        };

        /// A buffer or an image released, with the timeline value after which it is freed (0: not yet known).
        struct Retired
        {
            uint64_t    after = 0;
            rhi::Buffer buffer;
            rhi::Image  image;
            VkImageView view = VK_NULL_HANDLE;
            uint32_t    slot = render::core::kNoSlot;
            bool        staging = false;
            uint64_t    bytes   = 0;
        };

        /// One queued copy out of a staging buffer of its own.
        struct Upload
        {
            rhi::Buffer                    staging;
            VkBuffer                       dstBuffer = VK_NULL_HANDLE;
            uint64_t                       dstOffset = 0;
            VkImage                        dstImage  = VK_NULL_HANDLE;
            VkImageAspectFlags             aspect    = VK_IMAGE_ASPECT_COLOR_BIT;
            uint32_t                       mips      = 1;
            uint32_t                       layers    = 1;
            std::vector<VkBufferImageCopy> regions;
        };

        Resources() = default;

        uint64_t ImageBytes(VkImage image) const;
        bool     MakeImage(const rhi::ImageDesc& desc, uint32_t bindlessFlags, bool opaque, ImageRecord& out);
        bool     MakeStaging(const void* data, uint64_t bytes, rhi::Buffer& out);
        void     Retire(Retired retired);
        void     Collect(uint64_t completed);
        void     Free(Retired& retired);
        void     RecordUploads(VkCommandBuffer commands);

        render::Context*                                 m_context   = nullptr;
        rhi::Device*                                     m_device    = nullptr;
        rhi::Allocator*                                  m_allocator = nullptr;
        std::unique_ptr<render::core::Bindless>          m_bindless;
        HandlePool<BufferRecord, 1u>                     m_buffers;
        HandlePool<ImageRecord, 2u>                      m_images;
        std::array<uint32_t, WXL_RHI_SAMPLER_COUNT>      m_stockSlots{};
        std::vector<Upload>                              m_uploads;
        std::vector<Retired>                             m_retired;
        uint64_t                                         m_allocatedBytes = 0;
        uint64_t                                         m_stagingBytes   = 0;
        uint64_t                                         m_stagingHigh    = 0;
    };
}
