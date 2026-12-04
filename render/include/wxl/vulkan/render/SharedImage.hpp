// The host's side of the image Wow.exe shows (wxl_docs: host/vulkan-design/presentation.md).
// The host has no window and no swapchain: it draws off screen and hands its image over.
//
// SharedImage (wxl_docs: host/vulkan-design/presentation.md#the-x86-display-device-after-the-switch):
// Wow.exe's small D3D11 device makes a texture shared by NT handle (D3D11_RESOURCE_MISC_SHARED_NTHANDLE) with a
// keyed mutex (…_SHARED_KEYEDMUTEX) on the GPU the host renders on, and duplicates the handle into the host,
// which imports it (VK_KHR_external_memory_win32,
// D3D11_TEXTURE, dedicated allocation: measured "dedicated-only 1" on NVIDIA and AMD GPUs,
// wxl_docs: host/vulkan-design/presentation.md#the-numbers).
// The order between the two GPU queues stays on the GPU (VK_KHR_win32_keyed_mutex): the host's submission takes
// key 0 and gives key 1, the x86 takes key 1 (AcquireSync) and gives key 0. Variant when the GPU has no keyed mutex
// (wxl_docs: host/vulkan-design/hardware.md#floor-and-variants): the x86 makes the texture with
// D3D11_RESOURCE_MISC_SHARED instead, the host waits for its fence, then publishes, and the x86 reads.

#ifndef WXL_VULKAN_RENDER_SHARED_IMAGE_HPP
#define WXL_VULKAN_RENDER_SHARED_IMAGE_HPP

#include <cstdint>
#include <memory>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render {

    struct SharedImageDesc {
        void* ntHandle = nullptr; ///< in this process; the import does not close it (the caller does, once imported)
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat format = VK_FORMAT_B8G8R8A8_UNORM; ///< DXGI_FORMAT_B8G8R8A8_UNORM on the x86's side
        bool keyedMutex = true;                      ///< the texture has a keyed mutex and the device enabled VK_KHR_win32_keyed_mutex
        VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const char* name = "shared image";
    };

    class SharedImage {
        public:
        /// Fails when this GPU cannot import the texture (another GPU's handle: VK_ERROR_INVALID_EXTERNAL_HANDLE).
        static Result<std::unique_ptr<SharedImage>> Import(rhi::Device& device, const SharedImageDesc& desc);

        ~SharedImage();
        SharedImage(const SharedImage&) = delete;
        SharedImage& operator=(const SharedImage&) = delete;

        VkImage Image() const {
            return m_image;
        }

        VkImageView View() const {
            return m_view;
        }

        VkFormat Format() const {
            return m_format;
        }

        uint32_t Width() const {
            return m_width;
        }

        uint32_t Height() const {
            return m_height;
        }

        bool KeyedMutex() const {
            return m_keyedMutex;
        }

        /// Takes the image from the x86's API: ownership from VK_QUEUE_FAMILY_EXTERNAL, its content dropped
        /// (UNDEFINED, the host draws all of it), into @p layout for @p stage and @p access.
        void Acquire(VkCommandBuffer commands, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access) const;

        /// Gives it back after the host's writes (@p layout, @p stage, @p access): GENERAL, ownership to VK_QUEUE_FAMILY_EXTERNAL.
        void Release(VkCommandBuffer commands, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access) const;

        /// To chain to the VkSubmitInfo2 that writes the image (core::Frames::Submit): the keyed mutex taken with
        /// key 0 and given with key 1. Null without the keyed mutex.
        const void* SubmitChain() const;

        private:
        SharedImage() = default;

        rhi::Device* m_device = nullptr;
        VkImage m_image = VK_NULL_HANDLE;
        VkDeviceMemory m_memory = VK_NULL_HANDLE;
        VkImageView m_view = VK_NULL_HANDLE;
        VkFormat m_format = VK_FORMAT_UNDEFINED;
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        bool m_keyedMutex = false;
        VkWin32KeyedMutexAcquireReleaseInfoKHR m_mutex = { VK_STRUCTURE_TYPE_WIN32_KEYED_MUTEX_ACQUIRE_RELEASE_INFO_KHR };
        uint64_t m_acquireKey = 0;
        uint64_t m_releaseKey = 1;
        uint32_t m_timeout = 0xFFFFFFFFu; ///< INFINITE: the host only writes a buffer the x86 gave back
    };

} // namespace wxl::vulkan::render

#endif
