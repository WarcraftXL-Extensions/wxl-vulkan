// The host's side of the image Wow.exe shows (SharedImage.hpp): imports the D3D11 texture Wow.exe
// shares by NT handle as Vulkan memory bound to one image.

#include "wxl/vulkan/render/SharedImage.hpp"

#include <format>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <vk_mem_alloc.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace wxl::vulkan::render {

    namespace {
        constexpr VkExternalMemoryHandleTypeFlagBits kD3D11Nt = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;

        uint32_t FindType(VkPhysicalDevice gpu, uint32_t bits, VkMemoryPropertyFlags want) {
            VkPhysicalDeviceMemoryProperties memory;
            vkGetPhysicalDeviceMemoryProperties(gpu, &memory);

            for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
                if ((bits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) {
                    return i;
                }
            }

            return UINT32_MAX;
        }

        void ImageBarrier(const VolkDeviceTable& vk, VkCommandBuffer commands, const VkImageMemoryBarrier2& barrier) {
            VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &barrier;
            vk.vkCmdPipelineBarrier2(commands, &dependency);
        }
    }

    Result<std::unique_ptr<SharedImage>> SharedImage::Import(rhi::Device& device, const SharedImageDesc& desc) {
        if (!desc.ntHandle || !desc.width || !desc.height) {
            return Error { "a shared image needs an NT handle and a size", VK_ERROR_INITIALIZATION_FAILED };
        }

        if (desc.keyedMutex && !device.Enabled().win32KeyedMutex) {
            return Error { "a shared image with a keyed mutex on a device without VK_KHR_win32_keyed_mutex", VK_ERROR_EXTENSION_NOT_PRESENT };
        }

        const VolkDeviceTable& vk = device.Vk();
        const VkPhysicalDevice gpu = device.Adapter().handle;

        // Can this GPU import such a texture, with this usage?
        VkPhysicalDeviceExternalImageFormatInfo external = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO };
        external.handleType = kD3D11Nt;
        VkPhysicalDeviceImageFormatInfo2 format = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2 };
        format.pNext = &external;
        format.format = desc.format;
        format.type = VK_IMAGE_TYPE_2D;
        format.tiling = VK_IMAGE_TILING_OPTIMAL;
        format.usage = desc.usage;
        VkExternalImageFormatProperties externalProperties = { VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES };
        VkImageFormatProperties2 properties = { VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 };
        properties.pNext = &externalProperties;
        VkResult result = vkGetPhysicalDeviceImageFormatProperties2(gpu, &format, &properties);
        const VkExternalMemoryFeatureFlags features = externalProperties.externalMemoryProperties.externalMemoryFeatures;

        if (result != VK_SUCCESS || !(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
            return Error { std::format("{} cannot import a D3D11 texture by NT handle with this format and usage ({})", device.Adapter().name,
                                       rhi::ResultString(result)),
                           result == VK_SUCCESS ? VK_ERROR_FORMAT_NOT_SUPPORTED : result };
        }

        if (desc.width > properties.imageFormatProperties.maxExtent.width || desc.height > properties.imageFormatProperties.maxExtent.height) {
            return Error { std::format("a shared image of {}x{} is larger than {} imports", desc.width, desc.height, device.Adapter().name),
                           VK_ERROR_FORMAT_NOT_SUPPORTED };
        }

        std::unique_ptr<SharedImage> image(new SharedImage());
        image->m_device = &device;
        image->m_format = desc.format;
        image->m_width = desc.width;
        image->m_height = desc.height;
        image->m_keyedMutex = desc.keyedMutex;

        VkExternalMemoryImageCreateInfo externalImage = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
        externalImage.handleTypes = kD3D11Nt;
        VkImageCreateInfo info = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.pNext = &externalImage;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = desc.format;
        info.extent = { desc.width, desc.height, 1 };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = desc.usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        result = vk.vkCreateImage(device.Handle(), &info, nullptr, &image->m_image);

        if (result != VK_SUCCESS) {
            return Error { std::format("the shared image ({}) could not be made: {}", desc.name, rhi::ResultString(result)), result };
        }

        VkMemoryWin32HandlePropertiesKHR handleProperties = { VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
        result = vk.vkGetMemoryWin32HandlePropertiesKHR(device.Handle(), kD3D11Nt, desc.ntHandle, &handleProperties);

        if (result != VK_SUCCESS) {
            return Error { std::format("the handle of the shared image ({}) is not one {} can import: {}", desc.name, device.Adapter().name,
                                       rhi::ResultString(result)),
                           result };
        }

        VkMemoryDedicatedRequirements dedicated = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS };
        VkMemoryRequirements2 requirements = { VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
        requirements.pNext = &dedicated;
        VkImageMemoryRequirementsInfo2 requirementsInfo = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2 };
        requirementsInfo.image = image->m_image;
        vk.vkGetImageMemoryRequirements2(device.Handle(), &requirementsInfo, &requirements);
        const uint32_t type = FindType(gpu, requirements.memoryRequirements.memoryTypeBits & handleProperties.memoryTypeBits, 0);

        if (type == UINT32_MAX) {
            return Error { std::format("no memory type of {} fits the shared image ({})", device.Adapter().name, desc.name), VK_ERROR_INVALID_EXTERNAL_HANDLE };
        }

        VkMemoryDedicatedAllocateInfo dedicate = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
        dedicate.image = image->m_image;
        VkImportMemoryWin32HandleInfoKHR import = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
        import.pNext = &dedicate;
        import.handleType = kD3D11Nt;
        import.handle = desc.ntHandle;
        VkMemoryAllocateInfo allocate = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocate.pNext = &import;
        allocate.allocationSize = requirements.memoryRequirements.size;
        allocate.memoryTypeIndex = type;
        result = vk.vkAllocateMemory(device.Handle(), &allocate, nullptr, &image->m_memory);

        if (result != VK_SUCCESS) {
            return Error { std::format("the shared image ({}) could not be imported on {}: {}", desc.name, device.Adapter().name, rhi::ResultString(result)),
                           result };
        }

        result = vk.vkBindImageMemory(device.Handle(), image->m_image, image->m_memory, 0);

        if (result == VK_SUCCESS) {
            VkImageViewCreateInfo view = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view.image = image->m_image;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = desc.format;
            view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            result = vk.vkCreateImageView(device.Handle(), &view, nullptr, &image->m_view);
        }

        if (result != VK_SUCCESS) {
            return Error { std::format("the shared image ({}) could not be bound: {}", desc.name, rhi::ResultString(result)), result };
        }

        if (desc.keyedMutex) {
            VkWin32KeyedMutexAcquireReleaseInfoKHR& mutex = image->m_mutex;
            mutex.acquireCount = 1;
            mutex.pAcquireSyncs = &image->m_memory;
            mutex.pAcquireKeys = &image->m_acquireKey;
            mutex.pAcquireTimeouts = &image->m_timeout;
            mutex.releaseCount = 1;
            mutex.pReleaseSyncs = &image->m_memory;
            mutex.pReleaseKeys = &image->m_releaseKey;
        }

        return image;
    }

    SharedImage::~SharedImage() {
        const VolkDeviceTable& vk = m_device->Vk();

        if (m_view) {
            vk.vkDestroyImageView(m_device->Handle(), m_view, nullptr);
        }

        if (m_image) {
            vk.vkDestroyImage(m_device->Handle(), m_image, nullptr);
        }

        if (m_memory) {
            vk.vkFreeMemory(m_device->Handle(), m_memory, nullptr);
        }
    }

    void SharedImage::Acquire(VkCommandBuffer commands, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access) const {
        VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = stage;
        barrier.dstAccessMask = access;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = layout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        barrier.dstQueueFamilyIndex = m_device->GraphicsFamily();
        barrier.image = m_image;
        barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        ImageBarrier(m_device->Vk(), commands, barrier);
    }

    void SharedImage::Release(VkCommandBuffer commands, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access) const {
        VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = stage;
        barrier.srcAccessMask = access;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.dstAccessMask = VK_ACCESS_2_NONE;
        barrier.oldLayout = layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = m_device->GraphicsFamily();
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        barrier.image = m_image;
        barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        ImageBarrier(m_device->Vk(), commands, barrier);
    }

    const void* SharedImage::SubmitChain() const {
        return m_keyedMutex ? &m_mutex : nullptr;
    }

} // namespace wxl::vulkan::render
