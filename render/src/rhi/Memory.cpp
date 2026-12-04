// Device memory through VMA (Memory.hpp). This file also compiles VMA itself, once, with the entry
// points it fetches from the device through volk's loaders.
//
// Vulkan 1.3 RHI / core component.

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1

#include "wxl/vulkan/render/rhi/Memory.hpp"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <vk_mem_alloc.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <format>
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Instance.hpp"

namespace wxl::vulkan::render::rhi {

    Result<std::unique_ptr<Allocator>> Allocator::Create(Instance& instance, Device& device) {
        std::unique_ptr<Allocator> allocator(new Allocator());
        allocator->m_device = &device;

        VmaVulkanFunctions functions = {};
        functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

        VmaAllocatorCreateInfo info = {};
        info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;

        if (device.Enabled().memoryBudget) {
            info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
        }

        info.physicalDevice = device.Adapter().handle;
        info.device = device.Handle();
        info.instance = instance.Handle();
        info.vulkanApiVersion = kFloorApiVersion;
        info.pVulkanFunctions = &functions;

        const VkResult result = vmaCreateAllocator(&info, &allocator->m_allocator);

        if (result != VK_SUCCESS) {
            return Error { std::format("vmaCreateAllocator failed: {}", ResultString(result)), result };
        }

        return allocator;
    }

    Allocator::~Allocator() {
        if (m_allocator) {
            vmaDestroyAllocator(m_allocator);
        }
    }

    Result<Buffer> Allocator::CreateBuffer(const BufferDesc& desc) {
        VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        info.size = desc.size;
        info.usage = desc.usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocation = {};
        allocation.usage = VMA_MEMORY_USAGE_AUTO;

        switch (desc.use) {
            case MemoryUse::GpuOnly:
                allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
                break;
            case MemoryUse::CpuToGpu:
                allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
                break;
            case MemoryUse::CpuToGpuSystem:
                allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
                allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
                break;
            case MemoryUse::GpuToCpu:
                allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
                break;
        }

        Buffer buffer;
        buffer.size = desc.size;
        VmaAllocationInfo allocated = {};
        const VkResult result = vmaCreateBuffer(m_allocator, &info, &allocation, &buffer.handle, &buffer.allocation, &allocated);

        if (result != VK_SUCCESS) {
            return Error { std::format("a buffer of {} bytes ({}) could not be made: {}", desc.size, desc.name ? desc.name : "?", ResultString(result)), result };
        }

        buffer.mapped = allocated.pMappedData;
        VkBufferDeviceAddressInfo address = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
        address.buffer = buffer.handle;
        buffer.address = m_device->Vk().vkGetBufferDeviceAddress(m_device->Handle(), &address);

        if (desc.name) {
            vmaSetAllocationName(m_allocator, buffer.allocation, desc.name);
        }

        return buffer;
    }

    Result<Image> Allocator::CreateImage(const ImageDesc& desc) {
        VkImageCreateInfo info = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.flags = desc.flags;
        info.imageType = desc.type;
        info.format = desc.format;
        info.extent = { desc.width, desc.height, desc.depth };
        info.mipLevels = desc.mips;
        info.arrayLayers = desc.layers;
        info.samples = desc.samples;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = desc.usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo allocation = {};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

        Image image;
        image.format = desc.format;
        image.width = desc.width;
        image.height = desc.height;
        image.mips = desc.mips;
        image.layers = desc.layers;
        const VkResult result = vmaCreateImage(m_allocator, &info, &allocation, &image.handle, &image.allocation, nullptr);

        if (result != VK_SUCCESS) {
            return Error { std::format("an image {}x{} ({}) could not be made: {}", desc.width, desc.height, desc.name ? desc.name : "?", ResultString(result)), result };
        }

        if (desc.name) {
            vmaSetAllocationName(m_allocator, image.allocation, desc.name);
        }

        return image;
    }

    void Allocator::Destroy(Buffer& buffer) {
        if (buffer.handle) {
            vmaDestroyBuffer(m_allocator, buffer.handle, buffer.allocation);
        }

        buffer = Buffer();
    }

    void Allocator::Invalidate(const Buffer& buffer) {
        if (buffer.allocation) {
            vmaInvalidateAllocation(m_allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
        }
    }

    void Allocator::Flush(const Buffer& buffer) {
        if (buffer.allocation) {
            vmaFlushAllocation(m_allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
        }
    }

    void Allocator::Destroy(Image& image) {
        if (image.handle) {
            vmaDestroyImage(m_allocator, image.handle, image.allocation);
        }

        image = Image();
    }

    std::string Allocator::Budget() const {
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
        vmaGetHeapBudgets(m_allocator, budgets);
        const VkPhysicalDeviceMemoryProperties* memory = nullptr;
        vmaGetMemoryProperties(m_allocator, &memory);

        uint64_t used[2] = {};
        uint64_t budget[2] = {};

        for (uint32_t heap = 0; heap < memory->memoryHeapCount; heap++) {
            const uint32_t kind = (memory->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? 0 : 1;
            used[kind] += budgets[heap].usage;
            budget[kind] += budgets[heap].budget;
        }

        return std::format("local {}/{} MiB, system {}/{} MiB", used[0] >> 20, budget[0] >> 20, used[1] >> 20, budget[1] >> 20);
    }

} // namespace wxl::vulkan::render::rhi
