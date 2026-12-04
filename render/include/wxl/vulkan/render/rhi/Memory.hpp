// Device memory through the Vulkan Memory Allocator: buffers (with their device address, mapped when
// the CPU writes them) and images. VMA picks the memory type for the GPU at hand: on a machine with
// unified memory or ReBAR, what the CPU writes every frame lands in memory the GPU reads directly.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_RHI_MEMORY_HPP
#define WXL_VULKAN_RENDER_RHI_MEMORY_HPP

#include <cstdint>
#include <memory>
#include <string>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Vulkan.hpp"

VK_DEFINE_HANDLE(VmaAllocator)
VK_DEFINE_HANDLE(VmaAllocation)

namespace wxl::vulkan::render::rhi {

    class Device;
    class Instance;

    enum class MemoryUse {
        GpuOnly,      ///< written by copies or by the GPU, read by the GPU
        CpuToGpu,     ///< written by the CPU in order (rings, uploads), read by the GPU; mapped
        /// Written by the CPU in order into the system's memory, read by the GPU across the bus (a copy's
        /// source); mapped. The CPU's writes do not cross the PCIe link, the GPU's reads do.
        CpuToGpuSystem,
        GpuToCpu,     ///< written by the GPU, read back by the CPU; mapped
    };

    struct BufferDesc {
        uint64_t size = 0;
        VkBufferUsageFlags usage = 0; ///< the device address is added to every buffer
        MemoryUse use = MemoryUse::GpuOnly;
        const char* name = nullptr;
    };

    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        uint64_t size = 0;
        VkDeviceAddress address = 0;
        void* mapped = nullptr; ///< for CpuToGpu and GpuToCpu
    };

    struct ImageDesc {
        VkImageType type = VK_IMAGE_TYPE_2D;
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        uint32_t width = 1;
        uint32_t height = 1;
        uint32_t depth = 1;
        uint32_t mips = 1;
        uint32_t layers = 1;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageCreateFlags flags = 0;
        const char* name = nullptr;
    };

    struct Image {
        VkImage handle = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mips = 0;
        uint32_t layers = 0;
    };

    class Allocator {
        public:
        static Result<std::unique_ptr<Allocator>> Create(Instance& instance, Device& device);

        ~Allocator();
        Allocator(const Allocator&) = delete;
        Allocator& operator=(const Allocator&) = delete;

        Result<Buffer> CreateBuffer(const BufferDesc& desc);
        Result<Image> CreateImage(const ImageDesc& desc);

        /// Frees now. The caller makes sure the GPU no longer uses it (see core::Graveyard).
        void Destroy(Buffer& buffer);
        void Destroy(Image& image);

        /// The CPU's view of a mapped buffer the GPU wrote made current (a host-cached type is not coherent).
        void Invalidate(const Buffer& buffer);

        /// The CPU's writes into a mapped buffer made visible to the GPU (a host-cached type is not coherent).
        void Flush(const Buffer& buffer);

        /// "local 512/12113 MiB, system 40/46753 MiB": usage against budget, per heap kind.
        std::string Budget() const;

        VmaAllocator Handle() const {
            return m_allocator;
        }

        private:
        Allocator() = default;

        Device* m_device = nullptr;
        VmaAllocator m_allocator = nullptr;
    };

} // namespace wxl::vulkan::render::rhi

#endif
