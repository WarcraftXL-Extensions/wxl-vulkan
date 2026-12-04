// A frame's ring of CPU-written memory: constants, immediate geometry, texels on their way to an
// image. One per frame slot; reset when the GPU is done with the slot's frame. Allocation is a pointer
// bump into mapped chunks that keep their device address; a full chunk adds another, never a wait.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_CORE_RING_HPP
#define WXL_VULKAN_RENDER_CORE_RING_HPP

#include <cstdint>
#include <string>
#include <vector>
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::core {

    struct RingSpan {
        void* data = nullptr;      ///< where the CPU writes
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t offset = 0;       ///< in buffer
        VkDeviceAddress address = 0; ///< what a shader reads
        uint64_t size = 0;
    };

    class Ring {
        public:
        /// @p chunkSize: the size of each chunk (a larger request gets a chunk of its own size); @p use: where its
        /// memory lies (the GPU's, seen through the bus, or the system's).
        Ring(rhi::Allocator& allocator, uint64_t chunkSize, VkBufferUsageFlags usage, const char* name,
             rhi::MemoryUse use = rhi::MemoryUse::CpuToGpu);
        ~Ring();
        Ring(const Ring&) = delete;
        Ring& operator=(const Ring&) = delete;

        /// @p size bytes aligned to @p alignment (a power of two). An empty span when memory ran out.
        RingSpan Allocate(uint64_t size, uint64_t alignment = 16);

        /// Every span handed out since the last reset is free again: the GPU is done with them.
        void Reset();

        /// Bytes handed out since the last reset, and the most ever handed out in one frame.
        uint64_t Used() const {
            return m_used;
        }

        uint64_t HighWater() const {
            return m_highWater;
        }

        uint64_t Capacity() const;

        /// Where @p address lies in this ring ("chunk 2 of 3 (32 MiB), at 1234 of it, 512 handed out"), or an
        /// empty string when it is in none of its chunks.
        std::string Locate(VkDeviceAddress address) const;

        /// The chunks made so far (a texel copy that made one paid for its allocation).
        size_t Chunks() const {
            return m_chunks.size();
        }

        /// Whether the last span handed out lies in a chunk made since the last reset (its pages are
        /// touched for the first time).
        bool LastFresh() const {
            return m_lastFresh;
        }

        private:
        struct Chunk {
            rhi::Buffer buffer;
            uint64_t head = 0;
            bool fresh = true;  ///< made since the last reset
        };

        rhi::Allocator& m_allocator;
        uint64_t m_chunkSize;
        VkBufferUsageFlags m_usage;
        const char* m_name;
        rhi::MemoryUse m_use;
        bool m_lastFresh = false;
        std::vector<Chunk> m_chunks;
        size_t m_current = 0;
        uint64_t m_used = 0;
        uint64_t m_highWater = 0;
    };

} // namespace wxl::vulkan::render::core

#endif
