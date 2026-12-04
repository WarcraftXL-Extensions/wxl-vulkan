// A frame's ring of CPU-written memory (Ring.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Ring.hpp"

#include <algorithm>
#include <format>

namespace wxl::vulkan::render::core {

    Ring::Ring(rhi::Allocator& allocator, uint64_t chunkSize, VkBufferUsageFlags usage, const char* name, rhi::MemoryUse use)
        : m_allocator(allocator), m_chunkSize(chunkSize), m_usage(usage), m_name(name), m_use(use) {
    }

    Ring::~Ring() {
        for (Chunk& chunk : m_chunks) {
            m_allocator.Destroy(chunk.buffer);
        }
    }

    RingSpan Ring::Allocate(uint64_t size, uint64_t alignment) {
        const uint64_t mask = alignment - 1;

        // The current chunk, then the next ones already made, then a new one.
        for (; m_current < m_chunks.size(); m_current++) {
            Chunk& chunk = m_chunks[m_current];
            const uint64_t at = (chunk.head + mask) & ~mask;

            if (at + size <= chunk.buffer.size) {
                chunk.head = at + size;
                m_used += size;
                m_highWater = std::max(m_highWater, m_used);
                m_lastFresh = chunk.fresh;
                RingSpan span;
                span.data = static_cast<uint8_t*>(chunk.buffer.mapped) + at;
                span.buffer = chunk.buffer.handle;
                span.offset = at;
                span.address = chunk.buffer.address + at;
                span.size = size;
                return span;
            }
        }

        rhi::BufferDesc desc;
        desc.size = std::max(m_chunkSize, size + alignment);
        desc.usage = m_usage;
        desc.use = m_use;
        desc.name = m_name;
        Result<rhi::Buffer> buffer = m_allocator.CreateBuffer(desc);

        if (!buffer || !buffer.Value().mapped) {
            return RingSpan();
        }

        m_chunks.push_back({ buffer.Value(), 0 });
        m_current = m_chunks.size() - 1;
        return Allocate(size, alignment);
    }

    void Ring::Reset() {
        for (Chunk& chunk : m_chunks) {
            chunk.head = 0;
            chunk.fresh = false;
        }

        m_current = 0;
        m_used = 0;
    }

    std::string Ring::Locate(VkDeviceAddress address) const {
        for (size_t i = 0; i < m_chunks.size(); i++) {
            const rhi::Buffer& b = m_chunks[i].buffer;
            if (b.address && address >= b.address && address < b.address + b.size) {
                return std::format("{} chunk {} of {} ({} KiB), at {} of it, {} handed out in it", m_name, i, m_chunks.size(), b.size >> 10,
                                   address - b.address, m_chunks[i].head);
            }
        }
        return {};
    }

    uint64_t Ring::Capacity() const {
        uint64_t total = 0;

        for (const Chunk& chunk : m_chunks) {
            total += chunk.buffer.size;
        }

        return total;
    }

} // namespace wxl::vulkan::render::core
