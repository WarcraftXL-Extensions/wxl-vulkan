// GrassPool: per-tile grass instance buffers with deferred retirement.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::terrain {

    // -------------------------------------------------------------------------
    // GrassPool
    // -------------------------------------------------------------------------

    GrassPool::GrassPool(rhi::Allocator& allocator, core::Frames* frames)
        : m_allocator(&allocator), m_frames(frames) {}

    GrassPool::~GrassPool() {
        Clear();
    }

    Result<GrassTileHandle> GrassPool::AllocateTile(uint32_t maxInstances, const char* label) {
        if (maxInstances == 0u) {
            return Error("GrassPool::AllocateTile: maxInstances must be > 0");
        }

        rhi::BufferDesc instDesc;
        instDesc.size = static_cast<uint64_t>(maxInstances) * sizeof(GrassInstance);
        instDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        instDesc.use = rhi::MemoryUse::CpuToGpu;
        instDesc.name = label ? label : "terrain-grass-instances";

        auto instRes = m_allocator->CreateBuffer(instDesc);
        if (!instRes) {
            return Error(std::format("GrassPool::AllocateTile: {}", instRes.Failure().what),
                         instRes.Failure().code);
        }

        rhi::BufferDesc drawDesc;
        drawDesc.size = sizeof(VkDrawIndirectCommand);
        drawDesc.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        drawDesc.use = rhi::MemoryUse::CpuToGpu;
        drawDesc.name = "terrain-grass-indirect";

        auto drawRes = m_allocator->CreateBuffer(drawDesc);
        if (!drawRes) {
            rhi::Buffer tmp = instRes.Value();
            m_allocator->Destroy(tmp);
            return Error(std::format("GrassPool::AllocateTile: {}", drawRes.Failure().what),
                         drawRes.Failure().code);
        }

        if (drawRes.Value().mapped) {
            const VkDrawIndirectCommand zeroCmd = {};
            std::memcpy(drawRes.Value().mapped, &zeroCmd, sizeof(zeroCmd));
            m_allocator->Flush(drawRes.Value());
        }

        GrassTileBuffer slot;
        slot.instances = instRes.Value();
        slot.drawIndirect = drawRes.Value();
        slot.capacity = maxInstances;
        slot.count = 0u;
        slot.alive = true;

        for (uint32_t i = 0; i < m_tiles.size(); ++i) {
            if (!m_tiles[i].alive) {
                m_tiles[i] = std::move(slot);
                return i;
            }
        }
        const GrassTileHandle handle = static_cast<GrassTileHandle>(m_tiles.size());
        m_tiles.push_back(std::move(slot));
        return handle;
    }

    Result<uint32_t> GrassPool::UploadInstances(GrassTileHandle handle,
                                                std::span<const GrassInstance> instances,
                                                uint32_t verticesPerBlade) {
        if (handle >= m_tiles.size() || !m_tiles[handle].alive) {
            return Error("GrassPool::UploadInstances: invalid handle");
        }
        GrassTileBuffer& slot = m_tiles[handle];
        const uint32_t count = static_cast<uint32_t>((std::min<size_t>)(instances.size(), slot.capacity));
        if (count > 0u && slot.instances.mapped) {
            std::memcpy(slot.instances.mapped, instances.data(), static_cast<size_t>(count) * sizeof(GrassInstance));
            m_allocator->Flush(slot.instances);
        }
        if (slot.drawIndirect.mapped) {
            VkDrawIndirectCommand cmd = {};
            cmd.vertexCount = verticesPerBlade;
            cmd.instanceCount = count;
            cmd.firstVertex = 0u;
            cmd.firstInstance = 0u;
            std::memcpy(slot.drawIndirect.mapped, &cmd, sizeof(cmd));
            m_allocator->Flush(slot.drawIndirect);
        }
        slot.count = count;
        return count;
    }

    void GrassPool::RetireSlot(GrassTileBuffer& slot) {
        if (!slot.alive && !slot.instances.handle && !slot.drawIndirect.handle) {
            return;
        }
        rhi::Buffer inst = slot.instances;
        rhi::Buffer draw = slot.drawIndirect;
        slot.instances = {};
        slot.drawIndirect = {};
        slot.capacity = 0u;
        slot.count = 0u;
        slot.alive = false;

        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [alloc, inst, draw]() mutable {
            if (draw.handle) {
                alloc->Destroy(draw);
            }
            if (inst.handle) {
                alloc->Destroy(inst);
            }
        };

        if (m_frames) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    void GrassPool::FreeTile(GrassTileHandle handle) {
        if (handle < m_tiles.size()) {
            RetireSlot(m_tiles[handle]);
        }
    }

    const GrassTileBuffer* GrassPool::Get(GrassTileHandle handle) const {
        if (handle >= m_tiles.size() || !m_tiles[handle].alive) {
            return nullptr;
        }
        return &m_tiles[handle];
    }

    void GrassPool::Clear() {
        for (GrassTileBuffer& slot : m_tiles) {
            RetireSlot(slot);
        }
        m_tiles.clear();
    }

    uint32_t GrassPool::ActiveCount() const noexcept {
        uint32_t n = 0u;
        for (const GrassTileBuffer& slot : m_tiles) {
            if (slot.alive) {
                ++n;
            }
        }
        return n;
    }

} // namespace wxl::vulkan::render::terrain
