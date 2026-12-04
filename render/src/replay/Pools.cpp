// The stream's vertex and index pools: their buffers, their data records (a stream pool's bytes stay in the frame's
// staging ring), the copies into the pools' own buffers, the barrier that protects them, and their deferred
// destruction.
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnPool(const cap::PoolRecord& rec) {
        const double start = NowUs();
        const bool   ok    = PoolOne(rec);
        m_frameLoading.poolMakeUs += NowUs() - start;
        return ok;
    }

    bool ReplayExecutor::PoolOne(const cap::PoolRecord& rec) {
        auto it = m_pools.find(rec.id);
        if (it != m_pools.end()) {
            if (it->second.record.size == rec.size && it->second.record.target == rec.target &&
                it->second.record.usage == rec.usage) {
                return true;
            }
            RetirePool(std::move(it->second));
            m_pools.erase(it);
            ++m_buffersVersion;
        }
        GpuPool pool;
        pool.record = rec;
        const uint32_t sz = (std::max)(rec.size, 64u);
        pool.cpuMirror.assign(sz, 0);

        rhi::BufferDesc desc;
        desc.size  = sz;
        desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     (rec.target == 0 ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        desc.use   = rhi::MemoryUse::GpuOnly;
        desc.name  = "replay-pool";
        auto res   = m_allocator->CreateBuffer(desc);
        if (!res) {
            m_report.error = std::format("CreateBuffer pool: {}", res.Failure().what);
            return false;
        }
        pool.gpuBuffer = res.Value();
        ++m_frameLoading.poolsMade;
        m_pools.emplace(rec.id, std::move(pool));
        ++m_buffersVersion;
        return true;
    }

    bool ReplayExecutor::OnData(const cap::DataRecord& rec, const uint8_t* bytes) {
        const double start       = NowUs();
        const double flushBefore = m_frameFlushUs;
        const bool   ok          = DataOne(rec, bytes);
        m_frameDataUs += NowUs() - start - (m_frameFlushUs - flushBefore);  // a mid-frame submit has its own figure
        return ok;
    }

    bool ReplayExecutor::OnDataPatch(const cap::DataRecord& rec, uint32_t runs, const uint8_t* bytes, size_t size) {
        const double start       = NowUs();
        const double flushBefore = m_frameFlushUs;
        bool         ok          = true;
        auto         it          = m_pools.find(rec.pool);
        if (it != m_pools.end() && rec.size && rec.offset + static_cast<size_t>(rec.size) <= it->second.cpuMirror.size()) {
            uint8_t* range = it->second.cpuMirror.data() + rec.offset;
            if (!cap::ApplyDataPatch(rec, runs, bytes, size, range)) {
                m_report.error = "chunk DPAT: a run outside its range";
                return false;
            }
            ok = DataOne(rec, range);
        }
        m_frameDataUs += NowUs() - start - (m_frameFlushUs - flushBefore);
        return ok;
    }

    bool ReplayExecutor::DataOne(const cap::DataRecord& rec, const uint8_t* bytes) {
        if (!rec.known || !bytes || !rec.size) {
            return true;
        }
        ++m_frameLoading.dataRecords;
        m_frameLoading.dataBytes += rec.size;
        auto it = m_pools.find(rec.pool);
        if (it == m_pools.end()) {
            return true;
        }
        GpuPool& pool = it->second;
        if (rec.offset + static_cast<size_t>(rec.size) > pool.cpuMirror.size()) {
            Suspect("pool data record past pool end",
                    std::format("pool {:#x} usage {} offset {} + size {} > pool {}", rec.pool, pool.record.usage, rec.offset, rec.size,
                                pool.cpuMirror.size()));
            return true;
        }
        // A steady frame: a static pool holds these bytes already, as it does in the game.
        if (m_steady && (pool.record.usage == 0 || rec.source != cap::kDataWritten)) return true;
        if (bytes != pool.cpuMirror.data() + rec.offset) std::memcpy(pool.cpuMirror.data() + rec.offset, bytes, rec.size);

        // Steady frames take the game's way for stream pools, so that their passes are the game's.
        if ((m_liveMode || m_steady) && pool.record.usage == 2) {
            // A stream pool (the client's Stream_vtx/Stream_idx and the like) is written again before each use,
            // a few hundred times a frame: its bytes stay in the frame's staging ring and the draws bind them
            // there. Copying them into the pool's own buffer would close the render pass and need a
            // barrier each time.
            const core::RingSpan span = m_slot->staging->Allocate(rec.size, 16);
            if (!span.data) {
                m_report.error = "staging ring full (stream data)";
                return false;
            }
            std::memcpy(span.data, bytes, rec.size);
            if (pool.spansSerial != m_frameSerial) {
                pool.spans.clear();
                pool.spansSerial = m_frameSerial;
            }
            pool.spans.push_back({ rec.offset, rec.size, span.buffer, span.offset });
            pool.gpuStale = true;
            if (SlotRingBytes() > (48u << 20)) {
                if (!FlushMidFrame()) return false;
            }
            return true;
        }

        EndRendering();
        PoolWriteBarrier();
        const core::RingSpan span = m_slot->staging->Allocate(rec.size, 16);
        if (!span.data) {
            m_report.error = "staging ring full (pool data)";
            return false;
        }
        std::memcpy(span.data, bytes, rec.size);
        const VkBufferCopy copy = { span.offset, rec.offset, rec.size };
        m_framePoolCopyBytes += rec.size;
        Trail(core::TrailKind::PoolCopy, static_cast<uint32_t>(rec.pool), 0, 0, 0, rec.size);
        m_device->Vk().vkCmdCopyBuffer(m_slot->commands, span.buffer, pool.gpuBuffer.handle, 1, &copy);
        m_gapBits |= kGapPoolCopy;
        m_bufferBarrierNeeded = true;
        if (m_liveMode && m_slot && SlotRingBytes() > (48u << 20)) {
            if (!FlushMidFrame()) return false;
        }
        return true;
    }

    bool ReplayExecutor::PoolSource(GpuPool& pool, uint32_t index, uint32_t bytes, VkBuffer& buffer, VkDeviceSize& offset) {
        if (pool.spansSerial == m_frameSerial) {
            const uint32_t end = index + (bytes ? bytes : 1u);
            for (auto it = pool.spans.rbegin(); it != pool.spans.rend(); ++it) {
                if (it->offset <= index && end <= it->offset + it->size) {
                    buffer = it->buffer;
                    offset = it->at + (index - it->offset);
                    return true;
                }
            }
        }
        if (pool.gpuStale) {
            EndRendering();
            PoolWriteBarrier();
            const uint32_t       size = static_cast<uint32_t>(pool.cpuMirror.size());
            const core::RingSpan span = m_slot->staging->Allocate(size, 16);
            if (!span.data) {
                m_report.error = "staging ring full (stream pool refresh)";
                return false;
            }
            std::memcpy(span.data, pool.cpuMirror.data(), size);
            const VkBufferCopy copy = { span.offset, 0, size };
            m_framePoolCopyBytes += size;
            Trail(core::TrailKind::PoolCopy, static_cast<uint32_t>(pool.record.id), 1, 0, 0, size);
            m_device->Vk().vkCmdCopyBuffer(m_slot->commands, span.buffer, pool.gpuBuffer.handle, 1, &copy);
            m_gapBits |= kGapPoolCopy;
            BufferTransferBarrier(m_device->Vk(), m_slot->commands);
            ++m_frameBufferBarriers;
            pool.gpuStale = false;
        }
        buffer = pool.gpuBuffer.handle;
        offset = index;
        return true;
    }

    bool ReplayExecutor::OnDestroyPool(uint64_t poolId) {
        auto it = m_pools.find(poolId);
        if (it != m_pools.end()) {
            RetirePool(std::move(it->second));
            m_pools.erase(it);
        }
        std::erase_if(m_buffers, [poolId](const auto& b) { return b.second.pool == poolId; });
        ++m_buffersVersion;
        return true;
    }

    void ReplayExecutor::PoolWriteBarrier() {
        if (!m_poolsReadSinceBarrier) return;
        VkMemoryBarrier2 b = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        b.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &b;
        m_device->Vk().vkCmdPipelineBarrier2(m_slot->commands, &dep);
        m_poolsReadSinceBarrier = false;
    }

    void ReplayExecutor::RetirePool(GpuPool&& pool) {
        if (!pool.gpuBuffer.handle || !m_allocator) return;
        rhi::Buffer     buf   = pool.gpuBuffer;
        pool.gpuBuffer        = {};
        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [alloc, buf]() mutable { alloc->Destroy(buf); };
        if (m_frames && m_slot) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

} // namespace wxl::vulkan::render::replay
