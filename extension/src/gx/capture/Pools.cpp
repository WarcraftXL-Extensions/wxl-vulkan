// Pools and buffers (Resources.hpp): a pool's record and its bytes (whole, or as patches against the extension's copy of
// what the host holds), a buffer's record, what is forgotten when a pool dies, and the mirror of the bytes the
// client wrote (s_mirror). It sends nothing to the screen, does not touch textures, and leaves the timing to its callers.

#include "gx/capture/Resources.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/StateDeltas.hpp"
#include "gx/capture/FrameStream.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    void Pool(const void* pool)
    {
        if (reinterpret_cast<uintptr_t>(pool) < 0x10000u || !s_pools.insert(pool).second) return;
        const int32_t size = At<int32_t>(pool, off::kPoolSize);
        cap::PoolRecord record = {};
        record.id     = Id(pool);
        record.target = At<uint32_t>(pool, off::kPoolTarget);
        record.usage  = At<uint32_t>(pool, off::kPoolUsage);
        record.size   = size > 0 ? static_cast<uint32_t>(size) : 0u;
        record.hint   = At<uint32_t>(pool, off::kPoolHint);
        const size_t start = s_out.Begin(cap::kChunkPool);
        s_out.PutRecord(record);
        s_out.End(start);
    }

    void Data(const void* pool, uint32_t offset, uint32_t size, cap::DataSource source, const void* bytes)
    {
        if (!size) return;
        cap::DataRecord record = {};
        record.pool   = Id(pool);
        record.offset = offset;
        record.size   = size;
        record.known  = bytes ? 1u : 0u;
        record.source = source;
        const size_t start = s_out.Begin(cap::kChunkData);
        s_out.PutRecord(record);
        if (bytes) s_out.Put(bytes, size);
        s_out.End(start);

        if (source == cap::kDataWritten) s_stats.bytesWritten += size;
        else if (source == cap::kDataUnknown) s_stats.bytesUnknown += size;
        else s_stats.bytesKnown += size;
    }

    void PoolBytes(const void* pool)
    {
        if (reinterpret_cast<uintptr_t>(pool) < 0x10000u || !s_poolsWhole.insert(pool).second) return;
        const int32_t signedSize = At<int32_t>(pool, off::kPoolSize);
        if (signedSize <= 0) return;
        const uint32_t size        = static_cast<uint32_t>(signedSize);
        const uint32_t usage       = At<uint32_t>(pool, off::kPoolUsage);
        const uint32_t target      = At<uint32_t>(pool, off::kPoolTarget);
        void*          apiSpecific = At<void*>(pool, off::kPoolApiSpecific);

        if (!g_directMode && usage == off::kPoolUsageStatic && apiSpecific)
        {
            void*   data = nullptr;
            HRESULT res  = E_FAIL;
            if (target == off::kPoolTargetVertex)
            {
                res = static_cast<IDirect3DVertexBuffer9*>(apiSpecific)->Lock(0, 0, &data, D3DLOCK_READONLY);
            }
            else
            {
                res = static_cast<IDirect3DIndexBuffer9*>(apiSpecific)->Lock(0, 0, &data, D3DLOCK_READONLY);
            }
            if (SUCCEEDED(res))
            {
                Data(pool, 0, size, data ? cap::kDataReadBack : cap::kDataUnknown, data);
                if (target == off::kPoolTargetVertex) static_cast<IDirect3DVertexBuffer9*>(apiSpecific)->Unlock();
                else static_cast<IDirect3DIndexBuffer9*>(apiSpecific)->Unlock();
                return;
            }
        }

        std::lock_guard<std::mutex> lock(s_stateMutex);
        auto     mirror = s_mirror.find(pool);
        uint32_t at     = 0;
        if (mirror != s_mirror.end() && mirror->second.bytes.size() == size)
        {
            for (const auto& [begin, end] : mirror->second.known)
            {
                if (begin > at) Data(pool, at, begin - at, cap::kDataUnknown, nullptr);
                Data(pool, begin, end - begin, cap::kDataMirror, mirror->second.bytes.data() + begin);
                at = end;
            }
        }
        if (at < size) Data(pool, at, size - at, cap::kDataUnknown, nullptr);
    }

    void Buffer(const void* buf)
    {
        if (!buf) return;
        const void* pool = At<const void*>(buf, off::kBufPool);
        cap::BufferRecord record = {};
        record.id        = Id(buf);
        record.pool      = Id(pool);
        record.itemSize  = At<uint32_t>(buf, off::kBufItemSize);
        record.itemCount = At<uint32_t>(buf, off::kBufItemCount);
        record.size      = At<uint32_t>(buf, off::kBufSize);
        record.index     = At<uint32_t>(buf, off::kBufIndex);

        // The same record at the same epoch: its pool, the pool's bytes and the record are with the host.
        BufferAtDraw& seen = s_bufferAtDraw[(reinterpret_cast<uintptr_t>(buf) >> 4) % std::size(s_bufferAtDraw)];
        if (seen.buf == buf && seen.epoch == s_knownEpoch && std::memcmp(&seen.record, &record, sizeof record) == 0) return;
        Pool(pool);
        PoolBytes(pool);
        struct Remember
        {
            BufferAtDraw&            seen;
            const void*              buf;
            const cap::BufferRecord& record;
            ~Remember() { seen = { buf, s_knownEpoch, record }; }
        } remember{ seen, buf, record };

        std::vector<uint8_t>& last = s_bufs[buf];
        if (last.size() == sizeof(record) && std::memcmp(last.data(), &record, sizeof(record)) == 0) return;

        last.assign(reinterpret_cast<const uint8_t*>(&record), reinterpret_cast<const uint8_t*>(&record) + sizeof(record));
        const size_t start = s_out.Begin(cap::kChunkBuffer);
        s_out.PutRecord(record);
        s_out.End(start);
    }

    /// The buffer records sent for `poolId`: the host drops them with their pool (GxReplay OnDestroyPool), so they
    /// must be sent again at their next draw.
    void ForgetPoolBuffers(uint64_t poolId)
    {
        ++s_knownEpoch;
        std::erase_if(s_bufs, [poolId](const auto& entry) {
            cap::BufferRecord record = {};
            if (entry.second.size() != sizeof(record)) return false;
            std::memcpy(&record, entry.second.data(), sizeof(record));
            return record.pool == poolId;
        });
    }

    /// A pool the host must let go of (released, or made again at another size). Inside a frame the destroy goes
    /// into the frame's chunks at this very point, so it comes before what the frame writes into the pool next
    /// (told at the next frame's start, it would come after, and the host would drop a pool just filled with its
    /// buffers, which the capture never sent again: every draw on a pool made during the session would lose its
    /// geometry from its second frame on). Outside a frame it waits for the next one's start.
    void ForgetPool(const void* pool, bool knownToHost)
    {
        if (!pool) return;
        Unknown(s_pools, pool);
        Unknown(s_poolsWhole, pool);
        ForgetPoolBuffers(Id(pool));
        if (!knownToHost || s_state != State::LiveMirror) return;
        if (s_inFrame)
        {
            const size_t st = s_out.Begin(cap::kChunkDestroyPool);
            s_out.Put64(Id(pool));
            s_out.End(st);
        }
        else
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_liveDestroyedPools.push_back(Id(pool));
        }
    }

    /// With Render.SwitchCaptureDeltas: bytes the client wrote into a pool the host holds whole, over a range the
    /// capture's mirror knows (the host then holds the mirror's bytes there): only the blocks of 64 bytes that differ
    /// go, as a kChunkDataPatch, and into the mirror. The client locks a range and writes part of it (in a capture
    /// bench, 92 % of the bytes "written" were already in the pool). False: nothing written, the caller
    /// sends the range whole (Data) and mirrors it.
    bool PatchWritten(const void* pool, uint32_t index, uint32_t size, const char* data)
    {
        if (!s_fineDeltas || !g_directMode || !data || !size || !s_poolsWhole.contains(pool)) return false;
        std::lock_guard<std::mutex> lock(s_stateMutex);
        auto found = s_mirror.find(pool);
        if (found == s_mirror.end()) return false;
        PoolMirror&   mirror     = found->second;
        const int32_t signedSize = At<int32_t>(pool, off::kPoolSize);
        if (signedSize <= 0 || mirror.bytes.size() != static_cast<uint32_t>(signedSize) || index > mirror.bytes.size() ||
            size > mirror.bytes.size() - index)
            return false;
        auto known = mirror.known.upper_bound(index);
        if (known == mirror.known.begin()) return false;
        --known;
        if (known->first > index || known->second < index + size) return false;

        cap::DataRecord record = {};
        record.pool   = Id(pool);
        record.offset = index;
        record.size   = size;
        record.known  = 1;
        record.source = cap::kDataWritten;
        const size_t start = s_out.Begin(cap::kChunkDataPatch);
        s_out.PutRecord(record);
        const size_t runsAt = s_out.Bytes().size();
        s_out.Put32(0);

        uint8_t*       held = mirror.bytes.data() + index;
        const uint8_t* now  = reinterpret_cast<const uint8_t*>(data);
        uint32_t       runs = 0, sent = 0;
        uint32_t       runStart = 0;
        bool           inRun    = false;
        auto           close    = [&](uint32_t end) {
            const uint32_t length = end - runStart;
            s_out.Put32(runStart);
            s_out.Put32(length);
            s_out.Put(now + runStart, length);
            std::memcpy(held + runStart, now + runStart, length);
            sent += length;
            ++runs;
            inRun = false;
        };
        uint32_t at = 0;
        for (; at + 64 <= size; at += 64)
        {
            const auto* a  = reinterpret_cast<const __m128i*>(held + at);
            const auto* b  = reinterpret_cast<const __m128i*>(now + at);
            const __m128i e = _mm_and_si128(_mm_and_si128(_mm_cmpeq_epi8(_mm_loadu_si128(a), _mm_loadu_si128(b)),
                                                          _mm_cmpeq_epi8(_mm_loadu_si128(a + 1), _mm_loadu_si128(b + 1))),
                                            _mm_and_si128(_mm_cmpeq_epi8(_mm_loadu_si128(a + 2), _mm_loadu_si128(b + 2)),
                                                          _mm_cmpeq_epi8(_mm_loadu_si128(a + 3), _mm_loadu_si128(b + 3))));
            const bool same = _mm_movemask_epi8(e) == 0xFFFF;
            if (!same && !inRun)
            {
                runStart = at;
                inRun    = true;
            }
            else if (same && inRun)
                close(at);
        }
        if (at < size && !Same(held + at, now + at, size - at))
        {
            if (!inRun) runStart = at;
            inRun = true;
            at    = size;
        }
        if (inRun) close(at);
        s_out.Patch32(runsAt, runs);
        s_out.End(start);
        s_stats.bytesWritten += size;
        s_dataSkipped += size - sent;
        return true;
    }

    void MirrorRange(const void* pool, uint32_t begin, uint32_t byteCount, const char* data)
    {
        if (!pool || !data || !byteCount) return;
        const uint32_t usage      = At<uint32_t>(pool, off::kPoolUsage);
        const int32_t  signedSize = At<int32_t>(pool, off::kPoolSize);
        if ((!g_directMode && usage == off::kPoolUsageStatic) || signedSize <= 0) return;

        const uint32_t size = static_cast<uint32_t>(signedSize);
        if (begin >= size) return;

        std::lock_guard<std::mutex> lock(s_stateMutex);
        PoolMirror& mirror = s_mirror[pool];
        if (mirror.bytes.size() != size)
        {
            mirror.bytes.assign(size, 0);
            mirror.known.clear();
        }

        uint32_t end = begin + (byteCount < size - begin ? byteCount : size - begin);
        std::memcpy(mirror.bytes.data() + begin, data, end - begin);

        auto it = mirror.known.upper_bound(begin);
        if (it != mirror.known.begin())
        {
            auto prev = std::prev(it);
            if (prev->second >= begin)
            {
                begin = prev->first;
                end   = end > prev->second ? end : prev->second;
                it    = mirror.known.erase(prev);
            }
        }
        while (it != mirror.known.end() && it->first <= end)
        {
            end = end > it->second ? end : it->second;
            it  = mirror.known.erase(it);
        }
        mirror.known.emplace(begin, end);
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
