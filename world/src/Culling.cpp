// SIMD frustum & shadow cascade culling implementation.

#include "wxl/vulkan/world/Culling.hpp"

#include "wxl/HostPluginApi.h"
#include "wxl/host/kernels/Kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::world {

    namespace {

        constexpr size_t kChunkAlign = 64u;

        /// Runs body(start, end) over [0, count) as one task set of the host scheduler, and waits for it. The calling thread
        /// runs the whole range when the scheduler refuses the set (it is stopping).
        template <class Body>
        void RunTaskSet(const WXL_HostSchedulerApi& tasks, uint32_t count, Body& body) {
            struct Thunk {
                static void __cdecl Run(void* user, uint32_t start, uint32_t end, uint32_t /*threadIndex*/) {
                    (*static_cast<Body*>(user))(start, end);
                }
            };
            if (WXL_HostTaskSet* set = tasks.Submit(&Thunk::Run, &body, count, 1u)) {
                tasks.Wait(set);
            } else {
                body(0u, count);
            }
        }

        size_t AlignUp(size_t value, size_t alignment) noexcept {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }

        void NormalizePlanes(Frustum& f) noexcept {
            for (uint32_t p = 0; p < kFrustumPlaneCount; ++p) {
                const float lenSq = f.nx[p] * f.nx[p] + f.ny[p] * f.ny[p] + f.nz[p] * f.nz[p];
                if (lenSq > 1.0e-24f) {
                    const float invLen = 1.0f / std::sqrt(lenSq);
                    f.nx[p] *= invLen;
                    f.ny[p] *= invLen;
                    f.nz[p] *= invLen;
                    f.d[p]  *= invLen;
                }
            }
        }

        /// Culls a contiguous slice [begin, begin + len) of BoundsSoA against one frustum and flag mask,
        /// writing global BoundsSoA indices to @p outIdx and matching EntityHandles to @p outEnt.
        /// Both buffers must have capacity for at least @p len elements.
        size_t CullSlice(const BoundsSoA& bounds,
                         const Frustum& frustum,
                         uint32_t requiredLayerMask,
                         uint32_t excludeFlags,
                         size_t begin,
                         size_t len,
                         uint32_t* outIdx,
                         EntityHandle* outEnt) noexcept {
            const size_t hitCount = wxl::host::kernels::CullFrustumIndices(
                frustum.nx, frustum.ny, frustum.nz, frustum.d,
                bounds.minX.data() + begin, bounds.minY.data() + begin, bounds.minZ.data() + begin,
                bounds.maxX.data() + begin, bounds.maxY.data() + begin, bounds.maxZ.data() + begin,
                len, outIdx);

            const EntityHandle* const entBase = bounds.entities.data() + begin;
            const uint32_t base32 = static_cast<uint32_t>(begin);

            if (requiredLayerMask == 0u && excludeFlags == 0u) {
                for (size_t k = 0; k < hitCount; ++k) {
                    const uint32_t localIdx = outIdx[k];
                    outIdx[k] = base32 + localIdx;
                    outEnt[k] = entBase[localIdx];
                }
                return hitCount;
            }

            const uint32_t* const flagBase = bounds.flags.data() + begin;
            size_t dst = 0;
            for (size_t k = 0; k < hitCount; ++k) {
                const uint32_t localIdx = outIdx[k];
                const uint32_t f        = flagBase[localIdx];
                if (((f & requiredLayerMask) == requiredLayerMask) & ((f & excludeFlags) == 0u)) {
                    outIdx[dst] = base32 + localIdx;
                    outEnt[dst] = entBase[localIdx];
                    ++dst;
                }
            }
            return dst;
        }

        struct ThreadScratch {
            std::vector<uint32_t>     indices;
            std::vector<EntityHandle> entities;

            void EnsureCapacity(size_t n) {
                if (indices.size() < n) {
                    indices.resize(n);
                }
                if (entities.size() < n) {
                    entities.resize(n);
                }
            }
        };

        ThreadScratch& GetThreadScratch() {
            thread_local ThreadScratch scratch;
            return scratch;
        }

    } // namespace

    Frustum Frustum::FromViewProjection(const float viewProj[16], bool normalize) noexcept {
        // Row-major matrix with row-vector multiplication: clip = (x, y, z, 1) * viewProj.
        // Column j is { m[j], m[4+j], m[8+j], m[12+j] }.
        // Direct3D / Vulkan [0, 1] clip volume: -w <= x <= w, -w <= y <= w, 0 <= z <= w.
        const float* m = viewProj;
        Frustum f;

        // Left: clip.w + clip.x >= 0
        f.nx[0] = m[3]  + m[0];
        f.ny[0] = m[7]  + m[4];
        f.nz[0] = m[11] + m[8];
        f.d[0]  = m[15] + m[12];

        // Right: clip.w - clip.x >= 0
        f.nx[1] = m[3]  - m[0];
        f.ny[1] = m[7]  - m[4];
        f.nz[1] = m[11] - m[8];
        f.d[1]  = m[15] - m[12];

        // Bottom: clip.w + clip.y >= 0
        f.nx[2] = m[3]  + m[1];
        f.ny[2] = m[7]  + m[5];
        f.nz[2] = m[11] + m[9];
        f.d[2]  = m[15] + m[13];

        // Top: clip.w - clip.y >= 0
        f.nx[3] = m[3]  - m[1];
        f.ny[3] = m[7]  - m[5];
        f.nz[3] = m[11] - m[9];
        f.d[3]  = m[15] - m[13];

        // Near (D3D [0, 1]): clip.z >= 0
        f.nx[4] = m[2];
        f.ny[4] = m[6];
        f.nz[4] = m[10];
        f.d[4]  = m[14];

        // Far (D3D [0, 1]): clip.w - clip.z >= 0
        f.nx[5] = m[3]  - m[2];
        f.ny[5] = m[7]  - m[6];
        f.nz[5] = m[11] - m[10];
        f.d[5]  = m[15] - m[14];

        if (normalize) {
            NormalizePlanes(f);
        }
        return f;
    }

    Frustum Frustum::FromPlanes(const float planes[kFrustumPlaneCount][4], bool normalize) noexcept {
        Frustum f;
        for (uint32_t p = 0; p < kFrustumPlaneCount; ++p) {
            f.nx[p] = planes[p][0];
            f.ny[p] = planes[p][1];
            f.nz[p] = planes[p][2];
            f.d[p]  = planes[p][3];
        }
        if (normalize) {
            NormalizePlanes(f);
        }
        return f;
    }

    Frustum Frustum::FromPlanes(const float nx[kFrustumPlaneCount],
                                const float ny[kFrustumPlaneCount],
                                const float nz[kFrustumPlaneCount],
                                const float d[kFrustumPlaneCount],
                                bool normalize) noexcept {
        Frustum f;
        for (uint32_t p = 0; p < kFrustumPlaneCount; ++p) {
            f.nx[p] = nx[p];
            f.ny[p] = ny[p];
            f.nz[p] = nz[p];
            f.d[p]  = d[p];
        }
        if (normalize) {
            NormalizePlanes(f);
        }
        return f;
    }

    void CullVisible(const BoundsSoA& bounds,
                     const Frustum& frustum,
                     uint32_t requiredLayerMask,
                     uint32_t excludeFlags,
                     CullResult& out) {
        const size_t count = bounds.Count();
        out.Clear();
        out.testedCount = static_cast<uint32_t>(count);
        if (count == 0) {
            return;
        }

        ThreadScratch& scratch = GetThreadScratch();
        scratch.EnsureCapacity(count);

        const size_t visCount = CullSlice(
            bounds, frustum, requiredLayerMask, excludeFlags,
            0u, count, scratch.indices.data(), scratch.entities.data());

        out.indices.assign(scratch.indices.data(), scratch.indices.data() + visCount);
        out.visible.assign(scratch.entities.data(), scratch.entities.data() + visCount);
    }

    void CullVisible(const BoundsSoA& bounds,
                     const Frustum& frustum,
                     uint32_t requiredLayerMask,
                     uint32_t excludeFlags,
                     CullResult& out,
                     const WXL_HostSchedulerApi* scheduler,
                     uint32_t minChunkSize) {
        const size_t count = bounds.Count();
        const size_t minChunk = AlignUp(std::max<size_t>(minChunkSize, kChunkAlign), kChunkAlign);

        const uint32_t workers = scheduler ? scheduler->GetWorkerCount() : 0u;
        if (workers == 0u || count <= minChunk) {
            CullVisible(bounds, frustum, requiredLayerMask, excludeFlags, out);
            return;
        }

        out.Clear();
        out.testedCount = static_cast<uint32_t>(count);

        const uint32_t threads  = workers + 1u;  // the workers and the calling thread, which helps while it waits
        const size_t   maxTasks = std::max<size_t>(1u, count / minChunk);
        const uint32_t numTasks = static_cast<uint32_t>(std::min<size_t>(threads * 2u, maxTasks));
        if (numTasks <= 1u) {
            CullVisible(bounds, frustum, requiredLayerMask, excludeFlags, out);
            return;
        }

        const size_t chunkSize = AlignUp((count + numTasks - 1u) / numTasks, kChunkAlign);
        const uint32_t chunkCount = static_cast<uint32_t>((count + chunkSize - 1u) / chunkSize);

        ThreadScratch& scratch = GetThreadScratch();
        scratch.EnsureCapacity(count);

        struct ChunkCount {
            size_t count = 0;
            size_t pad[7] = {};
        };
        std::vector<ChunkCount> chunkCounts(chunkCount);

        auto cullChunks = [&](uint32_t first, uint32_t last) {
            for (uint32_t c = first; c < last; ++c) {
                const size_t begin = static_cast<size_t>(c) * chunkSize;
                const size_t len   = std::min(chunkSize, count - begin);
                chunkCounts[c].count = CullSlice(
                    bounds, frustum, requiredLayerMask, excludeFlags,
                    begin, len,
                    scratch.indices.data() + begin,
                    scratch.entities.data() + begin);
            }
        };
        RunTaskSet(*scheduler, chunkCount, cullChunks);

        size_t totalVisible = 0;
        for (uint32_t c = 0; c < chunkCount; ++c) {
            totalVisible += chunkCounts[c].count;
        }

        out.indices.reserve(totalVisible);
        out.visible.reserve(totalVisible);
        for (uint32_t c = 0; c < chunkCount; ++c) {
            const size_t n = chunkCounts[c].count;
            if (n == 0) continue;
            const size_t begin = static_cast<size_t>(c) * chunkSize;
            out.indices.insert(out.indices.end(),
                               scratch.indices.data() + begin,
                               scratch.indices.data() + begin + n);
            out.visible.insert(out.visible.end(),
                               scratch.entities.data() + begin,
                               scratch.entities.data() + begin + n);
        }
    }

    void CullBatch(const BoundsSoA& bounds,
                   std::span<const CullView> views,
                   std::span<CullResult> outResults,
                   const WXL_HostSchedulerApi* scheduler,
                   uint32_t tileSize) {
        const size_t viewCount = std::min(views.size(), outResults.size());
        const size_t count     = bounds.Count();

        for (size_t v = 0; v < viewCount; ++v) {
            outResults[v].Clear();
            outResults[v].testedCount = static_cast<uint32_t>(count);
        }
        if (viewCount == 0 || count == 0) {
            return;
        }

        if (viewCount == 1u) {
            CullVisible(bounds, views[0].frustum, views[0].requiredLayerMask, views[0].excludeFlags,
                        outResults[0], scheduler, tileSize);
            return;
        }

        const size_t alignedTile = AlignUp(std::max<size_t>(tileSize, kChunkAlign), kChunkAlign);
        const uint32_t tileCount = static_cast<uint32_t>((count + alignedTile - 1u) / alignedTile);

        if (!scheduler || tileCount <= 1u || scheduler->GetWorkerCount() == 0u) {
            // Single-threaded tiled scan: each tile's bounds stay hot in L1/L2 across all views.
            ThreadScratch& scratch = GetThreadScratch();
            scratch.EnsureCapacity(std::min(count, alignedTile));

            for (uint32_t t = 0; t < tileCount; ++t) {
                const size_t begin = static_cast<size_t>(t) * alignedTile;
                const size_t len   = std::min(alignedTile, count - begin);
                for (size_t v = 0; v < viewCount; ++v) {
                    const size_t n = CullSlice(
                        bounds, views[v].frustum, views[v].requiredLayerMask, views[v].excludeFlags,
                        begin, len, scratch.indices.data(), scratch.entities.data());
                    if (n == 0) continue;
                    outResults[v].indices.insert(outResults[v].indices.end(),
                                                 scratch.indices.data(), scratch.indices.data() + n);
                    outResults[v].visible.insert(outResults[v].visible.end(),
                                                 scratch.entities.data(), scratch.entities.data() + n);
                }
            }
            return;
        }

        // Parallel tiled scan: each worker keeps one tile's AABBs hot in its private L2 cache across all views.
        ThreadScratch& scratch = GetThreadScratch();
        scratch.EnsureCapacity(viewCount * count);

        std::vector<size_t> tileViewCounts(static_cast<size_t>(tileCount) * viewCount, 0u);

        auto cullTiles = [&](uint32_t first, uint32_t last) {
            for (uint32_t t = first; t < last; ++t) {
                const size_t begin = static_cast<size_t>(t) * alignedTile;
                const size_t len   = std::min(alignedTile, count - begin);
                for (size_t v = 0; v < viewCount; ++v) {
                    const size_t offset = v * count + begin;
                    tileViewCounts[static_cast<size_t>(t) * viewCount + v] = CullSlice(
                        bounds, views[v].frustum, views[v].requiredLayerMask, views[v].excludeFlags,
                        begin, len,
                        scratch.indices.data() + offset,
                        scratch.entities.data() + offset);
                }
            }
        };
        RunTaskSet(*scheduler, tileCount, cullTiles);

        for (size_t v = 0; v < viewCount; ++v) {
            size_t totalVisible = 0;
            for (uint32_t t = 0; t < tileCount; ++t) {
                totalVisible += tileViewCounts[static_cast<size_t>(t) * viewCount + v];
            }
            outResults[v].indices.reserve(totalVisible);
            outResults[v].visible.reserve(totalVisible);
            for (uint32_t t = 0; t < tileCount; ++t) {
                const size_t n = tileViewCounts[static_cast<size_t>(t) * viewCount + v];
                if (n == 0) continue;
                const size_t offset = v * count + static_cast<size_t>(t) * alignedTile;
                outResults[v].indices.insert(outResults[v].indices.end(),
                                             scratch.indices.data() + offset,
                                             scratch.indices.data() + offset + n);
                outResults[v].visible.insert(outResults[v].visible.end(),
                                             scratch.entities.data() + offset,
                                             scratch.entities.data() + offset + n);
            }
        }
    }

} // namespace wxl::vulkan::world
