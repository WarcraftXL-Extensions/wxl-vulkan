// SIMD frustum & shadow cascade culling on BoundsSoA:
// extracts 6 world-space frustum planes from row-major D3D [0,1] view-projection matrices
// (matching WorldRegistry and NativeInterface.h: clip = rowVec * viewProj), dispatches
// AABB-vs-6-planes tests through wxl::host::kernels (SSE2 / AVX2 / AVX-512), filters by visibility
// flags, and supports single-threaded and parallel chunked execution (the host scheduler table) as well as
// multi-frustum batches (main camera + N CSM shadow cascades).
//
// Note: BoundsSoA contains root entities only. Attached children inherit visibility
// from their root so weapons/armor/mounts are never spuriously culled at local (0,0,0).

#ifndef WXL_VULKAN_WORLD_CULLING_HPP
#define WXL_VULKAN_WORLD_CULLING_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include "wxl/vulkan/world/Components.hpp"
#include "wxl/vulkan/world/Entity.hpp"

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::world {

    /// Plane indices inside Frustum (Left, Right, Bottom, Top, Near, Far).
    enum class FrustumPlane : uint8_t {
        Left   = 0,
        Right  = 1,
        Bottom = 2,
        Top    = 3,
        Near   = 4,
        Far    = 5,
    };

    inline constexpr uint32_t kFrustumPlaneCount = 6u;

    /// Six world-space frustum planes in SoA layout (inside iff nx*x + ny*y + nz*z + d >= 0).
    struct Frustum {
        float nx[kFrustumPlaneCount] = {};
        float ny[kFrustumPlaneCount] = {};
        float nz[kFrustumPlaneCount] = {};
        float d[kFrustumPlaneCount]  = {};

        /// Extracts 6 planes from a row-major view-projection matrix using row-vector convention
        /// (clip = rowVec * viewProj) and Direct3D/Vulkan [0, 1] clip depth.
        /// Planes are normalized by default so signed distances are in world units.
        static Frustum FromViewProjection(const float viewProj[16], bool normalize = true) noexcept;

        /// Constructs a frustum from 6 plane equations {nx, ny, nz, d} (inside iff n.p + d >= 0).
        static Frustum FromPlanes(const float planes[kFrustumPlaneCount][4], bool normalize = false) noexcept;

        /// Constructs a frustum from separate plane component arrays.
        static Frustum FromPlanes(const float nx[kFrustumPlaneCount],
                                  const float ny[kFrustumPlaneCount],
                                  const float nz[kFrustumPlaneCount],
                                  const float d[kFrustumPlaneCount],
                                  bool normalize = false) noexcept;
    };

    /// Output of a single frustum cull pass. Reusing the same CullResult across frames avoids heap allocations.
    struct CullResult {
        std::vector<EntityHandle> visible;
        std::vector<uint32_t>     indices; ///< BoundsSoA indices of visible entities (same order as `visible`)
        uint32_t                  testedCount = 0;

        void Clear() noexcept {
            visible.clear();
            indices.clear();
            testedCount = 0;
        }

        void Reserve(size_t n) {
            visible.reserve(n);
            indices.reserve(n);
        }

        size_t VisibleCount() const noexcept {
            return visible.size();
        }
    };

    /// Single-view request for CullBatch (e.g., main camera + 4 CSM shadow cascades).
    struct CullView {
        Frustum  frustum;
        uint32_t requiredLayerMask = VisibilityBits::Visible;
        uint32_t excludeFlags      = VisibilityBits::Culled;
    };

    /// Single-threaded frustum cull over BoundsSoA.
    /// An entity is emitted iff its AABB passes all 6 frustum planes AND
    /// `(flags & requiredLayerMask) == requiredLayerMask && (flags & excludeFlags) == 0`.
    void CullVisible(const BoundsSoA& bounds,
                     const Frustum& frustum,
                     uint32_t requiredLayerMask,
                     uint32_t excludeFlags,
                     CullResult& out);

    /// Parallel chunked frustum cull over the host scheduler's task sets. Preserves deterministic BoundsSoA index order.
    /// Falls back cleanly to single-threaded execution when @p scheduler is null or has no workers, or when
    /// @p bounds.Count() is below @p minChunkSize.
    void CullVisible(const BoundsSoA& bounds,
                     const Frustum& frustum,
                     uint32_t requiredLayerMask,
                     uint32_t excludeFlags,
                     CullResult& out,
                     const WXL_HostSchedulerApi* scheduler,
                     uint32_t minChunkSize = 4096u);

    /// Multi-frustum batch cull (e.g., main camera + N shadow cascades) scanning BoundsSoA in L1/L2-friendly
    /// tiles so bounds stay hot in cache across all views.
    /// @p outResults must have the same size as @p views.
    /// Optional @p scheduler parallelizes across tiles when non-null and it has workers.
    void CullBatch(const BoundsSoA& bounds,
                   std::span<const CullView> views,
                   std::span<CullResult> outResults,
                   const WXL_HostSchedulerApi* scheduler = nullptr,
                   uint32_t tileSize = 4096u);

} // namespace wxl::vulkan::world

#endif
