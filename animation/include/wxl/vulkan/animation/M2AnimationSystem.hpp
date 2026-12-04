/// High-throughput multithreaded M2 animation batch evaluator.
/// Dispatches across the host scheduler's workers (WXL_HostSchedulerApi) with zero locks inside worker threads via
/// precomputed prefix-sum bone arena offsets, distance-based Animation LOD throttling, and persistent per-slot pose
/// caching.

#ifndef WXL_VULKAN_ANIMATION_M2ANIMATIONSYSTEM_HPP
#define WXL_VULKAN_ANIMATION_M2ANIMATIONSYSTEM_HPP

#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/animation/M2PhysicsSolver.hpp"
#include "wxl/vulkan/animation/M2SkeletonSolver.hpp"

#include <ankerl/unordered_dense.h>

#include <cstdint>
#include <span>
#include <vector>

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::animation {

    /// One animated M2 instance scheduled for evaluation in a batch.
    struct AnimJob {
        uint32_t                      slotId               = 0u;
        const m2::M2ModelData*    model                = nullptr;
        const m2::M2SkeletonData* skeleton             = nullptr;
        AnimSampleState               anim;
        bool                          hasSecondaryAnim     = false;
        AnimSampleState               secondaryAnim;
        uint64_t                      secondaryBoneMask[4] = {};
        Mat4                          instanceWorld        = Mat4::Identity();
        float                         distanceSq           = 0.0f; ///< Squared distance from camera (yards^2)
        std::span<const BoneOverride> overrides;
        const PhysicsRig*             physicsRig           = nullptr; ///< Optional immutable physics rig (PFDC / flag 0x400)
        PhysicsInstanceState*         physicsState         = nullptr; ///< Pre-allocated per-slot state (disjoint per job)
        float                         physicsDtSec         = 0.0f;    ///< Frame delta seconds for physics stepping
        std::vector<Mat4>*            outModelMats         = nullptr; ///< Optional pre-allocated destination for Follow children
        bool                          enableWindSway       = false;
        bool                          forceEvaluate        = false; ///< Bypass distance LOD throttling for this job
    };

    /// Frame-wide parameters for M2AnimationSystem::EvaluateBatch.
    struct AnimBatchParams {
        float      cameraPos[3]        = { 0.0f, 0.0f, 0.0f };
        float      cameraRight[3]      = { 1.0f, 0.0f, 0.0f };
        float      cameraUp[3]         = { 0.0f, 0.0f, 1.0f };
        float      cameraForward[3]    = { 0.0f, 1.0f, 0.0f };
        WindParams wind;
        uint64_t   frameIndex          = 0u;
        bool       enableLodThrottling = true;
        uint32_t   parallelThreshold   = 8u; ///< Minimum job count to dispatch on the host scheduler
    };

    /// Output view referencing M2AnimationSystem's flat contiguous GPU bone arena (valid until next EvaluateBatch).
    struct AnimBatchResult {
        std::span<const BoneMat3x4> boneArena;
        std::span<const uint32_t>   jobBoneOffsets; ///< 0xFFFFFFFFu when job has 0 bones
        uint32_t                    evaluatedCount = 0u;
        uint32_t                    cachedCount    = 0u;
        uint32_t                    totalBones     = 0u;
    };

    class M2AnimationSystem {
    public:
        static constexpr uint32_t kNoBoneOffset   = 0xFFFFFFFFu;
        static constexpr float    kLodNearDistSq  = 45.0f * 45.0f; ///< < 45 yd: rate 1 (every frame)
        static constexpr float    kLodMidDistSq   = 90.0f * 90.0f; ///< 45..90 yd: rate 2; > 90 yd: rate 4

        M2AnimationSystem()  = default;
        ~M2AnimationSystem() = default;

        M2AnimationSystem(const M2AnimationSystem&)            = delete;
        M2AnimationSystem& operator=(const M2AnimationSystem&) = delete;

        /// Evaluates all jobs in @p jobs into a single flat BoneMat3x4 arena.
        /// Submits the ranges as one task set through @p scheduler when it is non-null, has workers and
        /// jobs.size() >= params.parallelThreshold; runs them on the calling thread otherwise (also when the
        /// scheduler refuses the set). The result is the same either way.
        AnimBatchResult EvaluateBatch(std::span<const AnimJob> jobs,
                                      const AnimBatchParams& params,
                                      const WXL_HostSchedulerApi* scheduler = nullptr);

        /// Removes cached pose for a deactivated instance slot.
        void EvictSlot(uint32_t slotId) noexcept;

        /// Clears all cached poses (e.g. on WorldLeave / scene reset).
        void ClearCache() noexcept;

        size_t CachedSlotCount() const noexcept { return m_poseCache.size(); }

    private:
        struct CachedPose {
            std::vector<BoneMat3x4> bones;
            uint64_t                lastEvalFrame = UINT64_MAX;
            bool                    valid         = false;
        };

        struct PreparedJob {
            uint32_t    boneOffset = kNoBoneOffset;
            uint32_t    boneCount  = 0u;
            CachedPose* cacheEntry = nullptr;
            bool        shouldEval = false;
            bool        writeCache = false;
        };

        void ExecuteJobRange(std::span<const AnimJob> jobs,
                             const AnimBatchParams& params,
                             uint32_t start,
                             uint32_t end) noexcept;

        ankerl::unordered_dense::map<uint32_t, CachedPose> m_poseCache;
        ankerl::unordered_dense::set<uint32_t>             m_seenSlots;
        std::vector<PreparedJob>                           m_prepared;
        std::vector<uint32_t>                              m_jobOffsets;
        std::vector<BoneMat3x4>                            m_boneArena;
    };

} // namespace wxl::vulkan::animation

#endif
