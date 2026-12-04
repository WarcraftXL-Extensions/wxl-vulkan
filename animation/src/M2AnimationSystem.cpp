/// High-throughput multithreaded M2 animation batch evaluator implementation.

#include "wxl/vulkan/animation/M2AnimationSystem.hpp"

#include "wxl/HostPluginApi.h"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::animation {

    namespace {

        uint32_t ComputeLodRate(float distSq) noexcept {
            if (distSq < M2AnimationSystem::kLodNearDistSq) {
                return 1u;
            }
            if (distSq < M2AnimationSystem::kLodMidDistSq) {
                return 2u;
            }
            return 4u;
        }

        bool ShouldEvaluateThisFrame(uint32_t slotId, float distSq, uint64_t frameIndex) noexcept {
            const uint32_t rate = ComputeLodRate(distSq);
            if (rate <= 1u) {
                return true;
            }
            const uint32_t mask = rate - 1u; // 1 for rate 2, 3 for rate 4
            return ((frameIndex + static_cast<uint64_t>(slotId)) & mask) == 0u;
        }

    } // namespace

    void M2AnimationSystem::ExecuteJobRange(std::span<const AnimJob> jobs,
                                            const AnimBatchParams& params,
                                            uint32_t start,
                                            uint32_t end) noexcept {
        // Thread-local scratch matrices (zero heap allocations on steady-state frames).
        Mat4              stackMats[256];
        std::vector<Mat4> heapMats;

        for (uint32_t i = start; i < end; ++i) {
            const PreparedJob& pj = m_prepared[i];
            if (pj.boneCount == 0u || pj.boneOffset == kNoBoneOffset) {
                continue;
            }

            BoneMat3x4* dstBones = m_boneArena.data() + pj.boneOffset;

            if (!pj.shouldEval && pj.cacheEntry && pj.cacheEntry->valid &&
                pj.cacheEntry->bones.size() == pj.boneCount) {
                std::memcpy(dstBones, pj.cacheEntry->bones.data(),
                            static_cast<size_t>(pj.boneCount) * sizeof(BoneMat3x4));
                continue;
            }

            const AnimJob&    job = jobs[i];
            SkeletonEvalInput in;
            in.model            = job.model;
            in.skeleton         = job.skeleton;
            in.anim             = job.anim;
            in.hasSecondaryAnim = job.hasSecondaryAnim;
            in.secondaryAnim    = job.secondaryAnim;
            std::memcpy(in.secondaryBoneMask, job.secondaryBoneMask, sizeof(in.secondaryBoneMask));
            in.instanceWorld  = job.instanceWorld;
            in.overrides      = job.overrides;
            in.wind           = params.wind;
            in.enableWindSway = job.enableWindSway;
            std::memcpy(in.cameraPos, params.cameraPos, sizeof(in.cameraPos));
            std::memcpy(in.cameraRight, params.cameraRight, sizeof(in.cameraRight));
            std::memcpy(in.cameraUp, params.cameraUp, sizeof(in.cameraUp));
            std::memcpy(in.cameraForward, params.cameraForward, sizeof(in.cameraForward));

            std::span<Mat4> scratch;
            if (pj.boneCount <= 256u) {
                scratch = std::span<Mat4>(stackMats, pj.boneCount);
            } else {
                if (heapMats.size() < pj.boneCount) {
                    heapMats.resize(pj.boneCount);
                }
                scratch = std::span<Mat4>(heapMats.data(), pj.boneCount);
            }

            const std::span<BoneMat3x4> gpuSpan(dstBones, pj.boneCount);
            EvaluateSkeleton(in, scratch, gpuSpan);

            if (job.physicsRig && job.physicsRig->valid && job.physicsState) {
                const bool useSkel = (job.skeleton != nullptr && !job.skeleton->bones.empty());
                const std::span<const m2::M2Bone> activeBones =
                    useSkel ? std::span<const m2::M2Bone>(job.skeleton->bones)
                            : std::span<const m2::M2Bone>(job.model->bones);
                StepPhysics(*job.physicsRig, activeBones, *job.physicsState, job.physicsDtSec,
                            params.wind, job.instanceWorld, scratch, gpuSpan);
            }

            if (job.outModelMats && job.outModelMats->size() == pj.boneCount) {
                std::memcpy(job.outModelMats->data(), scratch.data(),
                            static_cast<size_t>(pj.boneCount) * sizeof(Mat4));
            }

            if (pj.writeCache && pj.cacheEntry && pj.cacheEntry->bones.size() == pj.boneCount) {
                std::memcpy(pj.cacheEntry->bones.data(), dstBones,
                            static_cast<size_t>(pj.boneCount) * sizeof(BoneMat3x4));
                pj.cacheEntry->lastEvalFrame = params.frameIndex;
                pj.cacheEntry->valid         = true;
            }
        }
    }

    AnimBatchResult M2AnimationSystem::EvaluateBatch(std::span<const AnimJob> jobs,
                                                     const AnimBatchParams& params,
                                                     const WXL_HostSchedulerApi* scheduler) {
        AnimBatchResult result{};
        const uint32_t  jobCount = static_cast<uint32_t>(jobs.size());
        m_prepared.clear();
        m_jobOffsets.clear();
        m_boneArena.clear();

        if (jobCount == 0u) {
            return result;
        }

        // Main-thread pre-pass: compute prefix-sum bone arena offsets and pre-allocate cache slots
        // so worker threads run 100% lock-free with disjoint write ranges.
        m_prepared.resize(jobCount);
        m_jobOffsets.resize(jobCount, kNoBoneOffset);
        m_seenSlots.clear();
        m_poseCache.reserve(m_poseCache.size() + jobCount);

        uint32_t totalBones = 0u;
        for (uint32_t i = 0u; i < jobCount; ++i) {
            const AnimJob& job       = jobs[i];
            const uint32_t boneCount = ActiveBoneCount(job.model, job.skeleton);
            if (boneCount == 0u) {
                continue;
            }

            PreparedJob& pj = m_prepared[i];
            pj.boneOffset   = totalBones;
            pj.boneCount    = boneCount;
            m_jobOffsets[i] = totalBones;
            totalBones += boneCount;

            const bool uniqueSlot = m_seenSlots.insert(job.slotId).second;
            if (uniqueSlot) {
                CachedPose& cache = m_poseCache[job.slotId];
                if (cache.bones.size() != boneCount) {
                    cache.bones.resize(boneCount, BoneMat3x4::Identity());
                    cache.valid = false;
                }
            }
            pj.writeCache = uniqueSlot;
        }

        // Resolve stable CachedPose* pointers ONLY after all map insertions are complete.
        for (uint32_t i = 0u; i < jobCount; ++i) {
            PreparedJob& pj = m_prepared[i];
            if (pj.boneCount == 0u) {
                continue;
            }
            const AnimJob& job   = jobs[i];
            CachedPose*    cache = nullptr;
            if (pj.writeCache) {
                auto it = m_poseCache.find(job.slotId);
                if (it != m_poseCache.end()) {
                    cache = &it->second;
                }
            }
            pj.cacheEntry = cache;

            const bool hasPhysics = (job.physicsRig && job.physicsRig->valid && job.physicsState != nullptr);
            const bool canReuseCache = params.enableLodThrottling && !job.forceEvaluate &&
                                       !hasPhysics && job.outModelMats == nullptr &&
                                       cache != nullptr && cache->valid &&
                                       !ShouldEvaluateThisFrame(job.slotId, job.distanceSq, params.frameIndex);
            pj.shouldEval = !canReuseCache;

            if (pj.shouldEval) {
                ++result.evaluatedCount;
            } else {
                ++result.cachedCount;
            }
        }

        result.totalBones     = totalBones;
        result.jobBoneOffsets = m_jobOffsets;
        if (totalBones == 0u) {
            return result;
        }

        m_boneArena.resize(totalBones);

        const uint32_t threshold = (std::max)(params.parallelThreshold, 1u);
        // The workers and the calling thread, which helps while it waits, share the ranges.
        const uint32_t workers = scheduler != nullptr ? scheduler->GetWorkerCount() : 0u;
        WXL_HostTaskSet* set = nullptr;
        if (workers > 0u && jobCount >= threshold) {
            struct DispatchCtx {
                M2AnimationSystem*       self;
                std::span<const AnimJob> jobs;
                const AnimBatchParams*   params;

                static void __cdecl Run(void* raw, uint32_t start, uint32_t end, uint32_t /*threadIndex*/) {
                    auto* c = static_cast<DispatchCtx*>(raw);
                    c->self->ExecuteJobRange(c->jobs, *c->params, start, end);
                }
            };
            DispatchCtx    ctx{ this, jobs, &params };
            const uint32_t minRange = (std::max)(1u, (std::min)(16u, jobCount / ((workers + 1u) * 2u)));
            set = scheduler->Submit(&DispatchCtx::Run, &ctx, jobCount, minRange);
            if (set != nullptr) {
                scheduler->Wait(set);
            }
        }
        if (set == nullptr) {
            ExecuteJobRange(jobs, params, 0u, jobCount);
        }

        result.boneArena = m_boneArena;
        return result;
    }

    void M2AnimationSystem::EvictSlot(uint32_t slotId) noexcept {
        m_poseCache.erase(slotId);
    }

    void M2AnimationSystem::ClearCache() noexcept {
        m_poseCache.clear();
    }

} // namespace wxl::vulkan::animation
