/// Host-side multithreaded async M2AssetCache worker pool, staging, eviction, and diagnostics.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "m2/M2Combiner.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::m2 {

    namespace {

        /// Replaces a legacy .mdx/.mdl extension with .m2; returns empty if already .m2 or other.
        std::string ReplaceMdxExtension(std::string_view m2Path) {
            std::string lower = vulkan::m2::NormalizeM2Path(m2Path);
            if (lower.ends_with(".mdx") || lower.ends_with(".mdl")) {
                std::string out(m2Path);
                out.resize(out.size() - 4u);
                out += ".m2";
                return out;
            }
            return {};
        }

        /// Returns true if any sequence range in @p hdr contains at least one keyframe.
        bool TrackHasAnyKey(const vulkan::m2::M2TrackHeader& hdr, const vulkan::m2::M2TrackPool& pool) noexcept {
            if (hdr.seqRangeCount == 0u || hdr.seqRangeOffset >= pool.seqRanges.size()) {
                return false;
            }
            const size_t end = (std::min)(pool.seqRanges.size(),
                                          static_cast<size_t>(hdr.seqRangeOffset) + hdr.seqRangeCount);
            for (size_t i = hdr.seqRangeOffset; i < end; ++i) {
                if (pool.seqRanges[i].timeCount > 0u && pool.seqRanges[i].valueCount > 0u) {
                    return true;
                }
            }
            return false;
        }

        /// Returns true if the model requires skeletal animation evaluation (multiple bones, tracks, billboards, or skeleton).
        bool ComputeModelIsAnimated(const vulkan::m2::M2ModelData& model,
                                    const vulkan::m2::M2SkeletonData& skel,
                                    bool hasSkeleton) noexcept {
            if (hasSkeleton && !skel.bones.empty()) {
                return true;
            }
            if (model.bones.size() > 1u) {
                return true;
            }
            constexpr uint32_t kDynamicBoneFlags = 0x08u | 0x10u | 0x20u | 0x40u | 0x80u | 0x400u;
            for (const vulkan::m2::M2Bone& b : model.bones) {
                if ((b.flags & kDynamicBoneFlags) != 0u) {
                    return true;
                }
                if (TrackHasAnyKey(b.translation, model.tracks) ||
                    TrackHasAnyKey(b.rotation, model.tracks) ||
                    TrackHasAnyKey(b.scale, model.tracks)) {
                    return true;
                }
            }
            return false;
        }

    } // namespace

    M2AssetCache::M2AssetCache(rhi::Device& device,
                               rhi::Allocator& allocator,
                               core::Bindless& bindless,
                               M2AssetCacheDesc desc,
                               core::Frames* defaultFrames)
        : m_device(&device),
          m_allocator(&allocator),
          m_bindless(&bindless),
          m_defaultFrames(defaultFrames),
          m_desc(std::move(desc)) {
        m_desc.workerThreads = (std::clamp)(m_desc.workerThreads, 1u, 4u);
        if (m_desc.maxModelsPerFlush == 0u) {
            m_desc.maxModelsPerFlush = 1u;
        }
        if (m_desc.maxBytesPerFlush == 0u) {
            m_desc.maxBytesPerFlush = 16ull << 20;
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(m_device->Adapter().handle, &props);
        const uint32_t devAniso = static_cast<uint32_t>(props.limits.maxSamplerAnisotropy);
        const uint32_t clamped  = m_device->Enabled().samplerAnisotropy
                                      ? (std::clamp)(m_desc.maxAnisotropy, 1u, (std::max)(1u, (std::min)(devAniso, 16u)))
                                      : 1u;
        m_anisotropy = static_cast<uint8_t>(clamped);
        StartWorkers();
    }

    M2AssetCache::~M2AssetCache() {
        Shutdown(m_defaultFrames);
    }

    void M2AssetCache::StartWorkers() {
        m_workers.reserve(m_desc.workerThreads);
        for (uint32_t i = 0u; i < m_desc.workerThreads; ++i) {
            m_workers.emplace_back([this] { WorkerLoop(); });
        }
    }

    void M2AssetCache::WorkerLoop() {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-m2-io");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);

        for (;;) {
            uint8_t              jobKind = 0u; // 0 = model, 1 = anim, 2 = standalone texture
            M2ModelRequest       modelReq;
            AnimLoadRequest      animReq;
            StandaloneTexRequest texReq;
            {
                std::unique_lock lock(m_mutex);
                m_cv.wait(lock, [this] {
                    return m_stopping || !m_requestQueue.empty() || !m_animRequestQueue.empty() ||
                           !m_texRequestQueue.empty();
                });
                if (m_stopping) {
                    return;
                }
                if (!m_animRequestQueue.empty()) {
                    animReq = std::move(m_animRequestQueue.front());
                    m_animRequestQueue.pop_front();
                    jobKind = 1u;
                } else if (!m_texRequestQueue.empty()) {
                    texReq = std::move(m_texRequestQueue.front());
                    m_texRequestQueue.pop_front();
                    jobKind = 2u;
                } else {
                    modelReq = std::move(m_requestQueue.front());
                    m_requestQueue.pop_front();
                }
                ++m_activeWorkers;
            }

            if (jobKind == 1u) {
                StagedAnim stagedAnim = ExecuteAnimLoad(std::move(animReq));
                std::lock_guard lock(m_mutex);
                --m_activeWorkers;
                if (!m_stopping) {
                    m_readyAnimQueue.push_back(std::move(stagedAnim));
                }
            } else if (jobKind == 2u) {
                StagedStandaloneTex stagedTex = ExecuteStandaloneTexLoad(std::move(texReq));
                std::lock_guard lock(m_mutex);
                --m_activeWorkers;
                if (!m_stopping) {
                    m_readyTexQueue.push_back(std::move(stagedTex));
                }
            } else {
                StagedModel staged = ExecuteLoad(std::move(modelReq));
                std::lock_guard lock(m_mutex);
                --m_activeWorkers;
                if (!m_stopping) {
                    m_readyQueue.push_back(std::move(staged));
                }
            }
        }
    }

    uint64_t M2AssetCache::RequestModel(const M2ModelRequest& request) {
        M2ModelRequest req = request;
        if (req.modelKey == 0u) {
            req.modelKey = vulkan::m2::HashM2Path(req.m2Path);
        }

        std::lock_guard lock(m_mutex);
        if (m_stopping) {
            return req.modelKey;
        }
        auto it = m_states.find(req.modelKey);
        if (it != m_states.end() && (it->second == M2AssetState::Loading || it->second == M2AssetState::Ready)) {
            return req.modelKey;
        }
        m_states[req.modelKey] = M2AssetState::Loading;
        m_requestQueue.push_back(std::move(req));
        m_cv.notify_one();
        return request.modelKey != 0u ? request.modelKey : vulkan::m2::HashM2Path(request.m2Path);
    }

    const GpuM2Model* M2AssetCache::Get(uint64_t modelKey) const noexcept {
        auto it = m_models.find(modelKey);
        return it != m_models.end() ? it->second.get() : nullptr;
    }

    M2AssetState M2AssetCache::StateOf(uint64_t modelKey) const noexcept {
        std::lock_guard lock(m_mutex);
        auto it = m_states.find(modelKey);
        return it != m_states.end() ? it->second : M2AssetState::Unloaded;
    }

    std::string M2AssetCache::LastError(uint64_t modelKey) const {
        auto it = m_errors.find(modelKey);
        return it != m_errors.end() ? it->second : std::string();
    }

    M2AssetCache::StagedModel M2AssetCache::ExecuteLoad(M2ModelRequest request) {
        StagedModel out;
        out.modelKey = request.modelKey;
        out.m2Path   = request.m2Path;

        if (!m_desc.readFile) {
            out.error = "M2AssetCache: readFile callback is null";
            return out;
        }
        if (request.m2Path.empty()) {
            out.error = "M2AssetCache: empty m2Path";
            return out;
        }

        std::vector<uint8_t> fileBytes;
        if (!m_desc.readFile(request.m2Path, fileBytes)) {
            const std::string altPath = ReplaceMdxExtension(request.m2Path);
            if (altPath.empty() || !m_desc.readFile(altPath, fileBytes)) {
                out.error = std::format("failed to read M2 '{}'", request.m2Path);
                return out;
            }
        }
        if (!vulkan::m2::ParseM2(fileBytes, out.model, out.error)) {
            out.error = std::format("ParseM2 '{}': {}", request.m2Path, out.error);
            return out;
        }

        uint32_t totalBatches = 0u;
        if (!LoadModelSkins(request, out, fileBytes, totalBatches)) {
            if (out.error.empty()) {
                out.error = std::format("no valid SKIN loaded for '{}'", request.m2Path);
            }
            return out;
        }

        if (!LoadModelSkeleton(request, out, fileBytes)) {
            return out;
        }

        // Build immutable PFDC / flag-0x400 physics rig on the worker thread when physics data or bones exist.
        {
            const std::span<const vulkan::m2::M2Bone> activeBones =
                out.hasSkeleton ? std::span<const vulkan::m2::M2Bone>(out.skeleton.bones)
                                : std::span<const vulkan::m2::M2Bone>(out.model.bones);
            bool hasPhysBone = false;
            for (const vulkan::m2::M2Bone& b : activeBones) {
                if ((b.flags & animation::M2BoneFlag::Physics) != 0u) {
                    hasPhysBone = true;
                    break;
                }
            }
            if (!out.model.pfdcBytes.empty() || out.model.physicsFileId != 0u || hasPhysBone) {
                std::span<const uint8_t> physPayload = out.model.pfdcBytes;
                std::vector<uint8_t>     extPhysBytes;
                if (physPayload.empty() && out.model.physicsFileId != 0u) {
                    if (m_desc.readFile(std::format("fdid\\{}.phys", out.model.physicsFileId), extPhysBytes)) {
                        physPayload = extPhysBytes;
                    }
                }
                out.physicsRig = animation::BuildPhysicsRig(activeBones, physPayload);
            }
        }

        const uint64_t texUploadBytes = PrepareModelStaticTextures(request, out, fileBytes);
        out.isAnimated = ComputeModelIsAnimated(out.model, out.skeleton, out.hasSkeleton) || out.physicsRig.valid;
        out.estimatedUploadBytes =
            static_cast<uint64_t>(out.model.vertices.size()) * sizeof(vulkan::m2::M2Vertex) +
            static_cast<uint64_t>(out.concatenatedIndices.size()) * sizeof(uint32_t) +
            static_cast<uint64_t>(totalBatches) * sizeof(M2GpuBatch) +
            texUploadBytes;
        out.ok = true;
        return out;
    }

    bool M2AssetCache::Evict(uint64_t modelKey, core::Frames* frames) {
        core::Frames* activeFrames = frames ? frames : m_defaultFrames;
        auto          it           = m_models.find(modelKey);
        if (it == m_models.end()) {
            return false;
        }
        if (it->second->lods.size() > 1u) {
            if (m_modelsWithLods > 0u) {
                --m_modelsWithLods;
            }
            const uint32_t extra = static_cast<uint32_t>(it->second->lods.size() - 1u);
            m_totalLodSkins = (m_totalLodSkins >= extra) ? (m_totalLodSkins - extra) : 0u;
        }
        if (it->second->hasSkeleton && m_modelsWithSkel > 0u) {
            --m_modelsWithSkel;
        }
        m_gpuMeshBytes = (m_gpuMeshBytes >= it->second->gpuBytes) ? (m_gpuMeshBytes - it->second->gpuBytes) : 0u;
        DestroyModelResources(*it->second, activeFrames);
        m_models.erase(it);
        m_errors.erase(modelKey);
        for (auto animIt = m_loadedAnims.begin(); animIt != m_loadedAnims.end();) {
            if (animIt->first.modelKey == modelKey) {
                if (animIt->second && animIt->second->state == M2AssetState::Ready && m_externalAnimsLoaded > 0u) {
                    --m_externalAnimsLoaded;
                } else if (animIt->second && animIt->second->state == M2AssetState::Loading && m_externalAnimsLoading > 0u) {
                    --m_externalAnimsLoading;
                }
                animIt = m_loadedAnims.erase(animIt);
            } else {
                ++animIt;
            }
        }
        {
            std::lock_guard lock(m_mutex);
            m_states.erase(modelKey);
        }
        return true;
    }

    void M2AssetCache::Shutdown(core::Frames* frames) {
        {
            std::lock_guard lock(m_mutex);
            m_stopping = true;
            m_requestQueue.clear();
            m_readyQueue.clear();
            m_animRequestQueue.clear();
            m_readyAnimQueue.clear();
            m_texRequestQueue.clear();
            m_readyTexQueue.clear();
        }
        m_cv.notify_all();
        for (std::thread& t : m_workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        m_workers.clear();

        for (auto& [key, model] : m_models) {
            if (model) {
                DestroyModelResources(*model, frames);
            }
        }
        m_models.clear();
        m_errors.clear();
        m_loadedAnims.clear();
        m_standaloneTexStates.clear();
        m_modelsWithLods       = 0u;
        m_totalLodSkins        = 0u;
        m_modelsWithSkel       = 0u;
        m_externalAnimsLoaded  = 0u;
        m_externalAnimsLoading = 0u;
        m_gpuMeshBytes         = 0u;
        m_textureFailures      = 0u;
        m_firstTextureFailure.clear();

        while (!m_textures.empty()) {
            const uint64_t texKey = m_textures.begin()->first;
            m_textures.begin()->second.refCount = 1u;
            ReleaseTextureRef(texKey, frames);
        }
        {
            std::lock_guard lock(m_mutex);
            m_states.clear();
            m_residentTextureKeys.clear();
        }
    }

    std::string M2AssetCache::DebugBatchSummary(uint32_t maxModels) const {
        std::string out;
        uint32_t    count = 0u;
        for (const auto& [key, modelPtr] : m_models) {
            if (!modelPtr || modelPtr->lods.empty() || count >= maxModels) {
                continue;
            }
            const GpuM2Model& gm = *modelPtr;
            const auto&       m  = gm.cpuModel;
            std::string_view  base(gm.m2Path);
            if (const size_t sep = base.find_last_of("\\/"); sep != std::string_view::npos) {
                base.remove_prefix(sep + 1u);
            }
            if (!out.empty()) {
                out += "; ";
            }
            out += std::format("{}(v{}{} gf=0x{:x}:", base, m.version, m.isChunkedMd21 ? "md21" : "", m.globalFlags);
            const GpuM2SkinLod& lod   = gm.lods[0];
            uint32_t            shown = 0u;
            for (const vulkan::m2::M2Batch& b : lod.batches) {
                uint16_t mf = 0u, bm = 0u;
                if (b.materialIndex < m.materials.size()) {
                    mf = m.materials[b.materialIndex].flags;
                    bm = m.materials[b.materialIndex].blendMode;
                }
                if (bm > 1u) {
                    continue;
                }
                int16_t tc[4] = { 0, 0, 0, 0 };
                for (uint16_t t = 0u; t < (std::min)(b.textureCount, static_cast<uint16_t>(4u)); ++t) {
                    const uint32_t tcIdx = static_cast<uint32_t>(b.texCoordComboIndex) + t;
                    if (tcIdx < m.texUnitLookup.size()) {
                        tc[t] = m.texUnitLookup[tcIdx];
                    }
                }
                uint16_t resolved = 0u;
                bool     skip     = false;
                detail::ResolveBatchCombiner(m, b, bm, resolved, tc, skip);
                if (shown > 0u) {
                    out += ",";
                }
                out += std::format("b{}f{:x}t{}s{:x}->{:x}[{},{}]{}", bm, mf, b.textureCount, b.shaderId, resolved,
                                   tc[0], tc[1], skip ? "!" : "");
                if (++shown >= 4u) {
                    break;
                }
            }
            out += ")";
            ++count;
        }
        return out;
    }

    M2CacheStats M2AssetCache::Stats() const noexcept {
        M2CacheStats st;
        {
            std::lock_guard lock(m_mutex);
            st.pendingUploadModels = static_cast<uint32_t>(m_readyQueue.size());
            for (const auto& [k, s] : m_states) {
                if (s == M2AssetState::Loading) {
                    ++st.modelsLoading;
                } else if (s == M2AssetState::Ready) {
                    ++st.modelsReady;
                } else if (s == M2AssetState::Failed) {
                    ++st.modelsFailed;
                }
            }
        }
        st.modelsWithLods       = m_modelsWithLods;
        st.totalLodSkins        = m_totalLodSkins;
        st.modelsWithSkel       = m_modelsWithSkel;
        st.externalAnimsLoaded  = m_externalAnimsLoaded;
        st.externalAnimsLoading = m_externalAnimsLoading;
        st.uniqueTexturesLoaded = static_cast<uint32_t>(m_textures.size());
        st.textureDedupHits     = m_textureDedupHits;
        st.textureFailures      = m_textureFailures;
        st.gpuMeshBytes         = m_gpuMeshBytes;
        st.gpuTextureBytes      = m_gpuTextureBytes;
        st.firstTextureFailure  = m_firstTextureFailure;
        return st;
    }

} // namespace wxl::vulkan::render::m2
