/// Async external .skel chain resolution and on-demand .anim streaming for M2AssetCache.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"

#include <ankerl/unordered_dense.h>

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::render::m2 {

    namespace {

        constexpr uint32_t kMaxParentSkelDepth = 4u;

        std::string DeriveStem(std::string_view path) {
            std::string  stem(path);
            const size_t dot = stem.find_last_of('.');
            const size_t sep = stem.find_last_of("\\/");
            if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) {
                stem.resize(dot);
            }
            return stem;
        }

        void AppendUniqueCandidate(std::vector<std::string>& out, std::string path) {
            if (path.empty()) {
                return;
            }
            const std::string norm = vulkan::m2::NormalizeM2Path(path);
            for (const std::string& existing : out) {
                if (vulkan::m2::NormalizeM2Path(existing) == norm) {
                    return;
                }
            }
            out.push_back(std::move(path));
        }

        uint32_t FindAfid(std::span<const vulkan::m2::M2AnimFileEntry> afid,
                          uint16_t animId,
                          uint16_t subAnimId) noexcept {
            for (const vulkan::m2::M2AnimFileEntry& entry : afid) {
                if (entry.animId == animId && entry.subAnimId == subAnimId && entry.fileDataId != 0u) {
                    return entry.fileDataId;
                }
            }
            return 0u;
        }

    } // namespace

    bool M2AssetCache::LoadModelSkeleton(const M2ModelRequest& request,
                                         StagedModel& out,
                                         std::vector<uint8_t>& scratchBytes) {
        std::vector<vulkan::m2::M2SkeletonData> chain;
        ankerl::unordered_dense::set<uint32_t> visitedSkelIds;

        if (!request.skelPaths.empty()) {
            chain.reserve(request.skelPaths.size());
            for (const std::string& skelPath : request.skelPaths) {
                if (skelPath.empty()) {
                    continue;
                }
                scratchBytes.clear();
                if (!m_desc.readFile(skelPath, scratchBytes)) {
                    out.error = std::format("failed to read SKEL '{}'", skelPath);
                    return false;
                }
                vulkan::m2::M2SkeletonData skel;
                std::string            skelErr;
                if (!vulkan::m2::ParseM2Skel(scratchBytes, skel, skelErr)) {
                    out.error = std::format("ParseM2Skel '{}': {}", skelPath, skelErr);
                    return false;
                }
                chain.push_back(std::move(skel));
            }
        } else if (out.model.skeletonFileId != 0u) {
            visitedSkelIds.insert(out.model.skeletonFileId);
            const std::string fdidPath = std::format("fdid\\{}.skel", out.model.skeletonFileId);
            const std::string stemPath = DeriveStem(request.m2Path) + ".skel";

            scratchBytes.clear();
            bool readOk = m_desc.readFile(fdidPath, scratchBytes);
            if (!readOk) {
                scratchBytes.clear();
                readOk = m_desc.readFile(stemPath, scratchBytes);
            }
            if (!readOk) {
                if (out.model.bones.empty()) {
                    out.error = std::format("failed to read SKID {} for '{}'",
                                            out.model.skeletonFileId, request.m2Path);
                    return false;
                }
                return true;
            }

            vulkan::m2::M2SkeletonData primarySkel;
            std::string            skelErr;
            if (!vulkan::m2::ParseM2Skel(scratchBytes, primarySkel, skelErr)) {
                out.error = std::format("ParseM2Skel '{}': {}", fdidPath, skelErr);
                return false;
            }
            chain.push_back(std::move(primarySkel));
        }

        if (chain.empty()) {
            return true;
        }

        // Automatically resolve any SKPD parent skeleton chain if not already supplied by explicit skelPaths.
        if (request.skelPaths.size() <= 1u) {
            for (uint32_t depth = 0u; depth < kMaxParentSkelDepth; ++depth) {
                const uint32_t parentId = chain.back().parentSkeletonId;
                if (parentId == 0u || !visitedSkelIds.insert(parentId).second) {
                    break;
                }
                const std::string parentPath = std::format("fdid\\{}.skel", parentId);
                scratchBytes.clear();
                if (!m_desc.readFile(parentPath, scratchBytes)) {
                    break;
                }
                vulkan::m2::M2SkeletonData parentSkel;
                std::string            parentErr;
                if (!vulkan::m2::ParseM2Skel(scratchBytes, parentSkel, parentErr)) {
                    break;
                }
                chain.push_back(std::move(parentSkel));
            }
        }

        // Merge parent skeletons bottom-up into the primary skeleton.
        for (size_t i = chain.size() - 1u; i > 0u; --i) {
            std::string mergeErr;
            if (!vulkan::m2::MergeParentSkel(chain[i - 1u], chain[i], &mergeErr)) {
                out.error = std::format("MergeParentSkel '{}': {}", request.m2Path, mergeErr);
                return false;
            }
        }

        out.skeleton    = std::move(chain[0]);
        out.hasSkeleton = true;
        return true;
    }

    M2AssetCache::StagedAnim M2AssetCache::ExecuteAnimLoad(AnimLoadRequest request) {
        StagedAnim out;
        out.modelKey = request.modelKey;
        out.seqIndex = request.seqIndex;

        if (!m_desc.readFile) {
            return out;
        }

        std::vector<uint8_t> bytes;
        for (const std::string& cand : request.candidatePaths) {
            bytes.clear();
            if (!m_desc.readFile(cand, bytes)) {
                continue;
            }
            std::string animErr;
            if (vulkan::m2::ParseM2Anim(bytes, out.data, animErr)) {
                out.ok = true;
                return out;
            }
        }
        return out;
    }

    uint32_t M2AssetCache::DrainReadyAnims() {
        std::vector<StagedAnim> ready;
        {
            std::lock_guard lock(m_mutex);
            if (m_readyAnimQueue.empty()) {
                return 0u;
            }
            ready.reserve(m_readyAnimQueue.size());
            while (!m_readyAnimQueue.empty()) {
                ready.push_back(std::move(m_readyAnimQueue.front()));
                m_readyAnimQueue.pop_front();
            }
        }

        uint32_t newlyReady = 0u;
        for (StagedAnim& sa : ready) {
            const AnimCacheKey key{ sa.modelKey, sa.seqIndex };
            auto               it = m_loadedAnims.find(key);
            if (it == m_loadedAnims.end() || !it->second) {
                continue;
            }
            LoadedAnim& entry = *it->second;
            if (entry.state == M2AssetState::Loading && m_externalAnimsLoading > 0u) {
                --m_externalAnimsLoading;
            }
            if (sa.ok && m_models.contains(sa.modelKey)) {
                entry.data           = std::move(sa.data);
                entry.boneView.data  = entry.data.BoneSection();
                entry.modelView.data = entry.data.ModelSection();
                entry.state          = M2AssetState::Ready;
                entry.hasReadyFrame  = false;
                ++m_externalAnimsLoaded;
                ++newlyReady;
            } else {
                entry.state = M2AssetState::Failed;
            }
        }
        return newlyReady;
    }

    const animation::ExternalAnimView* M2AssetCache::GetOrRequestAnim(uint64_t modelKey,
                                                                      uint32_t seqIndex,
                                                                      uint64_t frameSerial,
                                                                      bool* outJustLoaded) {
        if (outJustLoaded) {
            *outJustLoaded = false;
        }
        auto modelIt = m_models.find(modelKey);
        if (modelIt == m_models.end() || !modelIt->second) {
            return nullptr;
        }
        const GpuM2Model& model = *modelIt->second;

        const std::span<const vulkan::m2::M2Sequence> sequences =
            model.hasSkeleton ? std::span<const vulkan::m2::M2Sequence>(model.skeleton.sequences)
                              : std::span<const vulkan::m2::M2Sequence>(model.cpuModel.sequences);
        if (sequences.empty()) {
            return nullptr;
        }

        const uint32_t resolvedSeq = animation::ResolveSequenceIndex(sequences, seqIndex);
        if (resolvedSeq >= sequences.size()) {
            return nullptr;
        }
        const vulkan::m2::M2Sequence& seq = sequences[resolvedSeq];
        if ((seq.flags & vulkan::m2::M2SequenceFlags::InlineData) != 0u) {
            return nullptr;
        }

        const AnimCacheKey key{ modelKey, resolvedSeq };
        if (auto it = m_loadedAnims.find(key); it != m_loadedAnims.end() && it->second) {
            LoadedAnim& entry = *it->second;
            if (entry.state == M2AssetState::Ready) {
                if (!entry.hasReadyFrame) {
                    entry.readyFrame    = frameSerial;
                    entry.hasReadyFrame = true;
                }
                if (outJustLoaded && entry.readyFrame == frameSerial) {
                    *outJustLoaded = true;
                }
                return &entry.boneView;
            }
            return nullptr;
        }

        AnimLoadRequest req;
        req.modelKey = modelKey;
        req.seqIndex = resolvedSeq;

        // Prioritize AFID FileDataID entries (skeleton own/parent AFID + model AFID), then stock <stem>%04u-%02u.anim.
        if (model.hasSkeleton) {
            const uint32_t firstFdid = seq.fromParentSkel
                                           ? FindAfid(model.skeleton.parentAnimFileIds, seq.id, seq.variationIndex)
                                           : FindAfid(model.skeleton.animFileIds, seq.id, seq.variationIndex);
            const uint32_t secondFdid = seq.fromParentSkel
                                            ? FindAfid(model.skeleton.animFileIds, seq.id, seq.variationIndex)
                                            : FindAfid(model.skeleton.parentAnimFileIds, seq.id, seq.variationIndex);
            if (firstFdid != 0u) {
                AppendUniqueCandidate(req.candidatePaths, std::format("fdid\\{}.anim", firstFdid));
            }
            if (secondFdid != 0u) {
                AppendUniqueCandidate(req.candidatePaths, std::format("fdid\\{}.anim", secondFdid));
            }
        }
        if (const uint32_t modelFdid = FindAfid(model.cpuModel.animFileIds, seq.id, seq.variationIndex);
            modelFdid != 0u) {
            AppendUniqueCandidate(req.candidatePaths, std::format("fdid\\{}.anim", modelFdid));
        }

        const std::string stem = DeriveStem(model.m2Path);
        if (!stem.empty()) {
            AppendUniqueCandidate(req.candidatePaths,
                                  std::format("{}{:04d}-{:02d}.anim", stem, seq.id, seq.variationIndex));
        }

        auto entry   = std::make_unique<LoadedAnim>();
        entry->state = req.candidatePaths.empty() ? M2AssetState::Failed : M2AssetState::Loading;
        const bool shouldQueue = !req.candidatePaths.empty();
        m_loadedAnims.emplace(key, std::move(entry));

        if (shouldQueue) {
            std::lock_guard lock(m_mutex);
            if (!m_stopping) {
                m_animRequestQueue.push_back(std::move(req));
                ++m_externalAnimsLoading;
                m_cv.notify_one();
            }
        }
        return nullptr;
    }

    const animation::ExternalAnimView* M2AssetCache::GetOrRequestModelAnim(uint64_t modelKey,
                                                                           uint32_t seqIndex,
                                                                           uint64_t frameSerial,
                                                                           bool* outJustLoaded) {
        if (!GetOrRequestAnim(modelKey, seqIndex, frameSerial, outJustLoaded)) {
            return nullptr;
        }
        auto modelIt = m_models.find(modelKey);
        if (modelIt == m_models.end() || !modelIt->second) {
            return nullptr;
        }
        const GpuM2Model& model = *modelIt->second;
        const std::span<const vulkan::m2::M2Sequence> sequences =
            model.hasSkeleton ? std::span<const vulkan::m2::M2Sequence>(model.skeleton.sequences)
                              : std::span<const vulkan::m2::M2Sequence>(model.cpuModel.sequences);
        const uint32_t resolvedSeq = animation::ResolveSequenceIndex(sequences, seqIndex);
        auto           it          = m_loadedAnims.find(AnimCacheKey{ modelKey, resolvedSeq });
        if (it != m_loadedAnims.end() && it->second && it->second->state == M2AssetState::Ready) {
            return &it->second->modelView;
        }
        return nullptr;
    }

} // namespace wxl::vulkan::render::m2
