/// Async static and standalone replaceable BLP2 texture preparation and upload for M2AssetCache.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"

#include <format>
#include <string>
#include <vector>

namespace wxl::vulkan::render::m2 {

    namespace {

        /// Returns true if a normalized lowercase texture path names a synthetic runtime-supplied texture.
        bool IsSyntheticTextureName(std::string_view lowerNorm) noexcept {
            if (lowerNorm.empty()) {
                return false;
            }
            const size_t           sep  = lowerNorm.find_last_of('\\');
            const std::string_view base = (sep != std::string_view::npos) ? lowerNorm.substr(sep + 1u) : lowerNorm;
            return base == "solidtexture" || base == "solidtexture.blp" ||
                   base == "characterbaseskinshared" || base == "characterbaseskinshared.blp";
        }

        /// Normalizes a raw texture path, filtering synthetic names and appending ".blp" when missing.
        std::string EnsureBlpPath(std::string_view raw) {
            while (!raw.empty() && (raw.front() == '\\' || raw.front() == '/')) {
                raw.remove_prefix(1u);
            }
            if (raw.empty()) {
                return {};
            }
            const std::string lower = vulkan::m2::NormalizeM2Path(raw);
            if (IsSyntheticTextureName(lower)) {
                return {};
            }
            std::string out(raw);
            if (!lower.ends_with(".blp") && !lower.ends_with(".tga")) {
                out += ".blp";
            }
            return out;
        }

    } // namespace

    uint64_t M2AssetCache::PrepareModelStaticTextures(const M2ModelRequest& request,
                                                      StagedModel& out,
                                                      std::vector<uint8_t>& scratchBytes) {
        ankerl::unordered_dense::set<uint64_t> decodedInModel;
        uint64_t                               texUploadBytes = 0u;
        for (uint32_t i = 0u; i < out.model.textures.size(); ++i) {
            const vulkan::m2::M2Texture& tex = out.model.textures[i];
            if (tex.type != 0u) {
                continue;
            }

            std::vector<std::string> candidates;
            auto addCandidate = [&candidates](std::string p) {
                if (p.empty()) {
                    return;
                }
                const std::string norm = vulkan::m2::NormalizeM2Path(p);
                for (const std::string& existing : candidates) {
                    if (vulkan::m2::NormalizeM2Path(existing) == norm) {
                        return;
                    }
                }
                candidates.push_back(std::move(p));
            };
            bool hadSyntheticSource = false;
            if (i < request.texturePaths.size() && !request.texturePaths[i].empty()) {
                std::string_view raw = request.texturePaths[i];
                while (!raw.empty() && (raw.front() == '\\' || raw.front() == '/')) {
                    raw.remove_prefix(1u);
                }
                const std::string rawNorm = vulkan::m2::NormalizeM2Path(raw);
                if (IsSyntheticTextureName(rawNorm)) {
                    hadSyntheticSource = true;
                } else {
                    addCandidate(EnsureBlpPath(request.texturePaths[i]));
                    if (!raw.empty()) {
                        addCandidate(std::string(raw));
                    }
                }
            }
            if (!tex.filename.empty()) {
                const std::string fnNorm = vulkan::m2::NormalizeM2Path(tex.filename);
                if (IsSyntheticTextureName(fnNorm)) {
                    hadSyntheticSource = true;
                } else {
                    addCandidate(EnsureBlpPath(tex.filename));
                }
            }
            if (tex.fileDataId != 0u) {
                addCandidate(std::format("fdid\\{}.blp", tex.fileDataId));
            }
            if (candidates.empty()) {
                if (hadSyntheticSource) {
                    continue;
                }
                PreparedTextureSlot emptySlot;
                emptySlot.modelTextureIndex = i;
                emptySlot.failureReason     = std::format("{} tex[{}]: empty path and TXID=0", request.m2Path, i);
                out.staticTextures.push_back(std::move(emptySlot));
                continue;
            }

            PreparedTextureSlot slot;
            slot.modelTextureIndex = i;
            bool matchedExisting   = false;
            for (const std::string& cand : candidates) {
                const std::string norm = vulkan::m2::NormalizeM2Path(cand);
                const uint64_t    key  = vulkan::m2::HashM2Path(norm);
                bool              alreadyResident = false;
                {
                    std::lock_guard lock(m_mutex);
                    alreadyResident = m_residentTextureKeys.contains(key);
                }
                if (alreadyResident || decodedInModel.contains(key)) {
                    slot.normalizedPath  = norm;
                    slot.textureKey      = key;
                    slot.alreadyResident = true;
                    matchedExisting      = true;
                    break;
                }
            }

            if (!matchedExisting) {
                bool anyReadOk = false;
                for (const std::string& cand : candidates) {
                    scratchBytes.clear();
                    if (!m_desc.readFile(cand, scratchBytes)) {
                        continue;
                    }
                    anyReadOk = true;
                    if (core::PrepareBlpForGpu(scratchBytes.data(), scratchBytes.size(), slot.blp)) {
                        slot.normalizedPath = vulkan::m2::NormalizeM2Path(cand);
                        slot.textureKey     = vulkan::m2::HashM2Path(slot.normalizedPath);
                        slot.loaded         = true;
                        decodedInModel.insert(slot.textureKey);
                        texUploadBytes += slot.blp.data.size();
                        break;
                    }
                }
                if (!slot.loaded) {
                    slot.normalizedPath = vulkan::m2::NormalizeM2Path(candidates.front());
                    slot.textureKey     = vulkan::m2::HashM2Path(slot.normalizedPath);
                    slot.failureReason  = std::format("'{}' ({})", candidates.front(),
                                                      anyReadOk ? "PrepareBlpForGpu failed" : "readFile failed");
                }
            }
            out.staticTextures.push_back(std::move(slot));
        }
        return texUploadBytes;
    }

    uint32_t M2AssetCache::GetOrRequestTexture(std::string_view blpPath, uint64_t* outTexKey) {
        if (outTexKey) {
            *outTexKey = 0u;
        }
        const std::string resolved = EnsureBlpPath(blpPath);
        if (resolved.empty()) {
            return core::kNoSlot;
        }
        const std::string norm = vulkan::m2::NormalizeM2Path(resolved);
        const uint64_t    key  = vulkan::m2::HashM2Path(norm);
        if (outTexKey) {
            *outTexKey = key;
        }

        if (auto it = m_textures.find(key); it != m_textures.end()) {
            if (m_standaloneTexStates.emplace(key, M2AssetState::Ready).second) {
                ++it->second.refCount;
                ++m_textureDedupHits;
            }
            return it->second.bindlessSlot;
        }

        auto stIt = m_standaloneTexStates.find(key);
        if (stIt != m_standaloneTexStates.end()) {
            return core::kNoSlot;
        }

        m_standaloneTexStates.emplace(key, M2AssetState::Loading);
        StandaloneTexRequest req;
        req.texKey         = key;
        req.path           = resolved;
        req.normalizedPath = norm;
        {
            std::lock_guard lock(m_mutex);
            if (!m_stopping) {
                m_texRequestQueue.push_back(std::move(req));
                m_cv.notify_one();
            }
        }
        return core::kNoSlot;
    }

    uint32_t M2AssetCache::GetTextureSlot(uint64_t texKey) const noexcept {
        if (texKey == 0u) {
            return core::kNoSlot;
        }
        auto it = m_textures.find(texKey);
        return (it != m_textures.end()) ? it->second.bindlessSlot : core::kNoSlot;
    }

    M2AssetCache::StagedStandaloneTex M2AssetCache::ExecuteStandaloneTexLoad(StandaloneTexRequest request) {
        StagedStandaloneTex out;
        out.texKey         = request.texKey;
        out.normalizedPath = request.normalizedPath;
        if (!m_desc.readFile || request.path.empty()) {
            out.failureReason = std::format("'{}' (no readFile callback)", request.path);
            return out;
        }

        std::vector<uint8_t> bytes;
        if (!m_desc.readFile(request.path, bytes)) {
            out.failureReason = std::format("'{}' (readFile failed)", request.path);
            return out;
        }
        if (!core::PrepareBlpForGpu(bytes.data(), bytes.size(), out.blp)) {
            out.failureReason = std::format("'{}' (PrepareBlpForGpu failed)", request.path);
            return out;
        }
        out.loaded = true;
        return out;
    }

    uint32_t M2AssetCache::FlushStandaloneTextures(VkCommandBuffer cmd,
                                                   core::Ring& staging,
                                                   core::Frames* frames,
                                                   uint64_t& inOutBytesUploaded) {
        std::vector<StagedStandaloneTex> ready;
        {
            std::lock_guard lock(m_mutex);
            uint64_t plannedBytes = 0u;
            while (!m_readyTexQueue.empty()) {
                const uint64_t nextBytes = m_readyTexQueue.front().blp.data.size();
                if (!ready.empty() && plannedBytes + nextBytes > m_desc.maxBytesPerFlush) {
                    break;
                }
                plannedBytes += nextBytes;
                ready.push_back(std::move(m_readyTexQueue.front()));
                m_readyTexQueue.pop_front();
            }
        }

        uint32_t uploaded = 0u;
        for (const StagedStandaloneTex& st : ready) {
            if (auto texIt = m_textures.find(st.texKey); texIt != m_textures.end()) {
                ++texIt->second.refCount;
                ++m_textureDedupHits;
                m_standaloneTexStates[st.texKey] = M2AssetState::Ready;
                continue;
            }
            if (st.loaded) {
                uint32_t bindlessSlot  = core::kNoSlot;
                uint64_t uploadedBytes = 0u;
                if (UploadTexture(cmd, staging, frames, st.texKey, st.blp, bindlessSlot, uploadedBytes)) {
                    m_standaloneTexStates[st.texKey] = M2AssetState::Ready;
                    ++uploaded;
                    inOutBytesUploaded += uploadedBytes;
                    continue;
                }
                ++m_textureFailures;
                if (m_firstTextureFailure.empty()) {
                    m_firstTextureFailure = std::format("'{}' (UploadTexture failed)", st.normalizedPath);
                }
            } else {
                ++m_textureFailures;
                if (m_firstTextureFailure.empty()) {
                    m_firstTextureFailure = !st.failureReason.empty()
                                                ? st.failureReason
                                                : std::format("'{}' (not loaded)", st.normalizedPath);
                }
            }
            m_standaloneTexStates[st.texKey] = M2AssetState::Failed;
        }
        return uploaded;
    }

} // namespace wxl::vulkan::render::m2
