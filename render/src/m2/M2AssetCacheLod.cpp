/// Async worker-thread base and distance LOD skin (_lod01..03.skin) loader for M2AssetCache.

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "m2/M2Combiner.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::render::m2 {

    namespace {

        constexpr uint32_t kMaxAutoExtraLods = 3u; // _lod01.skin, _lod02.skin, _lod03.skin

        std::string DeriveModelStem(std::string_view m2Path) {
            std::string  stem(m2Path);
            const size_t dot = stem.find_last_of('.');
            const size_t sep = stem.find_last_of("\\/");
            if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) {
                stem.resize(dot);
            }
            return stem;
        }

        bool IsLodSkinPath(std::string_view path, size_t skinIndex) {
            if (skinIndex > 0u) {
                return true;
            }
            const std::string lower = vulkan::m2::NormalizeM2Path(path);
            return lower.find("_lod") != std::string::npos;
        }

        /// Resolves any animated color, texture weight, or UV transform track indices for @p b.
        /// Appends a compact slot to @p outAnimMats when at least one track is valid and returns its index (or 0xFFFF).
        uint16_t RegisterAnimatedMaterialSlot(const vulkan::m2::M2ModelData& model,
                                              const vulkan::m2::M2Batch& b,
                                              bool isOpaque,
                                              std::vector<GpuM2AnimatedBatchRef>& outAnimMats) {
            GpuM2AnimatedBatchRef ref{};
            if (b.colorIndex < model.colors.size()) {
                ref.colorIndex = b.colorIndex;
            }
            if (b.transparencyComboIndex < model.texTransparencyLookup.size()) {
                const uint16_t twIdx = model.texTransparencyLookup[b.transparencyComboIndex];
                if (twIdx < model.texWeights.size()) {
                    ref.transparencyIndex = twIdx;
                }
            }
            if (b.texTransformComboIndex < model.texTransformLookup.size()) {
                const uint16_t xf0 = model.texTransformLookup[b.texTransformComboIndex];
                if (xf0 < model.texTransforms.size()) {
                    ref.texTransform0 = xf0;
                }
            }
            if (b.textureCount >= 2u) {
                const uint32_t xf1Lookup = static_cast<uint32_t>(b.texTransformComboIndex) + 1u;
                if (xf1Lookup < model.texTransformLookup.size()) {
                    const uint16_t xf1 = model.texTransformLookup[xf1Lookup];
                    if (xf1 < model.texTransforms.size()) {
                        ref.texTransform1 = xf1;
                    }
                }
            }
            if (ref.colorIndex == 0xFFFFu && ref.transparencyIndex == 0xFFFFu &&
                ref.texTransform0 == 0xFFFFu && ref.texTransform1 == 0xFFFFu) {
                return 0xFFFFu;
            }
            if (outAnimMats.size() >= 0xFFFEu) {
                return 0xFFFFu;
            }
            ref.isOpaque = isOpaque ? 1u : 0u;
            const uint16_t slot = static_cast<uint16_t>(outAnimMats.size());
            outAnimMats.push_back(ref);
            return slot;
        }

        void AppendParsedSkinLod(const vulkan::m2::M2ModelData& model,
                                 vulkan::m2::M2SkinData&& skin,
                                 std::vector<uint32_t>& concatenatedIndices,
                                 std::vector<GpuM2SkinLod>& outLods,
                                 uint32_t& totalBatches) {
            GpuM2SkinLod lod;
            lod.indexOffset  = static_cast<uint32_t>(concatenatedIndices.size());
            lod.indexCount   = static_cast<uint32_t>(skin.indices.size());
            lod.batchOffset  = totalBatches;
            lod.batchCount   = static_cast<uint32_t>(skin.batches.size());
            lod.submeshCount = static_cast<uint32_t>(skin.submeshes.size());
            lod.submeshes    = std::move(skin.submeshes);
            lod.batches      = std::move(skin.batches);

            // Pre-filter Opaque/AlphaKey and Transparent (blendMode 2..6) draws once on the worker thread.
            lod.opaqueDraws.reserve(lod.batches.size());
            for (uint32_t bIdx = 0u; bIdx < lod.batches.size(); ++bIdx) {
                const vulkan::m2::M2Batch& b = lod.batches[bIdx];
                if (b.submeshIndex >= lod.submeshes.size()) {
                    continue;
                }
                const vulkan::m2::M2Submesh& sm = lod.submeshes[b.submeshIndex];
                if (sm.indexCount == 0u) {
                    continue;
                }
                uint16_t mf = 0u, bm = 0u;
                if (detail::ShouldDrawOpaqueBatch(model, b, mf, bm)) {
                    GpuM2OpaqueDraw od{};
                    od.firstIndex        = lod.indexOffset + sm.indexStart;
                    od.indexCount        = sm.indexCount;
                    od.batchIndex        = lod.batchOffset + bIdx;
                    od.submeshIndex      = b.submeshIndex;
                    od.geosetId          = sm.geosetId;
                    od.materialSlotIndex = RegisterAnimatedMaterialSlot(model, b, true, lod.animatedMaterials);
                    od.variant           = static_cast<uint8_t>(((bm == 1u) ? 2u : 0u) | (((mf & 0x04u) != 0u) ? 1u : 0u));
                    lod.opaqueDraws.push_back(od);
                } else if (detail::ShouldDrawTransparentBatch(model, b, mf, bm)) {
                    GpuM2TransparentDraw td{};
                    td.firstIndex        = lod.indexOffset + sm.indexStart;
                    td.indexCount        = sm.indexCount;
                    td.batchIndex        = lod.batchOffset + bIdx;
                    td.submeshIndex      = b.submeshIndex;
                    td.geosetId          = sm.geosetId;
                    td.materialFlags     = mf;
                    td.materialSlotIndex = RegisterAnimatedMaterialSlot(model, b, false, lod.animatedMaterials);
                    td.blendMode         = static_cast<uint8_t>(bm);
                    td.priorityPlane     = b.priorityPlane;
                    td.sortCenter[0]     = sm.sortCenter[0];
                    td.sortCenter[1]     = sm.sortCenter[1];
                    td.sortCenter[2]     = sm.sortCenter[2];
                    lod.transparentDraws.push_back(td);
                }
            }

            concatenatedIndices.insert(concatenatedIndices.end(), skin.indices.begin(), skin.indices.end());
            totalBatches += lod.batchCount;
            outLods.push_back(std::move(lod));
        }

    } // namespace

    bool M2AssetCache::LoadModelSkins(const M2ModelRequest& request,
                                      StagedModel& out,
                                      std::vector<uint8_t>& scratchBytes,
                                      uint32_t& outTotalBatches) {
        outTotalBatches                = 0u;
        const uint32_t modelVertCount  = static_cast<uint32_t>(out.model.vertices.size());
        const std::string stem         = DeriveModelStem(request.m2Path);

        // Explicit multi-skin list supplied by caller (e.g. tools or custom tests).
        if (request.skinPaths.size() > 1u) {
            for (size_t s = 0u; s < request.skinPaths.size(); ++s) {
                const std::string& skinPath = request.skinPaths[s];
                if (skinPath.empty()) {
                    continue;
                }
                scratchBytes.clear();
                bool skinReadOk = m_desc.readFile(skinPath, scratchBytes);
                if (!skinReadOk && s == 0u && !out.model.skinFileIds.empty() && out.model.skinFileIds[0] != 0u) {
                    skinReadOk = m_desc.readFile(std::format("fdid\\{}.skin", out.model.skinFileIds[0]), scratchBytes);
                }
                if (!skinReadOk) {
                    if (s == 0u) {
                        out.error = std::format("failed to read base SKIN '{}'", skinPath);
                        return false;
                    }
                    continue;
                }
                vulkan::m2::M2SkinData skin;
                std::string        skinErr;
                if (!vulkan::m2::ParseM2Skin(scratchBytes, modelVertCount, skin, skinErr, IsLodSkinPath(skinPath, s))) {
                    if (s == 0u) {
                        out.error = std::format("ParseM2Skin '{}': {}", skinPath, skinErr);
                        return false;
                    }
                    continue;
                }
                AppendParsedSkinLod(out.model, std::move(skin), out.concatenatedIndices, out.lods, outTotalBatches);
            }
            return !out.lods.empty();
        }

        // Default doodad/universal path: load base 00.skin, then auto-probe _lod01..03.skin asynchronously.
        const std::string basePath =
            (request.skinPaths.size() == 1u && !request.skinPaths[0].empty())
                ? request.skinPaths[0]
                : (stem + "00.skin");

        scratchBytes.clear();
        bool baseReadOk = m_desc.readFile(basePath, scratchBytes);
        if (!baseReadOk && !out.model.skinFileIds.empty() && out.model.skinFileIds[0] != 0u) {
            baseReadOk = m_desc.readFile(std::format("fdid\\{}.skin", out.model.skinFileIds[0]), scratchBytes);
        }
        if (!baseReadOk) {
            out.error = std::format("failed to read base SKIN '{}'", basePath);
            return false;
        }
        {
            vulkan::m2::M2SkinData baseSkin;
            std::string        skinErr;
            if (!vulkan::m2::ParseM2Skin(scratchBytes, modelVertCount, baseSkin, skinErr, IsLodSkinPath(basePath, 0u))) {
                out.error = std::format("ParseM2Skin '{}': {}", basePath, skinErr);
                return false;
            }
            AppendParsedSkinLod(out.model, std::move(baseSkin), out.concatenatedIndices, out.lods, outTotalBatches);
        }

        uint32_t maxExtraLods = kMaxAutoExtraLods;
        if (out.model.lodConfig.present) {
            maxExtraLods = (out.model.lodConfig.lodCount > 1u)
                               ? (std::min<uint32_t>)(kMaxAutoExtraLods, static_cast<uint32_t>(out.model.lodConfig.lodCount - 1u))
                               : 0u;
        }

        for (uint32_t lodIdx = 1u; lodIdx <= maxExtraLods; ++lodIdx) {
            const std::string lodPath = std::format("{}_lod{:02d}.skin", stem, lodIdx);
            scratchBytes.clear();
            bool lodReadOk = m_desc.readFile(lodPath, scratchBytes);
            if (!lodReadOk && (lodIdx - 1u) < out.model.lodSkinFileIds.size() &&
                out.model.lodSkinFileIds[lodIdx - 1u] != 0u) {
                lodReadOk = m_desc.readFile(std::format("fdid\\{}.skin", out.model.lodSkinFileIds[lodIdx - 1u]),
                                            scratchBytes);
            }
            if (!lodReadOk) {
                break; // stop probing at the first missing _lod0N.skin
            }

            vulkan::m2::M2SkinData lodSkin;
            std::string        lodErr;
            if (!vulkan::m2::ParseM2Skin(scratchBytes, modelVertCount, lodSkin, lodErr, /*isLodSkin=*/true)) {
                break;
            }
            if (lodSkin.indices.empty() || lodSkin.batches.empty()) {
                break;
            }
            AppendParsedSkinLod(out.model, std::move(lodSkin), out.concatenatedIndices, out.lods, outTotalBatches);
        }

        return !out.lods.empty();
    }

} // namespace wxl::vulkan::render::m2
