// Native x64 WoW .skin profile parser with retail wide 32-bit indices & vertices.

#include "M2Binary.hpp"

#include <format>
#include <vector>

namespace wxl::vulkan::m2 {

    using namespace detail;

    bool ParseM2Skin(std::span<const uint8_t> bytes,
                     uint32_t modelVertexCount,
                     M2SkinData& out,
                     std::string& error,
                     bool isLodSkin) {
        out = {};
        error.clear();

        if (bytes.size() < kSkinHeaderSize) {
            error = std::format("SKIN buffer too small ({} < {})", bytes.size(), kSkinHeaderSize);
            return false;
        }
        if (RdU32(bytes, 0x00u) != kTagSKIN) {
            error = std::format("invalid SKIN magic 0x{:08X}", RdU32(bytes, 0x00u));
            return false;
        }

        const M2ArrayRef vertsArr   = RdArray(bytes, 0x04u);
        const M2ArrayRef idxArr     = RdArray(bytes, 0x0Cu);
        const M2ArrayRef bonesArr   = RdArray(bytes, 0x14u);
        const M2ArrayRef submeshArr = RdArray(bytes, 0x1Cu);
        const M2ArrayRef batchArr   = RdArray(bytes, 0x24u);
        const uint32_t   field2C    = RdU32(bytes, 0x2Cu);

        if (!CheckArrayBounds(bytes, vertsArr.offset, vertsArr.count, 2u) ||
            !CheckArrayBounds(bytes, idxArr.offset, idxArr.count, 2u) ||
            !CheckArrayBounds(bytes, bonesArr.offset, bonesArr.count, 4u) ||
            !CheckArrayBounds(bytes, submeshArr.offset, submeshArr.count, kSkinSectionSize) ||
            !CheckArrayBounds(bytes, batchArr.offset, batchArr.count, kSkinBatchSize)) {
            error = "SKIN header array out of bounds";
            return false;
        }

        if (isLodSkin) {
            out.vertexOffset = field2C;
            out.boneCountMax = 0u;
        } else {
            out.boneCountMax = field2C;
            out.vertexOffset = 0u;
        }

        const bool useWideVertices = (vertsArr.count > 0xFFFFu);
        out.usedWideVertices       = useWideVertices;

        out.submeshes.resize(submeshArr.count);
        size_t   totalEmittedIndices = 0u;
        uint32_t runningVertexStart  = 0u;

        std::vector<uint32_t> rawTriStarts(submeshArr.count);
        std::vector<uint16_t> rawVertStarts(submeshArr.count);
        for (uint32_t i = 0u; i < submeshArr.count; ++i) {
            const size_t at = static_cast<size_t>(submeshArr.offset) + static_cast<size_t>(i) * kSkinSectionSize;
            M2Submesh& sm   = out.submeshes[i];

            sm.geosetId        = RdU16(bytes, at + 0x00u);
            sm.level           = RdU16(bytes, at + 0x02u);
            const uint16_t rvs = RdU16(bytes, at + 0x04u);
            const uint16_t rvc = RdU16(bytes, at + 0x06u);
            const uint16_t ris = RdU16(bytes, at + 0x08u);
            const uint16_t ric = RdU16(bytes, at + 0x0Au);
            sm.boneCount       = RdU16(bytes, at + 0x0Cu);
            sm.boneComboIndex  = RdU16(bytes, at + 0x0Eu);
            sm.boneInfluences  = RdU16(bytes, at + 0x10u);
            sm.centerBoneIndex = RdU16(bytes, at + 0x12u);
            for (int k = 0; k < 3; ++k) {
                sm.centerBounds[k] = RdF32(bytes, at + 0x14u + static_cast<size_t>(k) * 4u);
                sm.sortCenter[k]   = RdF32(bytes, at + 0x20u + static_cast<size_t>(k) * 4u);
            }
            sm.sortRadius = RdF32(bytes, at + 0x2Cu);

            const uint32_t wideStart = (static_cast<uint32_t>(sm.level) << 16u) | static_cast<uint32_t>(ris);
            uint32_t       triStart  = ris;
            if (wideStart != ris && wideStart <= idxArr.count && ric <= idxArr.count - wideStart) {
                triStart            = wideStart;
                out.usedWideIndices = true;
            }
            if (triStart > idxArr.count || ric > idxArr.count - triStart) {
                error = std::format("SKIN submesh {} index range [{}, +{}] exceeds index array ({})",
                                    i, triStart, ric, idxArr.count);
                return false;
            }

            uint32_t resolvedVStart = rvs;
            if (useWideVertices) {
                if (runningVertexStart <= 0xFFFFu && static_cast<uint16_t>(runningVertexStart) != rvs) {
                    error = std::format("SKIN wide submesh {} vertexStart mismatch (expected {}, got {})",
                                        i, runningVertexStart, rvs);
                    return false;
                }
                if (runningVertexStart > vertsArr.count || rvc > vertsArr.count - runningVertexStart) {
                    error = std::format("SKIN wide submesh {} vertex range [{}, +{}] exceeds vertex lookup ({})",
                                        i, runningVertexStart, rvc, vertsArr.count);
                    return false;
                }
                resolvedVStart = runningVertexStart;
                runningVertexStart += rvc;
            } else {
                if (rvs > vertsArr.count || rvc > vertsArr.count - rvs) {
                    error = std::format("SKIN submesh {} vertex range [{}, +{}] exceeds vertex lookup ({})",
                                        i, rvs, rvc, vertsArr.count);
                    return false;
                }
            }

            rawTriStarts[i]  = triStart;
            rawVertStarts[i] = rvs;
            sm.vertexStart   = resolvedVStart;
            sm.vertexCount   = rvc;
            sm.indexStart    = static_cast<uint32_t>(totalEmittedIndices);
            sm.indexCount    = ric;
            totalEmittedIndices += ric;
        }

        out.indices.resize(totalEmittedIndices);
        size_t writeAt = 0u;
        for (uint32_t i = 0u; i < submeshArr.count; ++i) {
            const M2Submesh& sm       = out.submeshes[i];
            const uint32_t   triStart = rawTriStarts[i];
            const uint16_t   rvs      = rawVertStarts[i];
            for (uint32_t t = 0u; t < sm.indexCount; ++t) {
                const uint16_t rawIdx = RdU16(bytes, static_cast<size_t>(idxArr.offset) + static_cast<size_t>(triStart + t) * 2u);
                uint32_t       skinVertIdx = 0u;
                if (useWideVertices) {
                    const uint16_t localOffset = static_cast<uint16_t>(rawIdx - rvs);
                    skinVertIdx                = sm.vertexStart + static_cast<uint32_t>(localOffset);
                } else {
                    skinVertIdx = rawIdx;
                }
                if (skinVertIdx >= vertsArr.count) {
                    error = std::format("SKIN submesh {} index {} -> skin vertex {} out of bounds ({})",
                                        i, t, skinVertIdx, vertsArr.count);
                    return false;
                }
                const uint16_t lookupVal = RdU16(bytes, static_cast<size_t>(vertsArr.offset) + static_cast<size_t>(skinVertIdx) * 2u);
                const uint32_t highBank  = useWideVertices ? (skinVertIdx & ~0xFFFFu) : 0u;
                const uint64_t modelVert = static_cast<uint64_t>(out.vertexOffset) + static_cast<uint64_t>(highBank | lookupVal);
                if (modelVert >= modelVertexCount) {
                    error = std::format("SKIN submesh {} index {} -> model vertex {} out of bounds (modelVertexCount={})",
                                        i, t, modelVert, modelVertexCount);
                    return false;
                }
                out.indices[writeAt++] = static_cast<uint32_t>(modelVert);
            }
        }

        out.batches.resize(batchArr.count);
        for (uint32_t i = 0u; i < batchArr.count; ++i) {
            const size_t at = static_cast<size_t>(batchArr.offset) + static_cast<size_t>(i) * kSkinBatchSize;
            M2Batch& b      = out.batches[i];
            b.flags                  = bytes[at + 0x00u];
            b.priorityPlane          = static_cast<int8_t>(bytes[at + 0x01u]);
            b.shaderId               = RdU16(bytes, at + 0x02u);
            b.submeshIndex           = RdU16(bytes, at + 0x04u);
            b.geosetIndex            = RdU16(bytes, at + 0x06u);
            b.colorIndex             = RdU16(bytes, at + 0x08u);
            b.materialIndex          = RdU16(bytes, at + 0x0Au);
            b.materialLayer          = RdU16(bytes, at + 0x0Cu);
            b.textureCount           = RdU16(bytes, at + 0x0Eu);
            b.textureComboIndex      = RdU16(bytes, at + 0x10u);
            b.texCoordComboIndex     = RdU16(bytes, at + 0x12u);
            b.transparencyComboIndex = RdU16(bytes, at + 0x14u);
            b.texTransformComboIndex = RdU16(bytes, at + 0x16u);
            if (!out.submeshes.empty() && b.submeshIndex >= out.submeshes.size()) {
                error = std::format("SKIN batch {} submeshIndex {} out of bounds ({})",
                                    i, b.submeshIndex, out.submeshes.size());
                return false;
            }
        }

        return true;
    }

} // namespace wxl::vulkan::m2
