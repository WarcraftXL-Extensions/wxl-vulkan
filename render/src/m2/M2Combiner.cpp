/// WoW MD20/MD21 M2 batch combiner, UV slot, and opaque/transparent draw filtering helpers.

#include "m2/M2Combiner.hpp"

#include <algorithm>

namespace wxl::vulkan::render::m2::detail {

    void ResolveBatchCombiner(const vulkan::m2::M2ModelData& m,
                              const vulkan::m2::M2Batch& b,
                              uint16_t blendMode,
                              uint16_t& outShaderId,
                              int16_t (&outTexCoords)[4],
                              bool& outSkipBatch) noexcept {
        outSkipBatch        = false;
        const bool isRetail = m.isChunkedMd21 || m.version >= 272u;

        // Projected ground decals (flags & 0x20), classic MD20 merged-layer sentinel (0x8000),
        // and BfA+ projected decals stay on the legacy DrawBatchProj path.
        if ((b.flags & 0x20u) != 0u ||
            (!isRetail && b.shaderId == 0x8000u) ||
            (m.version >= 274u && (b.geosetIndex & 0x02u) != 0u)) {
            outSkipBatch = true;
            outShaderId  = 0u;
            return;
        }

        // Normalize raw M2 texUnitLookup entries (0 -> uv0, 1 -> uv1, <0 or >=2 -> envMap -1).
        for (uint16_t t = 0u; t < 4u; ++t) {
            if (outTexCoords[t] < 0 || outTexCoords[t] > 1) {
                outTexCoords[t] = -1;
            }
        }

        // 0x8000+ special / retail effect IDs normalized to internal 0x8001..0x800B codes consumed by M2.hlsl:
        //   0x8001 = Combiners_Opaque_Mod2xNA_Alpha (T1_Env)
        //   0x8002 = Combiners_Opaque_AddAlpha      (T1_Env / T1_T1 / T1_T2)
        //   0x8003 = Combiners_Opaque_AddAlpha_Alpha (T1_Env)
        //   0x8004 = Combiners_Opaque_Mod2xNA_Alpha_Add (3-tex T1_Env)
        //   0x8005 = Combiners_Mod_AddAlpha         (T1_Env / T1_T1)
        //   0x8006 = Combiners_Opaque_Alpha         (T1_T1)
        //   0x8007 = Combiners_Mod_Add              (T1_Env / T1_T1)
        //   0x8008 = Combiners_Mod_AddAlpha_Alpha   (T1_Env)
        //   0x8009 = Combiners_Opaque_Alpha_Alpha   (T1_T2)
        //   0x800B = Combiners_Opaque_ModNA_Alpha   (T1_Env)
        if ((b.shaderId & 0x8000u) != 0u) {
            const uint16_t raw = static_cast<uint16_t>(b.shaderId & 0x7FFFu);
            if (!isRetail) {
                switch (raw) {
                    case 1u: outShaderId = 0x8001u; outTexCoords[1] = -1; return;
                    case 2u: outShaderId = 0x8002u; outTexCoords[1] = -1; return;
                    case 3u: outShaderId = 0x8003u; outTexCoords[1] = -1; return;
                    default: outShaderId = 0x0011u; return;
                }
            }
            switch (raw) {
                case 0u:
                case 8u: case 12u: case 17u: case 20u: case 24u:
                    outShaderId = 0x8001u; outTexCoords[1] = -1; return;
                case 1u:
                    outShaderId = 0x8002u; outTexCoords[1] = -1; return;
                case 2u:
                    outShaderId = 0x8003u; outTexCoords[1] = -1; return;
                case 3u:
                    outShaderId = 0x8004u; outTexCoords[1] = -1; outTexCoords[2] = 0; return;
                case 4u:
                    outShaderId = 0x8005u; outTexCoords[1] = -1; return;
                case 6u:
                    outShaderId = 0x8005u; outTexCoords[1] = 0; return;
                case 5u: case 10u: case 29u:
                    outShaderId = 0x8002u; outTexCoords[1] = 0; return;
                case 9u:
                    outShaderId = 0x8008u; outTexCoords[1] = -1; return;
                case 15u: case 16u:
                    outShaderId = 0x8002u; outTexCoords[0] = 0; outTexCoords[1] = 1; return;
                case 18u:
                    outShaderId = 0x8009u; outTexCoords[0] = 0; outTexCoords[1] = 1; return;
                case 22u:
                    outShaderId = 0x800Bu; outTexCoords[1] = -1; return;
                case 23u:
                    outShaderId = 0x8006u; outTexCoords[1] = 0; return;
                case 7u: case 11u: case 13u:
                    outShaderId = 0x8007u; outTexCoords[1] = -1; return;
                case 14u:
                    outShaderId = 0x8007u; outTexCoords[1] = 0; return;
                default:
                    outShaderId = 0x0011u; return;
            }
        }

        if (isRetail) {
            // Retail MD21 skins already store the packed WoW shader ID in b.shaderId and leave texUnitLookup empty:
            // derive UV/env slots directly from shader bits, matching WoW GetEffect (0x00836600).
            outShaderId = b.shaderId;
            if (b.textureCount <= 1u) {
                outTexCoords[0] = (b.shaderId & 0x80u) ? -1 : ((b.shaderId & 0x4000u) ? 1 : 0);
            } else {
                outTexCoords[0] = (b.shaderId & 0x80u) ? -1 : 0;
                outTexCoords[1] = (b.shaderId & 0x08u) ? -1 : 1;
            }
            return;
        }

        if ((m.globalFlags & vulkan::m2::M2GlobalFlags::UseTextureCombinerCombo) == 0u) {
            const uint16_t op0 = (blendMode != 0u) ? 1u : 0u;
            outShaderId        = static_cast<uint16_t>(op0 << 4u);
            return;
        }

        uint16_t ops[2] = { 0u, 0u };
        const uint16_t n = (std::min)(b.textureCount, static_cast<uint16_t>(2u));
        for (uint16_t j = 0u; j < n; ++j) {
            const uint32_t idx = static_cast<uint32_t>(b.shaderId) + j;
            uint16_t op = (idx < m.texCombinerCombos.size()) ? m.texCombinerCombos[idx] : 0u;
            if (j == 0u && blendMode == 0u) {
                op = 0u;
            }
            ops[j] = static_cast<uint16_t>(op & 7u);
        }
        outShaderId = static_cast<uint16_t>((ops[0] << 4u) | ops[1]);
    }

    namespace {

        /// Returns true if a batch uses projected decals, classic merged-layer sentinel, or edge/depth-fade shaders.
        bool IsBatchExcludedFromNative(const vulkan::m2::M2ModelData& m, const vulkan::m2::M2Batch& b) noexcept {
            if ((b.flags & 0x20u) != 0u) {
                return true;
            }
            const bool isRetail = m.isChunkedMd21 || m.version >= 272u;
            if ((!isRetail && b.shaderId == 0x8000u) ||
                (m.version >= 274u && (b.geosetIndex & 0x02u) != 0u)) {
                return true;
            }
            if ((b.shaderId & 0x8000u) != 0u) {
                const uint16_t eff = static_cast<uint16_t>(b.shaderId & 0x7FFFu);
                if (eff == 19u || eff == 21u || eff == 25u || eff == 33u || eff == 34u || eff == 35u) {
                    return true;
                }
            }
            return false;
        }

    } // namespace

    bool ShouldDrawOpaqueBatch(const vulkan::m2::M2ModelData& m,
                               const vulkan::m2::M2Batch& b,
                               uint16_t& outMatFlags,
                               uint16_t& outBlendMode) noexcept {
        outMatFlags  = 0u;
        outBlendMode = 0u;
        if (b.materialIndex < m.materials.size()) {
            outMatFlags  = m.materials[b.materialIndex].flags;
            outBlendMode = m.materials[b.materialIndex].blendMode;
        }
        if (outBlendMode > 1u || (outMatFlags & 0x18u) != 0u) {
            return false;
        }
        return !IsBatchExcludedFromNative(m, b);
    }

    bool ShouldDrawTransparentBatch(const vulkan::m2::M2ModelData& m,
                                    const vulkan::m2::M2Batch& b,
                                    uint16_t& outMatFlags,
                                    uint16_t& outBlendMode) noexcept {
        outMatFlags  = 0u;
        outBlendMode = 0u;
        if (b.materialIndex < m.materials.size()) {
            outMatFlags  = m.materials[b.materialIndex].flags;
            outBlendMode = m.materials[b.materialIndex].blendMode;
        }
        if (outBlendMode < 2u || outBlendMode > 6u) {
            return false;
        }
        return !IsBatchExcludedFromNative(m, b);
    }

} // namespace wxl::vulkan::render::m2::detail
