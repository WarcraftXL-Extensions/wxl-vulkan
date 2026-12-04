/// Native M2 eligibility checks and BLP texture path normalization for the native M2 bridge.

#include "gx/nativem2/NativeM2Internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        /// Returns true if @p name matches a synthetic runtime-supplied texture basename (case-insensitive).
        bool IsSyntheticTextureName(std::string_view raw) noexcept
        {
            const size_t           sep  = raw.find_last_of("\\/");
            const std::string_view base = (sep != std::string_view::npos) ? raw.substr(sep + 1u) : raw;
            auto                   eq   = [](std::string_view a, const char* b, size_t bLen) noexcept -> bool {
                return a.size() == bLen && _strnicmp(a.data(), b, bLen) == 0;
            };
            return eq(base, "SolidTexture", 12u) ||
                   eq(base, "SolidTexture.blp", 16u) ||
                   eq(base, "CharacterBaseSkinShared", 23u) ||
                   eq(base, "CharacterBaseSkinShared.blp", 27u);
        }
    } // namespace

    std::string NormalizeTexturePath(std::string_view raw)
    {
        while (!raw.empty() && (raw.front() == '\\' || raw.front() == '/'))
        {
            raw.remove_prefix(1u);
        }
        if (raw.empty() || IsSyntheticTextureName(raw))
        {
            return {};
        }
        std::string  out(raw);
        const size_t dot = out.find_last_of('.');
        const size_t sep = out.find_last_of("\\/");
        const bool   hasBlpOrTga =
            (dot != std::string::npos && (sep == std::string::npos || dot > sep) &&
             out.size() - dot == 4u &&
             (_strnicmp(out.c_str() + dot, ".blp", 4u) == 0 ||
              _strnicmp(out.c_str() + dot, ".tga", 4u) == 0));
        if (!hasBlpOrTga)
        {
            out += ".blp";
        }
        return out;
    }

    bool EvaluateSharedEligibility(const void* shared, SharedEntry& out, PendingModel& outModel)
    {
        out              = {};
        out.rejectReason = RejectReason::Invalid;
        if (!shared) return false;

        const void* data     = ReadAt<const void*>(shared, kSharedDataOff);
        const void* skinData = ReadAt<const void*>(shared, kSharedSkinDataOff);
        out.dataPtr          = data;
        out.fileNameHash     = ReadAt<uint32_t>(shared, kSharedFileNameHashOff);
        if (!data || !skinData) return false;

        if (ReadAt<uint32_t>(data, kM2MagicOff) != kM2MagicMD20) return false;

        const char*  rawName = static_cast<const char*>(shared) + kSharedFileNameOff;
        const size_t nameLen = strnlen(rawName, 260u);
        if (nameLen == 0u || nameLen >= 260u) return false;

        const M2MemArray seqs = ReadAt<M2MemArray>(data, kM2SequencesOff);
        out.multiSequence     = (seqs.count > 1u);

        // Accept rigid static and animated M2 models up to kMaxNativeM2Bones; external .anim files
        // and animated M2Color / M2TextureTransform / M2TextureWeight tracks evaluate natively on x64.
        const M2MemArray bones = ReadAt<M2MemArray>(data, kM2BonesOff);
        if (bones.count > kMaxNativeM2Bones)
        {
            out.rejectReason = RejectReason::Bones;
            return false;
        }
        out.boneCount = static_cast<uint16_t>(bones.count);
        if (bones.count > 0u && bones.ptr == 0u)
        {
            return false;
        }

        const M2MemArray textures = ReadAt<M2MemArray>(data, kM2TexturesOff);
        if (textures.count > wxl::host::capture::kNativeM2MaxTextures) return false;
        const auto* texPtrs = ReadAt<const void* const*>(shared, kSharedTexturesOff);

        const uint32_t m2Version = ReadAt<uint32_t>(data, kM2VersionOff);
        out.textureCount         = static_cast<uint16_t>(textures.count);
        out.hasReplTextures      = false;
        out.dynamicStaticTexMask = 0ull;

        outModel = {};
        outModel.m2Path.assign(rawName, nameLen);
        outModel.modelKey = HashM2Path(outModel.m2Path);
        outModel.texturePaths.reserve(textures.count);

        if (textures.count > 0u)
        {
            if (textures.ptr == 0u) return false;
            const auto* tBase = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(textures.ptr));
            for (uint32_t i = 0u; i < textures.count; ++i)
            {
                const uint8_t* rec = tBase + static_cast<size_t>(i) * kM2TextureSize;
                if (ReadAt<uint32_t>(rec, 0x00) != 0u)
                {
                    // Replaceable textures are resolved per instance via M2TX overrides.
                    out.hasReplTextures = true;
                    outModel.texturePaths.emplace_back();
                    continue;
                }

                std::string resolved;
                bool        isSynthetic = false;
                if (texPtrs && texPtrs[i])
                {
                    const char*  ctexName = static_cast<const char*>(texPtrs[i]) + kTextureFilenameOff;
                    const size_t clen     = strnlen(ctexName, 260u);
                    if (clen > 0u && clen < 260u)
                    {
                        const std::string_view rawView(ctexName, clen);
                        if (IsSyntheticTextureName(rawView))
                        {
                            isSynthetic = true;
                        }
                        else
                        {
                            resolved = NormalizeTexturePath(rawView);
                        }
                    }
                }
                if (resolved.empty() && !isSynthetic)
                {
                    const M2MemArray fn = ReadAt<M2MemArray>(rec, 0x08);
                    if (fn.count > 0u && fn.ptr != 0u && fn.count <= wxl::host::capture::kNativeM2MaxPathBytes)
                    {
                        const char*            s = reinterpret_cast<const char*>(static_cast<uintptr_t>(fn.ptr));
                        const std::string_view rawFn(s, strnlen(s, fn.count));
                        if (IsSyntheticTextureName(rawFn))
                        {
                            isSynthetic = true;
                        }
                        else
                        {
                            resolved = NormalizeTexturePath(rawFn);
                        }
                    }
                }
                // Runtime-supplied synthetic static textures (e.g. SolidTexture) or classic MD20 slots
                // without a static filename resolve from their live GX texture via M2TX.
                if (resolved.empty() && (isSynthetic || m2Version < 272u) && i < 64u)
                {
                    out.dynamicStaticTexMask |= (1ull << i);
                }
                outModel.texturePaths.push_back(std::move(resolved));
            }
        }

        out.modelKey     = outModel.modelKey;
        out.eligible     = true;
        out.rejectReason = RejectReason::None;
        return true;
    }

    bool IsBatchMaterialNativeEligible(const void* data, const void* batch, bool isTransparentPass) noexcept
    {
        if (!data || !batch) return false;
        if ((ReadAt<uint8_t>(batch, kM2BatchFlagsOff) & kM2BatchFlagProjected) != 0u) return false;
        const uint16_t   matIdx    = ReadAt<uint16_t>(batch, kM2BatchMaterialIdxOff);
        const M2MemArray materials = ReadAt<M2MemArray>(data, kM2MaterialsOff);
        if (matIdx >= materials.count || materials.ptr == 0u) return false;

        const auto*    matPtr    = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(materials.ptr)) +
                                   static_cast<size_t>(matIdx) * kM2MaterialSize;
        const uint16_t matFlags  = ReadAt<uint16_t>(matPtr, 0x00);
        const uint16_t blendMode = ReadAt<uint16_t>(matPtr, 0x02);
        if (isTransparentPass)
        {
            if (blendMode < 2u || blendMode > 6u) return false;
        }
        else
        {
            if (blendMode > 1u || (matFlags & 0x18u) != 0u) return false;
        }

        const uint32_t m2Version = ReadAt<uint32_t>(data, kM2VersionOff);
        const uint16_t rawShader = ReadAt<uint16_t>(batch, kM2BatchShaderOff);
        const uint16_t geosetIdx = ReadAt<uint16_t>(batch, kM2BatchGeosetIdxOff);
        if (m2Version < 272u && rawShader == 0x8000u) return false;
        if (m2Version >= 274u && (geosetIdx & 0x02u) != 0u) return false;
        if ((rawShader & 0x8000u) != 0u)
        {
            const uint16_t eff = static_cast<uint16_t>(rawShader & 0x7FFFu);
            if (eff == 19u || eff == 21u || eff == 25u || eff == 33u || eff == 34u || eff == 35u) return false;
        }
        return true;
    }

    uint8_t ComputeQuantizedFadeAlpha(float elemAlpha,
                                      bool isModernLodFade,
                                      float effAlpha,
                                      float fadeAlpha) noexcept
    {
        const float    ea       = isModernLodFade ? 1.0f : (std::isfinite(elemAlpha) ? elemAlpha : 1.0f);
        const float    fa       = std::isfinite(effAlpha) ? effAlpha : 1.0f;
        const float    ma       = std::isfinite(fadeAlpha) ? fadeAlpha : 1.0f;
        const float    combined = std::clamp(ea * fa * ma, 0.0f, 1.0f);
        const uint32_t q        = static_cast<uint32_t>(combined * 255.0f + 0.5f);
        return static_cast<uint8_t>((std::min)(q, 255u));
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
