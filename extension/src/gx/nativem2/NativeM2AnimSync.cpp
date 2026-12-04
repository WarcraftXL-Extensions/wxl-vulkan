/// Per-instance CM2Model submesh visibility, split-body sequence, and procedural bone sampling helpers.

#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        inline constexpr uint32_t kMaxMaskedSubmeshes = 256u;
        inline constexpr uint32_t kMaxSanitySubmeshes = 4096u;
        inline constexpr uint32_t kBoneFlagProcedural = 0x80u;
        inline constexpr uint32_t kSplitTimeTolMs     = 2u;
        inline constexpr float    kBlendEpsilon       = 1.0e-4f;
        inline constexpr float    kSplitBlendTol      = 0.02f;

        struct BoneTrackSample
        {
            uint16_t seqIndex     = 0u;
            uint32_t timeMs       = 0u;
            uint16_t prevSeqIndex = 0u;
            uint32_t prevTimeMs   = 0u;
            float    blendFactor  = 0.0f;
            float    linearWeight = 0.0f;
            bool     hasBlend     = false;
        };

        /// Reads a single M2ModelBone's primary and cross-fade sequence state.
        bool ReadBoneTrack(const uint8_t* bone,
                           uint32_t seqCount,
                           uint32_t sceneTimeMs,
                           BoneTrackSample& out) noexcept
        {
            out = {};
            uint16_t seqIdx = ReadAt<uint16_t>(bone, kM2BoneSeqAnimIdxOff);
            uint32_t timeMs = ReadAt<uint32_t>(bone, kM2BoneSeqTimeOff);
            if (seqIdx == 0xFFFFu)
            {
                seqIdx = 0u;
                timeMs = 0u;
            }
            if (seqIdx >= seqCount)
            {
                return false;
            }

            const uint16_t secSeqIdx   = ReadAt<uint16_t>(bone, kM2BoneSecSeqAnimIdxOff);
            const uint32_t secTimeMs   = ReadAt<uint32_t>(bone, kM2BoneSecSeqTimeOff);
            const float    blendFactor = ReadAt<float>(bone, kM2BoneBlendFactorOff);
            if (!std::isfinite(blendFactor))
            {
                return false;
            }

            out.seqIndex    = seqIdx;
            out.timeMs      = timeMs;
            out.blendFactor = blendFactor;

            const bool blending = (blendFactor > kBlendEpsilon) && secSeqIdx < seqCount &&
                                  (secSeqIdx != seqIdx || secTimeMs != timeMs);
            if (blending)
            {
                // Recover linear blend progress t in [0, 1] because the host evaluator applies smoothstep(t).
                const uint32_t blendEnd    = ReadAt<uint32_t>(bone, kM2BoneBlendEndOff);
                const float    invBlendDur = ReadAt<float>(bone, kM2BoneInvBlendDurOff);
                const int32_t  remaining   = static_cast<int32_t>(blendEnd - sceneTimeMs);
                float          linearT     = 0.0f;
                if (remaining > 0 && invBlendDur > 0.0f && std::isfinite(invBlendDur))
                {
                    linearT = std::clamp(static_cast<float>(remaining) * invBlendDur, 0.0f, 1.0f);
                }
                else
                {
                    linearT = std::clamp(blendFactor, 0.0f, 1.0f);
                }
                if (linearT > kBlendEpsilon)
                {
                    out.prevSeqIndex = secSeqIdx;
                    out.prevTimeMs   = secTimeMs;
                    out.linearWeight = linearT;
                    out.hasBlend     = true;
                }
            }
            return true;
        }

        /// Returns true if a bone's live sequence and cross-fade state matches @p ref within split tolerances.
        bool BoneMatchesTrack(const uint8_t* bone, const BoneTrackSample& ref) noexcept
        {
            const uint16_t bSeq = ReadAt<uint16_t>(bone, kM2BoneSeqAnimIdxOff);
            if (bSeq != 0xFFFFu)
            {
                if (bSeq != ref.seqIndex)
                {
                    return false;
                }
                const uint32_t bTime = ReadAt<uint32_t>(bone, kM2BoneSeqTimeOff);
                const uint32_t diff  = (bTime >= ref.timeMs) ? (bTime - ref.timeMs) : (ref.timeMs - bTime);
                if (diff > kSplitTimeTolMs)
                {
                    return false;
                }
            }

            const float bBlend = ReadAt<float>(bone, kM2BoneBlendFactorOff);
            if (!std::isfinite(bBlend) || std::fabs(bBlend - ref.blendFactor) > kSplitBlendTol)
            {
                return false;
            }
            if (ref.hasBlend)
            {
                const uint16_t bSec = ReadAt<uint16_t>(bone, kM2BoneSecSeqAnimIdxOff);
                if (bSec != 0xFFFFu && bSec != ref.prevSeqIndex)
                {
                    return false;
                }
            }
            return true;
        }

        /// Folds bytes into an FNV-1a 64-bit hash state.
        inline void HashBytes(uint64_t& h, const void* ptr, size_t n) noexcept
        {
            const auto* bytes = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0u; i < n; ++i)
            {
                h = (h ^ bytes[i]) * 0x100000001B3ull;
            }
        }
    } // namespace

    bool SampleModelSubmeshVis(const void* model, const void* skinData, SampledSubmeshVis& out) noexcept
    {
        out = {};
        if (!model || !skinData)
        {
            return true;
        }

        const M2MemArray skinSections = ReadAt<M2MemArray>(skinData, kM2SkinSectionsOff);
        if (skinSections.count == 0u || skinSections.count > kMaxSanitySubmeshes)
        {
            return true;
        }

        const auto* vis = ReadAt<const uint32_t*>(model, kModelSkinSectionsOff);
        if (!vis)
        {
            return true;
        }

        uint64_t mask[4]    = { ~0ull, ~0ull, ~0ull, ~0ull };
        bool     allVisible = true;

        for (uint32_t i = 0u; i < skinSections.count; ++i)
        {
            if (vis[i] == 0u)
            {
                if (i >= kMaxMaskedSubmeshes)
                {
                    return false;
                }
                mask[i >> 6u] &= ~(1ull << (i & 63u));
                allVisible = false;
            }
        }

        std::memcpy(out.mask, mask, sizeof(out.mask));
        out.allVisible = allVisible;
        return true;
    }

    AnimSyncStatus SampleModelAnimState(const void* model,
                                        const void* data,
                                        uint32_t boneCount,
                                        uint32_t sceneTimeMs,
                                        SampledAnimState& out)
    {
        out.hasBlend          = false;
        out.hasUpperTrack     = false;
        out.upperHasBlend     = false;
        out.upperBoneMask[0]  = 0ull;
        out.upperBoneMask[1]  = 0ull;
        out.upperBoneMask[2]  = 0ull;
        out.upperBoneMask[3]  = 0ull;
        out.procBones.clear();
        out.procBonesHash     = 0xCBF29CE484222325ull;

        if (boneCount == 0u)
        {
            return AnimSyncStatus::NotNeeded;
        }
        if (!model || !data || boneCount > kMaxNativeM2Bones)
        {
            return AnimSyncStatus::Invalid;
        }

        const M2MemArray seqs = ReadAt<M2MemArray>(data, kM2SequencesOff);
        if (seqs.count == 0u || seqs.ptr == 0u || seqs.count > 4096u)
        {
            return AnimSyncStatus::NotNeeded;
        }

        const auto* bones = ReadAt<const uint8_t*>(model, kModelBonesOff);
        if (!bones)
        {
            return AnimSyncStatus::Invalid;
        }

        BoneTrackSample primary{};
        if (!ReadBoneTrack(bones, seqs.count, sceneTimeMs, primary))
        {
            return AnimSyncStatus::Invalid;
        }

        bool            hasUpper = false;
        BoneTrackSample upper{};

        for (uint32_t i = 0u; i < boneCount; ++i)
        {
            const uint8_t* b      = bones + static_cast<size_t>(i) * kM2ModelBoneSize;
            const uint32_t bFlags = ReadAt<uint32_t>(b, kM2BoneModelFlagsOff);
            const void*    proc   = ReadAt<const void*>(b, kM2BoneProcXformOff);
            if ((bFlags & kBoneFlagProcedural) != 0u && proc != nullptr)
            {
                float c44[16] = {};
                std::memcpy(c44, proc, sizeof(c44));
                if (!std::isfinite(c44[0]) || !std::isfinite(c44[1]) || !std::isfinite(c44[2]) ||
                    !std::isfinite(c44[4]) || !std::isfinite(c44[5]) || !std::isfinite(c44[6]) ||
                    !std::isfinite(c44[8]) || !std::isfinite(c44[9]) || !std::isfinite(c44[10]) ||
                    !std::isfinite(c44[12]) || !std::isfinite(c44[13]) || !std::isfinite(c44[14]))
                {
                    return AnimSyncStatus::ProceduralBone;
                }
                if (out.procBones.size() >= wxl::host::capture::kNativeM2MaxBoneOverridesPerSlot)
                {
                    return AnimSyncStatus::ProceduralBone;
                }
                wxl::host::capture::NativeM2BoneOverrideEntry entry{};
                entry.boneIndex = static_cast<uint16_t>(i);
                entry.flags     = 0u;
                wxl::host::capture::PackNativeM2BoneMatrix(c44, entry);
                HashBytes(out.procBonesHash, &entry, sizeof(entry));
                out.procBones.push_back(entry);
            }

            if (i == 0u || BoneMatchesTrack(b, primary))
            {
                continue;
            }

            if (!hasUpper)
            {
                if (!ReadBoneTrack(b, seqs.count, sceneTimeMs, upper))
                {
                    return AnimSyncStatus::Invalid;
                }
                hasUpper = true;
                out.upperBoneMask[i >> 6u] |= (1ull << (i & 63u));
            }
            else if (BoneMatchesTrack(b, upper))
            {
                out.upperBoneMask[i >> 6u] |= (1ull << (i & 63u));
            }
            else
            {
                // Three or more independent simultaneous bone sequence tracks fall back cleanly to DX9.
                return AnimSyncStatus::SplitBody;
            }
        }

        out.seqIndex     = primary.seqIndex;
        out.timeMs       = primary.timeMs;
        out.hasBlend     = primary.hasBlend;
        out.prevSeqIndex = primary.prevSeqIndex;
        out.prevTimeMs   = primary.prevTimeMs;
        out.blendWeight  = primary.linearWeight;

        if (hasUpper)
        {
            out.hasUpperTrack     = true;
            out.upperSeqIndex     = upper.seqIndex;
            out.upperTimeMs       = upper.timeMs;
            out.upperHasBlend     = upper.hasBlend;
            out.upperPrevSeqIndex = upper.prevSeqIndex;
            out.upperPrevTimeMs   = upper.prevTimeMs;
            out.upperBlendWeight  = upper.linearWeight;
        }
        return AnimSyncStatus::Synced;
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
