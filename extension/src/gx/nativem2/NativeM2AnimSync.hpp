/// Per-instance CM2Model submesh visibility, split-body sequence, and procedural bone sampling helpers.

#pragma once

#include "wxl/host/capture/NativeM2.hpp"

#include <cstdint>
#include <vector>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Result of sampling a CM2Model's per-submesh visibility array (m_skinSections).
    struct SampledSubmeshVis
    {
        uint64_t mask[4]    = { ~0ull, ~0ull, ~0ull, ~0ull };
        bool     allVisible = true;
    };

    /// Outcome of sampling a CM2Model's live skeletal animation state.
    enum class AnimSyncStatus : uint8_t
    {
        NotNeeded = 0,
        Synced,
        SplitBody,
        ProceduralBone,
        Invalid,
    };

    /// Live primary sequence, optional upper-body split track, and procedural bone overrides sampled from CM2Model::m_bones.
    struct SampledAnimState
    {
        uint16_t seqIndex          = 0u;
        uint16_t prevSeqIndex      = 0u;
        uint32_t timeMs            = 0u;
        uint32_t prevTimeMs        = 0u;
        float    blendWeight       = 0.0f;
        bool     hasBlend          = false;

        bool     hasUpperTrack     = false;
        uint16_t upperSeqIndex     = 0u;
        uint16_t upperPrevSeqIndex = 0u;
        uint32_t upperTimeMs       = 0u;
        uint32_t upperPrevTimeMs   = 0u;
        float    upperBlendWeight  = 0.0f;
        bool     upperHasBlend     = false;
        uint64_t upperBoneMask[4]  = {};

        std::vector<wxl::host::capture::NativeM2BoneOverrideEntry> procBones;
        uint64_t                                            procBonesHash = 0u;
    };

    /// Reads CM2Model::m_skinSections into a 256-bit submesh visibility mask.
    /// Returns false if a submesh at index >= 256 is hidden so the caller can fall back to DX9.
    bool SampleModelSubmeshVis(const void* model, const void* skinData, SampledSubmeshVis& out) noexcept;

    /// Samples up to two simultaneous sequence tracks (base + upper-body split) and procedural bone transforms.
    /// Returns SplitBody only when 3 or more distinct tracks are active simultaneously.
    AnimSyncStatus SampleModelAnimState(const void* model,
                                        const void* data,
                                        uint32_t boneCount,
                                        uint32_t sceneTimeMs,
                                        SampledAnimState& out);

} // namespace wxl::vulkan::extension::gx::nativem2::detail
