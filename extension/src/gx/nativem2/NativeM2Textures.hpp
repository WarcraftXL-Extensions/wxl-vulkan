/// Per-instance replaceable and composited texture sampling for the native M2 bridge.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    struct SampledSubmeshVis;

    /// One resolved replaceable texture override for a CM2Model instance.
    struct SampledTexOverride
    {
        uint16_t    texIndex = 0u;
        uint8_t     kind     = 0u; ///< wxl::host::capture::NativeM2TexOverrideKind
        uint64_t    gxTexId  = 0u; ///< Live GX texture ID when kind == GxTexId
        std::string blpPath;       ///< Normalized BLP path when kind == BlpPath
    };

    /// Full replaceable texture override snapshot and delta hash for one CM2Model instance.
    struct SampledTexOverrides
    {
        std::vector<SampledTexOverride> entries;
        uint64_t                        hash = 0u;
    };

    /// Owned pending M2TX override record queued until FlushDraw.
    struct PendingTexOverride
    {
        uint32_t    slotId   = 0u;
        uint16_t    texIndex = 0u;
        uint8_t     kind     = 0u;
        uint64_t    gxTexId  = 0u;
        std::string blpPath;
    };

    /// Resolves replaceable textures (type > 0) and runtime-supplied static textures listed in @p dynamicStaticTexMask.
    /// Returns false if a texture required by a visible batch in the active pass is not ready yet.
    bool SampleModelTexOverrides(const void* model,
                                 const void* shared,
                                 const void* data,
                                 const void* skinData,
                                 const SampledSubmeshVis& submeshVis,
                                 uint64_t dynamicStaticTexMask,
                                 SampledTexOverrides& out,
                                 bool isTransparentPass = false);

    /// Appends delta M2TX records into @p pending whenever @p sampled differs from the slot's last state.
    void QueueDeltaTexOverrides(uint32_t slotId,
                                bool& hadOverrides,
                                uint64_t& lastHash,
                                const SampledTexOverrides& sampled,
                                std::vector<PendingTexOverride>& pending);

    /// Emits queued M2TX records in bounded chunks and clears @p pending. Returns the count of emitted records.
    uint32_t FlushPendingTexOverrides(std::vector<PendingTexOverride>& pending, uint64_t& outRingBytes);

} // namespace wxl::vulkan::extension::gx::nativem2::detail
