/// Per-instance replaceable and composited texture sampling for the native M2 bridge.

#include "gx/nativem2/NativeM2Textures.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        /// Returns true if submesh @p submeshIdx is visible under @p vis.
        inline bool IsSubmeshVisible(const SampledSubmeshVis& vis, uint16_t submeshIdx) noexcept
        {
            if (vis.allVisible || submeshIdx >= 256u)
            {
                return true;
            }
            return (vis.mask[submeshIdx >> 6u] & (1ull << (submeshIdx & 63u))) != 0ull;
        }

        /// Computes a 64-bit bitmask of M2ModelData::textures indices referenced by visible batches in the active pass.
        uint64_t ComputeRequiredPassTexMask(const void* data,
                                            const void* skinData,
                                            const SampledSubmeshVis& vis,
                                            bool isTransparentPass) noexcept
        {
            if (!data || !skinData) return 0ull;
            const M2MemArray skinBatches = ReadAt<M2MemArray>(skinData, kM2SkinBatchesOff);
            const M2MemArray materials   = ReadAt<M2MemArray>(data, kM2MaterialsOff);
            const M2MemArray texLookup   = ReadAt<M2MemArray>(data, kM2TexLookupOff);
            if (skinBatches.count == 0u || skinBatches.ptr == 0u || skinBatches.count > 2048u ||
                materials.count == 0u || materials.ptr == 0u || texLookup.count == 0u || texLookup.ptr == 0u)
            {
                return 0ull;
            }

            const auto* bBase = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(skinBatches.ptr));
            const auto* mBase = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(materials.ptr));
            const auto* tLut  = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(texLookup.ptr));

            uint64_t mask = 0ull;
            for (uint32_t bi = 0u; bi < skinBatches.count; ++bi)
            {
                const uint8_t* bat = bBase + static_cast<size_t>(bi) * kM2BatchSize;
                if ((ReadAt<uint8_t>(bat, kM2BatchFlagsOff) & kM2BatchFlagProjected) != 0u) continue;
                const uint16_t matIdx = ReadAt<uint16_t>(bat, kM2BatchMaterialIdxOff);
                if (matIdx >= materials.count) continue;
                const uint16_t blendMode = ReadAt<uint16_t>(mBase + static_cast<size_t>(matIdx) * kM2MaterialSize, 0x02);
                if (isTransparentPass ? (blendMode < 2u || blendMode > 6u) : (blendMode > 1u)) continue;

                const uint16_t submeshIdx = ReadAt<uint16_t>(bat, kM2BatchSubmeshIdxOff);
                if (!IsSubmeshVisible(vis, submeshIdx)) continue;

                uint16_t       texCount = ReadAt<uint16_t>(bat, kM2BatchTexCountOff);
                const uint16_t texCombo = ReadAt<uint16_t>(bat, kM2BatchTexComboOff);
                if (texCount > 4u) texCount = 4u;
                for (uint16_t t = 0u; t < texCount; ++t)
                {
                    const uint32_t lutIdx = static_cast<uint32_t>(texCombo) + t;
                    if (lutIdx < texLookup.count)
                    {
                        const uint16_t modelTexIdx = tLut[lutIdx];
                        if (modelTexIdx < 64u)
                        {
                            mask |= (1ull << modelTexIdx);
                        }
                    }
                }
            }
            return mask;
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

    bool SampleModelTexOverrides(const void* model,
                                 const void* shared,
                                 const void* data,
                                 const void* skinData,
                                 const SampledSubmeshVis& submeshVis,
                                 uint64_t dynamicStaticTexMask,
                                 SampledTexOverrides& out,
                                 bool isTransparentPass)
    {
        out.entries.clear();
        out.hash = 0xCBF29CE484222325ull;
        if (!model || !data)
        {
            return false;
        }

        const M2MemArray textures = ReadAt<M2MemArray>(data, kM2TexturesOff);
        if (textures.count == 0u || textures.ptr == 0u || textures.count > wxl::host::capture::kNativeM2MaxTextures)
        {
            return true;
        }

        const auto*    modelTexPtrs  = ReadAt<const void* const*>(model, kModelTexturesOff);
        const auto*    sharedTexPtrs = shared ? ReadAt<const void* const*>(shared, kSharedTexturesOff) : nullptr;
        const uint64_t requiredMask  = ComputeRequiredPassTexMask(data, skinData, submeshVis, isTransparentPass);
        void*          gxDevice      = *reinterpret_cast<void* const*>(kGxDevicePtrAddr);
        const auto*    tBase         = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(textures.ptr));

        for (uint32_t i = 0u; i < textures.count; ++i)
        {
            const uint8_t* rec           = tBase + static_cast<size_t>(i) * kM2TextureSize;
            const uint32_t type          = ReadAt<uint32_t>(rec, 0x00u);
            const bool     dynamicStatic = (type == 0u) && (i < 64u) && ((dynamicStaticTexMask & (1ull << i)) != 0ull);
            if (type == 0u && !dynamicStatic)
            {
                continue;
            }

            const bool  isRequired = (i < 64u) && ((requiredMask & (1ull << i)) != 0ull);
            const void* ctex       = (modelTexPtrs && modelTexPtrs[i])
                                         ? modelTexPtrs[i]
                                         : ((dynamicStatic && sharedTexPtrs) ? sharedTexPtrs[i] : nullptr);
            if (!ctex)
            {
                if (isRequired)
                {
                    return false;
                }
                continue;
            }

            const void*  gxTex    = ReadAt<const void*>(ctex, kTextureGxTexOff);
            const char*  rawName  = static_cast<const char*>(ctex) + kTextureFilenameOff;
            const size_t rawLen   = strnlen(rawName, 260u);
            std::string  blpPath;
            if (rawLen > 0u && rawLen < 260u)
            {
                blpPath = NormalizeTexturePath(std::string_view(rawName, rawLen));
            }

            SampledTexOverride entry{};
            entry.texIndex = static_cast<uint16_t>(i);

            if (blpPath.empty())
            {
                // Runtime-composited or dynamic texture (e.g. PlayerHdSheet, baked character skin):
                // ensure its live CGxTex* (or SKN1 recipe) is synced to the host and bind by GX texture ID.
                const uint64_t gxId = (gxTex && gxDevice) ? wxl::vulkan::extension::gx::capture::EnsureGxTextureSent(gxDevice, gxTex) : 0u;
                if (gxId == 0u)
                {
                    if (isRequired)
                    {
                        return false;
                    }
                    continue;
                }
                entry.kind    = wxl::host::capture::kNativeM2TexOverrideGxTexId;
                entry.gxTexId = gxId;
            }
            else if (gxTex && wxl::vulkan::extension::gx::capture::IsGxTextureKnown(gxTex))
            {
                // File-backed texture already resident in the host GX texture table: reuse directly with zero duplication.
                entry.kind    = wxl::host::capture::kNativeM2TexOverrideGxTexId;
                entry.gxTexId = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(gxTex));
            }
            else
            {
                // File-backed BLP not yet in GX: load asynchronously in M2AssetCache's deduplicated GpuOnly VRAM cache.
                entry.kind    = wxl::host::capture::kNativeM2TexOverrideBlpPath;
                entry.blpPath = std::move(blpPath);
            }

            HashBytes(out.hash, &entry.texIndex, sizeof(entry.texIndex));
            HashBytes(out.hash, &entry.kind, sizeof(entry.kind));
            if (entry.kind == wxl::host::capture::kNativeM2TexOverrideGxTexId)
            {
                HashBytes(out.hash, &entry.gxTexId, sizeof(entry.gxTexId));
            }
            else
            {
                HashBytes(out.hash, entry.blpPath.data(), entry.blpPath.size());
            }
            out.entries.push_back(std::move(entry));
        }

        return true;
    }

    void QueueDeltaTexOverrides(uint32_t slotId,
                                bool& hadOverrides,
                                uint64_t& lastHash,
                                const SampledTexOverrides& sampled,
                                std::vector<PendingTexOverride>& pending)
    {
        if (sampled.entries.empty())
        {
            if (hadOverrides)
            {
                PendingTexOverride clr{};
                clr.slotId = slotId;
                clr.kind   = wxl::host::capture::kNativeM2TexOverrideClear;
                pending.push_back(std::move(clr));
                hadOverrides = false;
                lastHash     = 0u;
            }
            return;
        }

        if (hadOverrides && lastHash == sampled.hash)
        {
            return;
        }

        if (hadOverrides)
        {
            PendingTexOverride clr{};
            clr.slotId = slotId;
            clr.kind   = wxl::host::capture::kNativeM2TexOverrideClear;
            pending.push_back(std::move(clr));
        }

        for (const SampledTexOverride& e : sampled.entries)
        {
            PendingTexOverride rec{};
            rec.slotId   = slotId;
            rec.texIndex = e.texIndex;
            rec.kind     = e.kind;
            rec.gxTexId  = e.gxTexId;
            rec.blpPath  = e.blpPath;
            pending.push_back(std::move(rec));
        }
        hadOverrides = true;
        lastHash     = sampled.hash;
    }

    uint32_t FlushPendingTexOverrides(std::vector<PendingTexOverride>& pending, uint64_t& outRingBytes)
    {
        if (pending.empty())
        {
            return 0u;
        }
        uint32_t                                      emitted = 0u;
        std::vector<wxl::host::capture::NativeM2TexOverrideView> views;
        size_t                                        at = 0u;
        while (at < pending.size())
        {
            const uint32_t batchCount = static_cast<uint32_t>(
                (std::min<size_t>)(pending.size() - at, wxl::host::capture::kNativeM2MaxTexOverridesPerChunk));
            views.clear();
            views.reserve(batchCount);
            for (uint32_t i = 0u; i < batchCount; ++i)
            {
                const PendingTexOverride& p = pending[at + i];
                wxl::host::capture::NativeM2TexOverrideView v{};
                v.slotId   = p.slotId;
                v.texIndex = p.texIndex;
                v.kind     = p.kind;
                v.gxTexId  = p.gxTexId;
                v.blpPath  = p.blpPath;
                views.push_back(v);
            }
            size_t bytes = 0u;
            if (wxl::vulkan::extension::gx::capture::NativeM2TexOverrides(views.data(), batchCount, &bytes))
            {
                outRingBytes += bytes;
                emitted += batchCount;
            }
            at += batchCount;
        }
        pending.clear();
        return emitted;
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
