/// Bypass bookkeeping shared by the draw detours: cached shared-model eligibility and CM2SceneRender state settling.

#include "gx/nativem2/NativeM2Detours.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"
#include "gx/nativem2/NativeM2State.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Returns cached eligibility for @p curShared or evaluates and registers its model once.
    SharedEntry LookupOrEvaluateShared(const void* curShared, const void* data, BridgeState& st)
    {
        const uint32_t fnHash = ReadAt<uint32_t>(curShared, kSharedFileNameHashOff);
        auto           shIt   = st.sharedCache.find(curShared);
        if (shIt != st.sharedCache.end() && shIt->second.dataPtr == data && shIt->second.fileNameHash == fnHash)
        {
            return shIt->second;
        }
        SharedEntry  entry{};
        PendingModel pm;
        EvaluateSharedEligibility(curShared, entry, pm);
        st.sharedCache[curShared] = entry;
        if (entry.eligible && st.registeredModels.insert(entry.modelKey).second)
        {
            st.pendingModels.push_back(std::move(pm));
            ++st.modelsQueued;
        }
        return entry;
    }

    /// Populates CM2SceneRender::m_cur* pointers and marks m_curType = -1 after bypassing a draw so
    /// the client's end-of-element copy into m_prev* keeps pointers non-null while forcing state refresh.
    void SettleBypassedRenderPrev(void* self, const void* element, const void* data, BridgeState& st) noexcept
    {
        if (!self || !element || !data) return;
        auto* base = static_cast<uint8_t*>(self);

        const void* batch       = ReadAt<const void*>(element, kElementBatchOff);
        const void* skinSection = ReadAt<const void*>(element, kElementSkinSectionOff);
        const void* material    = nullptr;
        if (batch)
        {
            const uint16_t   matIdx    = ReadAt<uint16_t>(batch, kM2BatchMaterialIdxOff);
            const M2MemArray materials = ReadAt<M2MemArray>(data, kM2MaterialsOff);
            if (matIdx < materials.count && materials.ptr != 0u)
            {
                material = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(materials.ptr)) +
                           static_cast<size_t>(matIdx) * kM2MaterialSize;
            }
        }
        const int32_t noPrevious = -1;

        std::memcpy(base + kRenderCurBatchOff,    &batch,       sizeof(batch));
        std::memcpy(base + kRenderCurSkinSecOff,  &skinSection, sizeof(skinSection));
        std::memcpy(base + kRenderCurMaterialOff, &material,    sizeof(material));
        std::memcpy(base + kRenderCurTypeOff,     &noPrevious,  sizeof(noPrevious));
        st.prevWasBypassed = true;
        ++st.prevSettled;
    }

    /// Invalidates cached CM2SceneRender::m_prev* lighting/material/batch fields before a DX9 fallback draw.
    void ForceFallbackStateRefresh(void* self) noexcept
    {
        if (!self) return;
        auto*          base    = static_cast<uint8_t*>(self);
        const void*    nullPtr = nullptr;
        const int32_t  negOne  = -1;
        const uint32_t maxU32  = 0xFFFFFFFFu;
        std::memcpy(base + kRenderPrevTypeOff,       &negOne,  sizeof(negOne));
        std::memcpy(base + kRenderPrevLightingOff,   &nullPtr, sizeof(nullPtr));
        std::memcpy(base + kRenderPrevLocalLightOff, &negOne,  sizeof(negOne));
        std::memcpy(base + kRenderPrevFogModeOff,    &maxU32,  sizeof(maxU32));
        std::memcpy(base + kRenderPrevBatchOff,      &nullPtr, sizeof(nullPtr));
        std::memcpy(base + kRenderPrevMaterialOff,   &nullPtr, sizeof(nullPtr));
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
