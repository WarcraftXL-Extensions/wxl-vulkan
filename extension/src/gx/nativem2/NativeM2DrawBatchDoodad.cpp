/// Instanced CM2SceneRender::DrawBatchDoodad detour: partitions eligible doodads from DX9 fallbacks.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2Detours.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"
#include "gx/nativem2/NativeM2State.hpp"
#include "gx/nativem2/NativeM2Textures.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace gxc = wxl::vulkan::extension::gx::capture;

namespace
{
    using namespace wxl::vulkan::extension::gx::nativem2::detail;

    /// Flushes any pending pass-1 transparent M2 batches, refreshes fallback state, and calls DrawBatchDoodad.
    void ForwardDrawBatchDoodad(void* self, void* edx, void* elementsRaw, uint32_t* indices, BridgeState& st)
    {
        BridgeGlobals& g = Globals();
        if (g.activePass == 1 && g.hasPass1Pending.load(std::memory_order_relaxed))
        {
            wxl::vulkan::extension::gx::nativem2::FlushPass1BeforeDx9Draw();
        }
        if (st.prevWasBypassed)
        {
            ForceFallbackStateRefresh(self);
            st.prevWasBypassed = false;
        }
        g_drawBatchDoodad(self, edx, elementsRaw, indices);
    }
} // namespace

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Intercepts instanced CM2SceneRender::DrawBatchDoodad calls and partitions eligible doodads from DX9 fallbacks.
    void __fastcall DrawBatchDoodadDetour(void* self, void* edx, void* elementsRaw, uint32_t* indices)
    {
        BridgeGlobals& g      = Globals();
        const bool     inPass = (g.activePass == 0 || g.activePass == 1);
        if (!g.enabled.load(std::memory_order_relaxed) || !inPass || ThreadIdFast() != g.mainThread ||
            !gxc::LiveMirrorActive() || !gxc::InFrame() || !self || !elementsRaw || !indices)
        {
            if (self && ThreadIdFast() == g.mainThread && State().prevWasBypassed)
            {
                ForceFallbackStateRefresh(self);
                State().prevWasBypassed = false;
            }
            g_drawBatchDoodad(self, edx, elementsRaw, indices);
            return;
        }

        BridgeState&       st            = State();
        const bool         isTransparent = (g.activePass == 1);
        LightingPassState& lp            = isTransparent ? st.lightingPass1 : st.lightingPass0;

        const void* curElement = ReadAt<const void*>(self, kRenderCurElementOff);
        const void* curShared  = ReadAt<const void*>(self, kRenderCurSharedOff);
        const void* data       = ReadAt<const void*>(self, kRenderDataOff);
        if (!curElement || !curShared || !data)
        {
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        const uint32_t total = ReadAt<uint32_t>(curElement, kElementCountOff);
        if (total == 0u || total > kMaxBatchInstances)
        {
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        const void* batch = ReadAt<const void*>(curElement, kElementBatchOff);
        if (!IsBatchMaterialNativeEligible(data, batch, isTransparent))
        {
            ++st.rejBlendOrMat;
            ++st.fallbackCalls;
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        const SharedEntry entry = LookupOrEvaluateShared(curShared, data, st);
        if (!entry.eligible)
        {
            ++st.rejCounts[static_cast<uint8_t>(entry.rejectReason) & 7u];
            ++st.fallbackCalls;
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        st.nativeModels.clear();
        st.nativeFadeAlphas.clear();
        st.nativeSubmeshVis.clear();
        st.nativeTexOverrides.clear();
        st.nativeModelTints.clear();
        st.fallbackIndices.clear();
        const bool  needsTexSample = entry.hasReplTextures || entry.dynamicStaticTexMask != 0ull;
        const void* skinData       = ReadAt<const void*>(curShared, kSharedSkinDataOff);
        const auto* elemBytes      = static_cast<const uint8_t*>(elementsRaw);
        for (uint32_t n = 0u; n < total; ++n)
        {
            const uint8_t* el    = elemBytes + static_cast<size_t>(indices[n]) * kElementSize;
            const void*    model = ReadAt<const void*>(el, kElementModelOff);
            if (!model || ReadAt<const void*>(model, kModelSharedOff) != curShared)
            {
                st.fallbackIndices.push_back(indices[n]);
                continue;
            }
            PendingModelTint modelTint{};
            if (!SampleModelTint(model, modelTint))
            {
                st.fallbackIndices.push_back(indices[n]);
                continue;
            }
            const uint32_t elDoodadKey       = ReadAt<uint32_t>(el, kElementDoodadKeyOff);
            const float    elAlpha           = ReadAt<float>(el, kElementAlphaOff);
            const bool     elIsModernLodFade = (elDoodadKey & kModernM2FadeMask) == kModernM2FadeMark;
            const float    effAlpha          = ReadAt<float>(model, kModelEffectiveAlphaOff);
            const float    fadeAlpha         = ReadAt<float>(model, kModelFadeAlphaOff);
            const uint8_t  fadeByte          = ComputeQuantizedFadeAlpha(elAlpha, elIsModernLodFade, effAlpha, fadeAlpha);
            if (fadeByte == 0u)
            {
                continue;
            }
            SampledSubmeshVis vis{};
            if (!SampleModelSubmeshVis(model, skinData, vis))
            {
                ++st.rejSubmeshVis;
                st.fallbackIndices.push_back(indices[n]);
                continue;
            }
            if (needsTexSample)
            {
                SampledTexOverrides texOv{};
                if (!SampleModelTexOverrides(model, curShared, data, skinData, vis,
                                             entry.dynamicStaticTexMask, texOv, isTransparent))
                {
                    ++st.rejCounts[static_cast<uint8_t>(RejectReason::ReplTex)];
                    st.fallbackIndices.push_back(indices[n]);
                    continue;
                }
                st.nativeTexOverrides.push_back(std::move(texOv));
            }
            st.nativeModels.push_back(model);
            st.nativeFadeAlphas.push_back(fadeByte);
            st.nativeSubmeshVis.push_back(vis);
            st.nativeModelTints.push_back(modelTint);
        }

        if (st.nativeModels.empty())
        {
            if (st.fallbackIndices.empty())
            {
                SettleBypassedRenderPrev(self, curElement, data, st);
                ++st.bypassedCalls;
                return;
            }
            ++st.fallbackCalls;
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        uint32_t bucketIdx         = 0u;
        uint8_t  batchDiffuseScale = 255u;
        if (!CaptureBatchLighting(self, lp, bucketIdx, batchDiffuseScale) ||
            st.nextSlotId + st.nativeModels.size() > kMaxDoodadSlots)
        {
            ++st.fallbackCalls;
            ForwardDrawBatchDoodad(self, edx, elementsRaw, indices, st);
            return;
        }

        CaptureSceneAnimTime(st.nativeModels.front(), st);
        for (size_t i = 0u; i < st.nativeModels.size(); ++i)
        {
            float c44[16] = {};
            std::memcpy(c44, static_cast<const uint8_t*>(st.nativeModels[i]) + kModelWorldTransformOff, sizeof(c44));
            const SampledTexOverrides* texOvPtr = needsTexSample ? &st.nativeTexOverrides[i] : nullptr;
            EmitNativeModelInstance(st.nativeModels[i], entry.modelKey, lp, bucketIdx, batchDiffuseScale,
                                    st.nativeFadeAlphas[i], c44, st.nativeSubmeshVis[i], st.nativeModelTints[i],
                                    nullptr, texOvPtr, false, 0u, st);
        }

        ++st.bypassedCalls;
        st.bypassedInsts += static_cast<uint32_t>(st.nativeModels.size());

        if (!st.fallbackIndices.empty())
        {
            auto* countPtr = reinterpret_cast<uint32_t*>(
                const_cast<uint8_t*>(static_cast<const uint8_t*>(curElement)) + kElementCountOff);
            *countPtr = static_cast<uint32_t>(st.fallbackIndices.size());
            ++st.fallbackCalls;
            ForwardDrawBatchDoodad(self, edx, elementsRaw, st.fallbackIndices.data(), st);
            *countPtr = total;
        }
        else
        {
            SettleBypassedRenderPrev(self, curElement, data, st);
        }
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
