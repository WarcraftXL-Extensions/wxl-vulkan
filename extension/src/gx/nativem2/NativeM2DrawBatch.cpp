/// Single-instance CM2SceneRender::DrawBatch detour: routes eligible models to the native Vulkan pass.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2Attachments.hpp"
#include "gx/nativem2/NativeM2Detours.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"
#include "gx/nativem2/NativeM2State.hpp"
#include "gx/nativem2/NativeM2Textures.hpp"

#include <windows.h>

#include <cstdint>

namespace gxc = wxl::vulkan::extension::gx::capture;

namespace
{
    using namespace wxl::vulkan::extension::gx::nativem2::detail;

    /// Flushes any pending pass-1 transparent M2 batches, refreshes fallback state, and calls DrawBatch.
    void ForwardDrawBatch(void* self, void* edx, BridgeState& st)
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
        g_drawBatch(self, edx);
    }
} // namespace

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Intercepts single-instance CM2SceneRender::DrawBatch calls and routes eligible models to the native Vulkan pass.
    void __fastcall DrawBatchDetour(void* self, void* edx)
    {
        BridgeGlobals& g      = Globals();
        const bool     inPass = (g.activePass == 0 || g.activePass == 1);
        if (!g.enabled.load(std::memory_order_relaxed) || !inPass || ThreadIdFast() != g.mainThread ||
            !gxc::LiveMirrorActive() || !gxc::InFrame() || !self)
        {
            if (self && ThreadIdFast() == g.mainThread && State().prevWasBypassed)
            {
                ForceFallbackStateRefresh(self);
                State().prevWasBypassed = false;
            }
            g_drawBatch(self, edx);
            return;
        }

        BridgeState&       st            = State();
        const bool         isTransparent = (g.activePass == 1);
        LightingPassState& lp            = isTransparent ? st.lightingPass1 : st.lightingPass0;

        const void* curElement = ReadAt<const void*>(self, kRenderCurElementOff);
        if (!curElement)
        {
            ForwardDrawBatch(self, edx, st);
            return;
        }
        const void* curModel = ReadAt<const void*>(curElement, kElementModelOff);
        if (!curModel)
        {
            curModel = ReadAt<const void*>(self, kRenderCurModelOff);
        }
        const void* curBatch = ReadAt<const void*>(curElement, kElementBatchOff);
        if (!curModel || !curBatch)
        {
            ForwardDrawBatch(self, edx, st);
            return;
        }
        const void* curShared = ReadAt<const void*>(curModel, kModelSharedOff);
        const void* data      = curShared ? ReadAt<const void*>(curShared, kSharedDataOff) : nullptr;
        if (!curShared || !data)
        {
            ForwardDrawBatch(self, edx, st);
            return;
        }

        const AttachKind attachKind       = ClassifyModelAttachment(curModel);
        bool             isFollow         = false;
        uint32_t         followParentSlot = 0u;
        if (attachKind == AttachKind::FollowCollection)
        {
            const void* parent = ReadAt<const void*>(curModel, kModelAttachParentOff);
            const auto  pIt    = parent ? st.instances.find(parent) : st.instances.end();
            if (pIt == st.instances.end() || (pIt->second.lastSeenPass + 2u < st.passSerial))
            {
                ++st.rejAttach;
                ++st.drawBatchFallback;
                ForwardDrawBatch(self, edx, st);
                return;
            }
            isFollow         = true;
            followParentSlot = pIt->second.slotId;
        }

        float worldC44[16] = {};
        if (!ComputeModelWorldMatrix(curModel, attachKind, worldC44))
        {
            ++st.rejAttach;
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        if (!IsBatchMaterialNativeEligible(data, curBatch, isTransparent))
        {
            ++st.rejBlendOrMat;
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        const SharedEntry entry = LookupOrEvaluateShared(curShared, data, st);
        if (!entry.eligible)
        {
            ++st.rejCounts[static_cast<uint8_t>(entry.rejectReason) & 7u];
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        PendingModelTint modelTint{};
        if (!SampleModelTint(curModel, modelTint))
        {
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        const uint32_t doodadKey       = ReadAt<uint32_t>(curElement, kElementDoodadKeyOff);
        const float    elemAlpha       = ReadAt<float>(curElement, kElementAlphaOff);
        const bool     isModernLodFade = (doodadKey & kModernM2FadeMask) == kModernM2FadeMark;
        const float    effAlpha        = ReadAt<float>(curModel, kModelEffectiveAlphaOff);
        const float    fadeAlpha       = ReadAt<float>(curModel, kModelFadeAlphaOff);
        const uint8_t  fadeByte        = ComputeQuantizedFadeAlpha(elemAlpha, isModernLodFade, effAlpha, fadeAlpha);
        if (fadeByte == 0u)
        {
            SettleBypassedRenderPrev(self, curElement, data, st);
            ++(isTransparent ? st.transpBypassed : st.drawBatchBypassed);
            return;
        }

        const void*       skinData = ReadAt<const void*>(curShared, kSharedSkinDataOff);
        SampledSubmeshVis submeshVis{};
        if (!SampleModelSubmeshVis(curModel, skinData, submeshVis))
        {
            ++st.rejSubmeshVis;
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        SampledTexOverrides        sampledTex{};
        const SampledTexOverrides* texOvPtr = nullptr;
        if (entry.hasReplTextures || entry.dynamicStaticTexMask != 0ull)
        {
            if (!SampleModelTexOverrides(curModel, curShared, data, skinData, submeshVis,
                                         entry.dynamicStaticTexMask, sampledTex, isTransparent))
            {
                ++st.rejCounts[static_cast<uint8_t>(RejectReason::ReplTex)];
                ++st.drawBatchFallback;
                ForwardDrawBatch(self, edx, st);
                return;
            }
            texOvPtr = &sampledTex;
        }

        CaptureSceneAnimTime(curModel, st);
        SampledAnimState        sampledAnim{};
        const SampledAnimState* animPtr = nullptr;
        if (!isFollow && entry.boneCount > 0u)
        {
            const uint32_t       sceneTime = st.hasPassAnimTime ? st.passAnimTimeMs : GetTickCount();
            const AnimSyncStatus status    = SampleModelAnimState(curModel, data, entry.boneCount, sceneTime, sampledAnim);
            if (status == AnimSyncStatus::SplitBody || status == AnimSyncStatus::ProceduralBone ||
                status == AnimSyncStatus::Invalid)
            {
                ++st.rejSplitOrProc;
                ++st.drawBatchFallback;
                ForwardDrawBatch(self, edx, st);
                return;
            }
            if (status == AnimSyncStatus::Synced &&
                (entry.multiSequence || sampledAnim.hasUpperTrack || !sampledAnim.procBones.empty()))
            {
                animPtr = &sampledAnim;
            }
        }

        uint32_t    bucketIdx         = 0u;
        uint8_t     batchDiffuseScale = 255u;
        const void* modelLighting     = ReadAt<const void*>(curModel, kModelCurrentLightingOff);
        if (!CaptureBatchLighting(self, lp, bucketIdx, batchDiffuseScale, modelLighting) ||
            st.nextSlotId + 1u > kMaxDoodadSlots)
        {
            ++st.drawBatchFallback;
            ForwardDrawBatch(self, edx, st);
            return;
        }

        EmitNativeModelInstance(curModel, entry.modelKey, lp, bucketIdx, batchDiffuseScale, fadeByte, worldC44,
                                submeshVis, modelTint, animPtr, texOvPtr, isFollow, followParentSlot, st);
        SettleBypassedRenderPrev(self, curElement, data, st);
        ++(isTransparent ? st.transpBypassed : st.drawBatchBypassed);
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
