/// Native Vulkan M2 bridge detours and lifecycle entry points.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2AnimSync.hpp"
#include "gx/nativem2/NativeM2Attachments.hpp"
#include "gx/nativem2/NativeM2State.hpp"
#include "gx/nativem2/NativeM2Textures.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace gxc = wxl::vulkan::extension::gx::capture;

namespace
{
    using namespace wxl::vulkan::extension::gx::nativem2::detail;

    using DrawBatchFn       = void(__fastcall*)(void* self, void* edx);
    using DrawBatchDoodadFn = void(__fastcall*)(void* self, void* edx, void* elements, uint32_t* indices);
    using SharedDtorFn      = void(__fastcall*)(void* self, void* edx);

    wxl::Hook<DrawBatchFn>       g_drawBatch;
    wxl::Hook<DrawBatchDoodadFn> g_drawBatchDoodad;
    wxl::Hook<SharedDtorFn>      g_sharedDtor;

    /// Evicts a destroyed CM2Shared entry from the eligibility cache.
    void __fastcall SharedDtorDetour(void* self, void* edx)
    {
        if (self && ThreadIdFast() == Globals().mainThread)
        {
            State().sharedCache.erase(self);
        }
        g_sharedDtor(self, edx);
    }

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

} // namespace

namespace wxl::vulkan::extension::gx::nativem2
{
    void Install()
    {
        detail::BridgeGlobals& g = detail::Globals();
        g.mainThread = GetCurrentThreadId();
        if (g.installed) return;

        const bool drawOk   = g_drawBatchDoodad.Attach("CM2SceneRender::DrawBatchDoodad (native M2)",
                                                       detail::kDrawBatchDoodadAddr, &DrawBatchDoodadDetour, -20);
        const bool singleOk = g_drawBatch.Attach("CM2SceneRender::DrawBatch (native M2)",
                                                 detail::kDrawBatchAddr, &DrawBatchDetour, -20);
        const bool dtorOk   = g_sharedDtor.Attach("CM2Shared::~CM2Shared (native M2)",
                                                  detail::kSharedDtorAddr, &SharedDtorDetour, 0);
        g.installed = drawOk || singleOk;
        gxc::SetPreDrawHook(&FlushPass1BeforeDx9Draw);
        if (!drawOk)
        {
            wxl::Log::Warn("gx native m2: CM2SceneRender::DrawBatchDoodad (0x{:08X}) hook failed", detail::kDrawBatchDoodadAddr);
        }
        if (!singleOk)
        {
            wxl::Log::Warn("gx native m2: CM2SceneRender::DrawBatch (0x{:08X}) hook failed", detail::kDrawBatchAddr);
        }
        if (!dtorOk)
        {
            wxl::Log::Warn("gx native m2: CM2Shared::~CM2Shared (0x{:08X}) hook failed (relying on dataPtr/hash validation)",
                           detail::kSharedDtorAddr);
        }
        wxl::Log::Info("gx native m2: installed (DrawBatchDoodad + DrawBatch priority -20, Render.SwitchNativeM2={}, DebugTint={})",
                       g.enabled.load(std::memory_order_relaxed) ? 1 : 0,
                       g.debugTint.load(std::memory_order_relaxed));
    }

    void Shutdown()
    {
        detail::BridgeGlobals& g = detail::Globals();
        g.enabled.store(false, std::memory_order_release);
        g.hasPass1Pending.store(false, std::memory_order_relaxed);
        gxc::SetPreDrawHook(nullptr);
        g.activePass = -1;
        detail::BridgeState& st = detail::State();
        st.sharedCache.clear();
        st.registeredModels.clear();
        st.instances.clear();
        st.pendingModels.clear();
        st.pendingUpserts.clear();
        st.pendingSubmeshVis.clear();
        st.pendingAnim.clear();
        st.pendingSplitAnim.clear();
        st.pendingBoneOverrides.clear();
        st.pendingTexOverrides.clear();
        st.pendingModelTints.clear();
        detail::ClearLightingPass(st.lightingPass0, true);
        detail::ClearLightingPass(st.lightingPass1, true);
        st.pass1IsIndoor   = false;
        st.nextSlotId      = 0u;
        st.passSerial      = 0u;
        st.pendingClear    = false;
        st.prevWasBypassed = false;
    }

    void SetEnabled(bool on)
    {
        detail::BridgeGlobals& g    = detail::Globals();
        const bool             prev = g.enabled.exchange(on, std::memory_order_acq_rel);
        if (prev != on)
        {
            wxl::Log::Info("gx native m2: Render.SwitchNativeM2 toggled {} -> {}", prev ? 1 : 0, on ? 1 : 0);
            if (!on && detail::ThreadIdFast() == g.mainThread)
            {
                g.hasPass1Pending.store(false, std::memory_order_relaxed);
                detail::ClearLightingPass(detail::State().lightingPass0, false);
                detail::ClearLightingPass(detail::State().lightingPass1, false);
            }
        }
    }

    bool Enabled()
    {
        return detail::Globals().enabled.load(std::memory_order_relaxed);
    }

    void SetDebugTint(int mode)
    {
        detail::BridgeGlobals& g       = detail::Globals();
        const int              clamped = std::clamp(mode, 0, 2);
        const int              prev    = g.debugTint.exchange(clamped, std::memory_order_acq_rel);
        if (prev != clamped)
        {
            wxl::Log::Info("gx native m2: Render.SwitchNativeM2DebugTint changed {} -> {}", prev, clamped);
        }
    }

    int DebugTint()
    {
        return detail::Globals().debugTint.load(std::memory_order_relaxed);
    }

    void BeginPass0()
    {
        detail::BridgeGlobals& g = detail::Globals();
        if (detail::ThreadIdFast() != g.mainThread) return;
        g.activePass = 0;
        detail::BridgeState& st = detail::State();
        ++st.passSerial;
        detail::BeginLightingPass(st.lightingPass0);
        st.hasPassAnimTime = false;
        st.passAnimTimeMs  = 0u;
        st.prevWasBypassed = false;
    }

    void FlushDraw(bool isIndoor)
    {
        detail::FlushPassInternal(isIndoor, false, true);
    }

    void BeginPass1(bool isIndoor)
    {
        detail::BridgeGlobals& g = detail::Globals();
        if (detail::ThreadIdFast() != g.mainThread) return;
        g.activePass = 1;
        g.hasPass1Pending.store(false, std::memory_order_relaxed);
        detail::BridgeState& st = detail::State();
        st.pass1IsIndoor = isIndoor;
        detail::BeginLightingPass(st.lightingPass1);
        st.hasPassAnimTime = false;
        st.passAnimTimeMs  = 0u;
        st.prevWasBypassed = false;
    }

    void FlushDrawTransparent(bool isIndoor)
    {
        detail::FlushPassInternal(isIndoor, true, true);
    }

} // namespace wxl::vulkan::extension::gx::nativem2
