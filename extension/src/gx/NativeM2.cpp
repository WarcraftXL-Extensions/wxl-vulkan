/// Native Vulkan M2 bridge detours and lifecycle entry points.

#include "gx/NativeM2.hpp"
#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2Detours.hpp"
#include "gx/nativem2/NativeM2State.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <cstdint>

namespace gxc = wxl::vulkan::extension::gx::capture;

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    wxl::Hook<DrawBatchFn>       g_drawBatch;
    wxl::Hook<DrawBatchDoodadFn> g_drawBatchDoodad;
} // namespace wxl::vulkan::extension::gx::nativem2::detail

namespace
{
    using namespace wxl::vulkan::extension::gx::nativem2::detail;

    using SharedDtorFn      = void(__fastcall*)(void* self, void* edx);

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
