/// CM2SceneRender draw detours, their trampolines, and the bypass bookkeeping shared by the detour files.

#pragma once

#include "gx/nativem2/NativeM2Internal.hpp"
#include "gx/nativem2/NativeM2State.hpp"

#include <wxl/wxl.hpp>

#include <cstdint>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    using DrawBatchFn       = void(__fastcall*)(void* self, void* edx);
    using DrawBatchDoodadFn = void(__fastcall*)(void* self, void* edx, void* elements, uint32_t* indices);

    /// Trampolines to the client's draw functions, attached by Install() (NativeM2.cpp).
    extern wxl::Hook<DrawBatchFn>       g_drawBatch;
    extern wxl::Hook<DrawBatchDoodadFn> g_drawBatchDoodad;

    /// Returns cached eligibility for @p curShared or evaluates and registers its model once.
    SharedEntry LookupOrEvaluateShared(const void* curShared, const void* data, BridgeState& st);

    /// Populates CM2SceneRender::m_cur* pointers and marks m_curType = -1 after bypassing a draw.
    void SettleBypassedRenderPrev(void* self, const void* element, const void* data, BridgeState& st) noexcept;

    /// Invalidates cached CM2SceneRender::m_prev* lighting/material/batch fields before a DX9 fallback draw.
    void ForceFallbackStateRefresh(void* self) noexcept;

    /// Intercepts single-instance CM2SceneRender::DrawBatch calls (NativeM2DrawBatch.cpp).
    void __fastcall DrawBatchDetour(void* self, void* edx);

    /// Intercepts instanced CM2SceneRender::DrawBatchDoodad calls (NativeM2DrawBatchDoodad.cpp).
    void __fastcall DrawBatchDoodadDetour(void* self, void* edx, void* elementsRaw, uint32_t* indices);

} // namespace wxl::vulkan::extension::gx::nativem2::detail
