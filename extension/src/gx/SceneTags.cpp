// See SceneTags.hpp.
// Uses calling-convention-agnostic naked enter/exit stubs (matching wxl-engine-fixes/profile/Thunks.cpp) so every
// general-purpose register (EAX/ECX/EDX/EBX/ESI/EDI/EBP), EFLAGS, XMM0-7, x87 ST(0), and stack argument is preserved
// untouched regardless of whether a hooked Wow.exe 3.3.5a function uses __cdecl, __stdcall, __thiscall, __fastcall, or
// __usercall.

#include "gx/SceneTags.hpp"
#include "gx/GxCapture.hpp"
#include "gx/NativeM2.hpp"

#include "wxl/host/capture/NativePass.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace cap = wxl::host::capture;
namespace gxc = wxl::vulkan::extension::gx::capture;

namespace
{
    constexpr uintptr_t kDnInfo                = 0x00D38B00;
    constexpr uint32_t  kDnInteriorFogBlendOff = 0x9C;

    constexpr uint32_t kStubSize = 16; // push imm32 (5), jmp rel32 (5), int3 padding (6)
    constexpr uint32_t kMaxDepth = 64;

    enum HookFlags : uint8_t
    {
        kHookNone       = 0,
        kHookIndoorBit  = 1u << 0, // OR with kSceneTagIndoorBit when DNInfo::m_interiorFogBlend > 0.5
        kHookM2PassArg0 = 1u << 1, // CM2Scene::Draw: stack arg0 (frame[2]) == 1 -> Transparent, else M2
    };

    struct TagHookDef
    {
        const char* name;
        uintptr_t   address;
        uint8_t     category;
        uint8_t     flags;
    };

    // Sky (0) is the default cleared stencil value and active tag at WorldBegin / after each span exits,
    // so DayNight::RenderSky does not need a hook.
    constexpr TagHookDef kHookDefs[] = {
        { "CWorldScene::RenderChunks (scene tag)",         0x00798DA0, static_cast<uint8_t>(cap::kSceneTagTerrain),     kHookNone },
        { "CWorldScene::RenderDetailDoodads (scene tag)",  0x007984A0, static_cast<uint8_t>(cap::kSceneTagTerrain),     kHookNone },
        { "CWorldScene::RenderMapObjDefGroups (scene tag)",0x007964A0, static_cast<uint8_t>(cap::kSceneTagWmo),         kHookIndoorBit },
        { "CWorldScene::RenderHorizon (scene tag)",        0x00795F80, static_cast<uint8_t>(cap::kSceneTagWmo),         kHookNone },
        { "CM2Scene::Draw (scene tag)",                    0x00823CB0, static_cast<uint8_t>(cap::kSceneTagM2),          kHookIndoorBit | kHookM2PassArg0 },
        { "CWorldScene::RenderLiquidPass (scene tag)",     0x00790A80, static_cast<uint8_t>(cap::kSceneTagWater),       kHookNone },
        { "Liquid::CRenderer::Flush (scene tag)",          0x008A2240, static_cast<uint8_t>(cap::kSceneTagWater),       kHookNone },
        { "CWorldScene::RenderWeather (scene tag)",        0x0077F030, static_cast<uint8_t>(cap::kSceneTagTransparent), kHookNone },
        { "SpellVisualsRender (scene tag)",                0x007F9EC0, static_cast<uint8_t>(cap::kSceneTagTransparent), kHookNone },
    };

    constexpr uint32_t kHookCount = static_cast<uint32_t>(sizeof(kHookDefs) / sizeof(kHookDefs[0]));

    struct InstalledHook
    {
        uint8_t* stub     = nullptr;
        void*    original = nullptr;
    };

    enum SpanFlags : uint8_t
    {
        kSpanNone    = 0,
        kSpanM2Pass0 = 1u << 0,
        kSpanIndoor  = 1u << 1,
        kSpanM2Pass1 = 1u << 2,
    };

    struct ActiveSpan
    {
        uint32_t retSlot = 0;
        uint32_t retAddr = 0;
        uint8_t  prevTag = 0;
        uint8_t  flags   = 0;
    };

    InstalledHook     g_hooks[kHookCount];
    uint8_t*          g_exitStubs  = nullptr;
    ActiveSpan        g_stack[kMaxDepth];
    uint32_t          g_depth      = 0;

    std::atomic<bool> g_enabled{ false };
    uint32_t          g_mainThread = 0;
    bool              g_inWorld    = false;
    uint8_t           g_currentTag = 0;
    uint8_t           g_emittedTag = 0;

    inline uint32_t ThreadIdFast() { return __readfsdword(0x24); }

    // Pure integer check of IEEE-754 float > 0.5f (0x3F000000) so x87 ST(0..7) is never touched.
    inline bool IsIndoorInteger()
    {
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(kDnInfo + kDnInteriorFogBlendOff);
        return (bits & 0x80000000u) == 0u && bits > 0x3F000000u && bits < 0x7F800000u;
    }

    inline uint32_t ExitStubAddr(uint32_t index)
    {
        return reinterpret_cast<uint32_t>(g_exitStubs + index * kStubSize);
    }

    inline bool IsExitStubAddr(uint32_t addr)
    {
        if (!g_exitStubs) return false;
        return (addr - reinterpret_cast<uint32_t>(g_exitStubs)) < (kMaxDepth * kStubSize);
    }

    void ApplyTag(uint8_t tag)
    {
        g_currentTag = tag;
        if (tag != g_emittedTag && g_enabled.load(std::memory_order_relaxed) && g_inWorld && ThreadIdFast() == g_mainThread)
        {
            if (gxc::SceneTag(tag)) g_emittedTag = tag;
        }
    }

    void WriteStub(uint8_t* at, uint32_t value, const void* common)
    {
        std::memset(at, 0xCC, kStubSize);
        at[0] = 0x68; // push imm32
        std::memcpy(at + 1, &value, 4);
        at[5] = 0xE9; // jmp rel32
        const int32_t rel = static_cast<int32_t>(reinterpret_cast<uintptr_t>(common) - reinterpret_cast<uintptr_t>(at + 10));
        std::memcpy(at + 6, &rel, 4);
    }
} // namespace

// frame[0] = hookIndex, frame[1] = caller return address, frame[2] = stack arg0.
// Returns the original trampoline address to jump to.
extern "C" uint32_t __cdecl wxl_host_stag_enter(uint32_t* frame)
{
    const uint32_t hookIdx = frame[0];
    const uint32_t target  = reinterpret_cast<uint32_t>(g_hooks[hookIdx].original);
    if (!g_enabled.load(std::memory_order_relaxed) || !g_inWorld || ThreadIdFast() != g_mainThread) return target;
    if (IsExitStubAddr(frame[1])) return target; // tail call from an already-tracked span

    const uint32_t slot = reinterpret_cast<uint32_t>(&frame[1]);
    while (g_depth > 0 && g_stack[g_depth - 1].retSlot <= slot) --g_depth; // unwind stale spans
    if (g_depth >= kMaxDepth) return target;

    const TagHookDef& def = kHookDefs[hookIdx];
    uint8_t tag       = def.category;
    uint8_t spanFlags = kSpanNone;
    const bool isM2Pass0 = (def.flags & kHookM2PassArg0) != 0u && frame[2] == 0u;
    const bool isM2Pass1 = (def.flags & kHookM2PassArg0) != 0u && frame[2] == 1u;
    if (isM2Pass1) tag = static_cast<uint8_t>(cap::kSceneTagTransparent);
    const bool indoor = (def.flags & kHookIndoorBit) != 0u && IsIndoorInteger();
    if (indoor) tag = static_cast<uint8_t>(tag | cap::kSceneTagIndoorBit);
    if (isM2Pass0) spanFlags = static_cast<uint8_t>(kSpanM2Pass0 | (indoor ? kSpanIndoor : 0u));
    else if (isM2Pass1) spanFlags = static_cast<uint8_t>(kSpanM2Pass1 | (indoor ? kSpanIndoor : 0u));

    const uint32_t index = g_depth++;
    g_stack[index]       = { slot, frame[1], g_currentTag, spanFlags };
    frame[1]             = ExitStubAddr(index);
    ApplyTag(tag);
    if (isM2Pass0) wxl::vulkan::extension::gx::nativem2::BeginPass0();
    else if (isM2Pass1) wxl::vulkan::extension::gx::nativem2::BeginPass1(indoor);
    return target;
}

// *slot holds the span index pushed by the exit stub; replaced with the saved caller return address.
extern "C" void __cdecl wxl_host_stag_exit(uint32_t* slot)
{
    const uint32_t index = *slot;
    if (index >= kMaxDepth) return;
    while (g_depth > index + 1) --g_depth;
    const ActiveSpan span = g_stack[index];
    *slot                 = span.retAddr;
    if (g_depth == index + 1)
    {
        --g_depth;
        if ((span.flags & kSpanM2Pass0) != 0u)
        {
            wxl::vulkan::extension::gx::nativem2::FlushDraw((span.flags & kSpanIndoor) != 0u);
        }
        else if ((span.flags & kSpanM2Pass1) != 0u)
        {
            wxl::vulkan::extension::gx::nativem2::FlushDrawTransparent((span.flags & kSpanIndoor) != 0u);
        }
        ApplyTag(span.prevTag);
    }
}

// Preserve all GPRs (pushad, 32 B), EFLAGS (pushfd, 4 B), and full x87 FPU + SSE state (fxsave, 512 B, 16-byte aligned).
// After pushad+pushfd, [ebp + 36] points directly to the pushed hookIndex / spanIndex slot.
extern "C" __declspec(naked) void wxl_host_stag_enter_common()
{
    __asm {
        pushad
        pushfd
        mov     ebp, esp
        sub     esp, 512
        and     esp, -16
        fxsave  [esp]
        lea     eax, [ebp + 36]
        push    eax
        call    wxl_host_stag_enter
        add     esp, 4
        mov     [ebp + 36], eax
        fxrstor [esp]
        mov     esp, ebp
        popfd
        popad
        ret
    }
}

extern "C" __declspec(naked) void wxl_host_stag_exit_common()
{
    __asm {
        pushad
        pushfd
        mov     ebp, esp
        sub     esp, 512
        and     esp, -16
        fxsave  [esp]
        lea     eax, [ebp + 36]
        push    eax
        call    wxl_host_stag_exit
        add     esp, 4
        fxrstor [esp]
        mov     esp, ebp
        popfd
        popad
        ret
    }
}

namespace wxl::vulkan::extension::gx::scenetags
{
    void Install()
    {
        g_mainThread = GetCurrentThreadId();
        if (g_exitStubs) return;

        const size_t totalBytes = static_cast<size_t>(kHookCount + kMaxDepth) * kStubSize;
        auto* page = static_cast<uint8_t*>(VirtualAlloc(nullptr, totalBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!page)
        {
            wxl::Log::Warn("gx native: semantic scene tag stubs VirtualAlloc failed");
            return;
        }

        uint8_t* at = page;
        for (uint32_t i = 0; i < kHookCount; ++i, at += kStubSize)
        {
            WriteStub(at, i, reinterpret_cast<const void*>(&wxl_host_stag_enter_common));
            g_hooks[i].stub     = at;
            g_hooks[i].original = nullptr;
        }
        uint8_t* exits = at;
        for (uint32_t i = 0; i < kMaxDepth; ++i, at += kStubSize)
        {
            WriteStub(at, i, reinterpret_cast<const void*>(&wxl_host_stag_exit_common));
        }

        DWORD oldProtect = 0;
        if (!VirtualProtect(page, totalBytes, PAGE_EXECUTE_READ, &oldProtect))
        {
            VirtualFree(page, 0, MEM_RELEASE);
            wxl::Log::Warn("gx native: semantic scene tag stubs VirtualProtect failed");
            return;
        }
        FlushInstructionCache(GetCurrentProcess(), page, totalBytes);
        g_exitStubs = exits;

        const WXL_Api* api = wxl::Api();
        uint32_t       ok  = 0;
        for (uint32_t i = 0; i < kHookCount; ++i)
        {
            if (api && api->HookAttach(kHookDefs[i].name, kHookDefs[i].address, g_hooks[i].stub, &g_hooks[i].original, 0))
                ++ok;
            else
                wxl::Log::Warn("gx native: scene tag hook {} (0x{:08X}) not attached", kHookDefs[i].name, kHookDefs[i].address);
        }
        g_enabled.store(ok > 0, std::memory_order_release);
        wxl::Log::Info("gx native: semantic scene tag hooks installed ({}/{} transparent stubs attached, Render.VulkanBackend)", ok, kHookCount);
    }

    void Shutdown()
    {
        g_enabled.store(false, std::memory_order_release);
        g_inWorld    = false;
        g_depth      = 0;
        g_currentTag = 0;
        g_emittedTag = 0;
    }

    void WorldBegin()
    {
        if (ThreadIdFast() != g_mainThread) return;
        g_inWorld    = true;
        g_depth      = 0;
        g_currentTag = 0;
        g_emittedTag = 0;
    }

    void WorldEnd()
    {
        if (ThreadIdFast() != g_mainThread) return;
        if (g_emittedTag != 0 && g_enabled.load(std::memory_order_relaxed))
        {
            gxc::SceneTag(0);
        }
        g_inWorld    = false;
        g_depth      = 0;
        g_currentTag = 0;
        g_emittedTag = 0;
    }
} // namespace wxl::vulkan::extension::gx::scenetags
