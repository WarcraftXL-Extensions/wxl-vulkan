// See GxStream.hpp. Every slot of the copy either jumps straight to the stock function after one increment (an
// assembly stub: no register, no stack and no flag the caller relies on is touched), or is a __fastcall thunk that
// reads its arguments, counts, and calls the stock function with the same `this` and arguments (a __thiscall with
// N stack arguments and a __fastcall with an unused edx and the same N stack arguments clean the same stack).
// Nothing allocates, locks or waits on a call; a frame's counts are a fixed array added to the interval once per frame.

#include "gx/GxStream.hpp"
#include "gx/GxCapture.hpp"

#include <windows.h>
#include <intrin.h>

#include <cstdio>
#include <cstring>
#include <format>

#if !defined(_M_IX86)
#error "the GX stream observer is the x86 extension's (the client's __thiscall vtable)"
#endif

using namespace wxl::vulkan::extension::gx;

// File scope, not in a namespace: the assembly stubs name them.
static Frame       g_msGxFrame;              ///< the frame under way; `calls` first, so the stubs index it by slot
// void*, not const void*: the thunks cast it to a function pointer, which clang refuses from a pointer to const.
static void*       g_msGxStock[kSlotCount];  ///< the function each slot of the stock vtable held

// One stub per slot: count the call, jump to the stock function (inc and jmp leave every register but the flags,
// which no __thiscall caller keeps across a call).
#define WXL_HOST_GX_STUB(n)                                                                                                  \
    static __declspec(naked) void HostGxStub##n()                                                                        \
    {                                                                                                                  \
        __asm inc dword ptr [g_msGxFrame + n * 4]                                                                    \
        __asm jmp dword ptr [g_msGxStock + n * 4]                                                                    \
    }
#define WXL_HOST_GX_STUBS10(t)                                                                                               \
    WXL_HOST_GX_STUB(t##0) WXL_HOST_GX_STUB(t##1) WXL_HOST_GX_STUB(t##2) WXL_HOST_GX_STUB(t##3) WXL_HOST_GX_STUB(t##4) WXL_HOST_GX_STUB(t##5)              \
    WXL_HOST_GX_STUB(t##6) WXL_HOST_GX_STUB(t##7) WXL_HOST_GX_STUB(t##8) WXL_HOST_GX_STUB(t##9)
WXL_HOST_GX_STUB(0) WXL_HOST_GX_STUB(1) WXL_HOST_GX_STUB(2) WXL_HOST_GX_STUB(3) WXL_HOST_GX_STUB(4) WXL_HOST_GX_STUB(5) WXL_HOST_GX_STUB(6) WXL_HOST_GX_STUB(7)
WXL_HOST_GX_STUB(8) WXL_HOST_GX_STUB(9)
WXL_HOST_GX_STUBS10(1) WXL_HOST_GX_STUBS10(2) WXL_HOST_GX_STUBS10(3) WXL_HOST_GX_STUBS10(4) WXL_HOST_GX_STUBS10(5) WXL_HOST_GX_STUBS10(6)
WXL_HOST_GX_STUBS10(7)
WXL_HOST_GX_STUB(80) WXL_HOST_GX_STUB(81) WXL_HOST_GX_STUB(82) WXL_HOST_GX_STUB(83)

#define WXL_HOST_GX_REF(n) reinterpret_cast<const void*>(&HostGxStub##n)
#define WXL_HOST_GX_REFS10(t)                                                                                                \
    WXL_HOST_GX_REF(t##0), WXL_HOST_GX_REF(t##1), WXL_HOST_GX_REF(t##2), WXL_HOST_GX_REF(t##3), WXL_HOST_GX_REF(t##4), WXL_HOST_GX_REF(t##5),              \
        WXL_HOST_GX_REF(t##6), WXL_HOST_GX_REF(t##7), WXL_HOST_GX_REF(t##8), WXL_HOST_GX_REF(t##9)

namespace
{
    const void* const kStubs[kSlotCount] = {
        WXL_HOST_GX_REF(0), WXL_HOST_GX_REF(1), WXL_HOST_GX_REF(2), WXL_HOST_GX_REF(3), WXL_HOST_GX_REF(4), WXL_HOST_GX_REF(5), WXL_HOST_GX_REF(6), WXL_HOST_GX_REF(7),
        WXL_HOST_GX_REF(8), WXL_HOST_GX_REF(9), WXL_HOST_GX_REFS10(1), WXL_HOST_GX_REFS10(2), WXL_HOST_GX_REFS10(3), WXL_HOST_GX_REFS10(4),
        WXL_HOST_GX_REFS10(5), WXL_HOST_GX_REFS10(6), WXL_HOST_GX_REFS10(7), WXL_HOST_GX_REF(80), WXL_HOST_GX_REF(81), WXL_HOST_GX_REF(82), WXL_HOST_GX_REF(83),
    };

    // CGxDevice.h of the client's fork, in vtable order; MSVC lays a pair of overloads in the opposite order of their
    // declaration, which only swaps 9/10 and 15/16 here (DeviceCreate is [vtbl+0x28] in GxDevCreate 0x00681290).
    const char* const kNames[kSlotCount] = {
        "ITexMarkAsUpdated", "IRsSendToHw", "ICursorCreate", "ICursorDestroy", "ICursorDraw",
        "NotifyOnDeviceRestored", "NotifyOnTextureRecreation", "NotifyOnStereoChanged", "~CGxDevice", "DeviceCreate(window)",
        "DeviceCreate", "DeviceDestroy", "DeviceEvictResources", "DeviceSetFormat", "DeviceSetBaseMipLevel",
        "DeviceSetGamma(ramp)", "DeviceSetGamma", "DeviceWindow", "DeviceTakeScreenShot", "DeviceReadScreenShot",
        "DeviceReadPixels", "DeviceReadDepths", "DeviceWM", "DeviceSetRenderTarget", "DeviceSaveDepthSurface",
        "DeviceRestoreDepthSurface", "DeviceResolveDepthBuffer", "DeviceCopyTex", "DeviceOverride",
        "AddDeviceRestoredCallback", "RemoveDeviceRestoredCallback", "AddTextureRecreationCallback",
        "RemoveTextureRecreationCallback", "AddStereoChangedCallback", "RemoveStereoChangedCallback", "CapsWindowSize",
        "CapsWindowSizeInScreenCoords", "LogCrashInfo", "ScenePresent", "SceneClear", "XformSetProjection",
        "XformSetView", "Draw", "PrimBegin", "PrimDrawElements", "PrimVertex", "PrimTexCoord", "PrimNormal", "PrimColor",
        "PrimPointSize", "PrimLineWidth", "MasterEnableSet", "PoolSizeSet", "PoolDestroy", "BufLock", "BufUnlock",
        "BufData", "TexCreate", "TexDestroy", "TexCopy", "TexStretch", "TexSetCacheSize", "QueryCreate", "QueryDestroy",
        "QueryBegin", "QueryEnd", "QueryGetParam", "QueryGetData", "ShaderCreate", "ShaderDestroy", "ShaderConstantsSet",
        "IShaderReload", "IShaderCreate", "CursorSetVisible", "CursorLock", "CursorUnlock", "StereoSetConvergence",
        "StereoGetConvergence", "StereoSetSeparation", "StereoGetSeparation", "StereoEnabled", "DeviceUnk81",
        "DeviceUnk82", "DeviceUnk83",
    };

    // CGxDevice fields (decompile of CGxDeviceD3d::Draw 0x006A3620 in the x86 client; fork CGxDevice.h).
    constexpr uint32_t kContext = 0xF58; ///< m_context: no context, no D3D draw
    constexpr uint32_t kIntF5C  = 0xF5C; ///< set, no D3D draw either
    // CGxBatch: m_primType +0, m_start +4, m_count +8. CGxBuf: m_pool +8, m_size +0x14. CGxPool: m_target +8,
    // m_usage +0xC. CGxTex: m_updateRect +0 (minY, minX, maxY, maxX), m_userFunc +0x34, m_apiSpecificData +0x38 and
    // +0x3C, m_needsUpdate +0x5A, m_needsCreation +0x5B.

    // CGxDevice::PrimCalcCount 0x00682F40: count / divisor - subtrahend, from the client's tables (bytes 0x00AD8B4C,
    // 0x00AD8B64), for EGxPrim 0..5.
    constexpr uint32_t kPrimDivisor[6]    = { 1, 2, 1, 3, 1, 1 };
    constexpr uint32_t kPrimSubtrahend[6] = { 0, 0, 1, 0, 2, 2 };

    const void* g_copyStorage[kSlotCount + 1]; ///< [0] the slot before the vtable (its RTTI locator), then the copy
    const void** const g_copy = g_copyStorage + 1;
    const void* const* g_stock = nullptr;      ///< the object's vtable before ours
    void*              g_device = nullptr;
    uint32_t           g_mainThread = 0;
    uint32_t           g_phase = 0;            ///< 0 before RenderWorld, 1 inside, 2 after
    uint32_t           g_worldDepth = 0;
    bool               g_sawWorld = false;
    bool               g_skipFrame = true;
    FrameEndFn         g_frameEnd = nullptr;
    Interval           g_interval{};
    bool               g_captureHooks = false;
    thread_local int   g_inBufData = 0;

    template <class T>
    T At(const void* base, uint32_t offset)
    {
        T value;
        std::memcpy(&value, static_cast<const uint8_t*>(base) + offset, sizeof value);
        return value;
    }

    uint32_t ThreadId() { return __readfsdword(0x24); }

    uint32_t& Calls(uint32_t index) { return g_msGxFrame.calls[index]; }
    uint32_t& Count(uint32_t counter) { return g_msGxFrame.counters[counter]; }

    // ---- Thunks of the slots whose arguments are read ---------------------------------------------------------------

    void __fastcall TexMarkThunk(void* self, void* edx, void* tex)
    {
        ++Calls(slot::ITexMarkAsUpdated);
        // CGxDeviceD3d::ITexMarkAsUpdated 0x006A3070: when m_needsUpdate and a context, ITexCreate if m_needsCreation
        // or no D3D texture yet, then ITexUpload through m_userFunc once one exists. The texture is never read past
        // a null test of its D3D pointers (after a Reset +0x38 is the device's default CGxTex).
        const bool due = tex && At<uint8_t>(tex, 0x5A) && At<uint32_t>(self, kContext);
        bool       hadNone = false;
        int32_t    rect[4] = {};
        if (due)
        {
            hadNone = At<uint8_t>(tex, 0x5B) || (!At<uint32_t>(tex, 0x38) && !At<uint32_t>(tex, 0x3C));
            std::memcpy(rect, tex, sizeof rect);
        }
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(g_msGxStock[slot::ITexMarkAsUpdated])(self, edx, tex);
        if (due && capture::ActiveOrMirror()) capture::TexUpdated(tex);
        if (!due) return;
        const bool has = !At<uint8_t>(tex, 0x5B) && (At<uint32_t>(tex, 0x38) || At<uint32_t>(tex, 0x3C));
        if (hadNone && has) ++Count(kTexCreatedOnDevice);
        if (has && At<uint32_t>(tex, 0x34))
        {
            ++Count(kTexUploaded);
            const int64_t h = int64_t(rect[2]) - rect[0], w = int64_t(rect[3]) - rect[1];
            if (h > 0 && w > 0) Count(kTexelsUploaded) += uint32_t(h * w);
        }
    }

    void* __fastcall DestructorThunk(void* self, void* edx, uint32_t flags)
    {
        ++Calls(slot::Destructor);
        // The destructor writes the stock vtable back, then frees the object (GxDevDestroy, at the client's exit).
        if (self == g_device) g_device = nullptr;
        return reinterpret_cast<void*(__fastcall*)(void*, void*, uint32_t)>(g_msGxStock[slot::Destructor])(self, edx, flags);
    }

    void RecordFrame()
    {
        if (g_frameEnd) g_frameEnd();
        if (g_sawWorld) ++Count(kWorldFrames);
        if (!g_skipFrame)
        {
            for (uint32_t i = 0; i < kSlotCount; ++i) g_interval.calls[i] += g_msGxFrame.calls[i];
            for (uint32_t c = 0; c < kCounterCount; ++c) g_interval.counters[c] += g_msGxFrame.counters[c];
            const uint32_t draws = g_msGxFrame.counters[kDraws];
            if (g_interval.frames == 0 || draws < g_interval.drawsMin) g_interval.drawsMin = draws;
            if (draws > g_interval.drawsMax) g_interval.drawsMax = draws;
            ++g_interval.frames;
        }
        g_skipFrame = false;
        std::memset(&g_msGxFrame, 0, sizeof g_msGxFrame);
        g_phase    = 0;
        g_sawWorld = false;
    }

    void __fastcall ScenePresentThunk(void* self, void* edx)
    {
        ++Calls(slot::ScenePresent);
        if (capture::Active()) capture::Present(self);
        // GxScenePresent 0x00682A00 -> here -> EndScene, the GPU sync, the FPS cap, Present (wxl-core's OnFrame), then
        // ISceneBegin 0x006A3350 for the next frame. Its return is the end of the frame (OnPaint's, the profiler's).
        reinterpret_cast<void(__fastcall*)(void*, void*)>(g_msGxStock[slot::ScenePresent])(self, edx);
        RecordFrame();
    }

    void __fastcall DrawThunk(void* self, void* edx, const void* batch, int32_t indexed)
    {
        ++Calls(slot::Draw);
        ++Count(kDraws);
        ++Count(kDrawsBeforeWorld + g_phase);
        if (indexed) ++Count(kDrawsIndexed);
        // CGxDeviceD3d::Draw 0x006A3620 draws nothing without m_context, or with +0xF5C set.
        if (At<uint32_t>(self, kContext) && !At<uint32_t>(self, kIntF5C))
        {
            ++Count(kDrawsIssued);
            const uint32_t type = At<uint32_t>(batch, 0), count = At<uint32_t>(batch, 8);
            uint32_t       prims = count;
            if (type < 6)
            {
                prims = kPrimDivisor[type] != 1 ? count / kPrimDivisor[type] : count;
                prims = prims > kPrimSubtrahend[type] ? prims - kPrimSubtrahend[type] : 0;
            }
            Count(kPrimitives) += prims;
            if (capture::Active()) capture::DeferDraw(self, batch, indexed);
        }
        if (ThreadId() != g_mainThread) ++Count(kDrawsOffThread);
        reinterpret_cast<void(__fastcall*)(void*, void*, const void*, int32_t)>(g_msGxStock[slot::Draw])(self, edx, batch, indexed);
        if (capture::Active()) capture::FlushDeferredDraw();
    }

    uint32_t PoolOf(const void* buf)
    {
        const void* pool = At<const void*>(buf, 0x08);
        return pool ? PoolIndex(At<uint32_t>(pool, 0x08), At<uint32_t>(pool, 0x0C)) : PoolIndex(0, 2);
    }

    char* __fastcall BufLockThunk(void* self, void* edx, void* buf)
    {
        ++Calls(slot::BufLock);
        if (buf)
        {
            const uint32_t pool = PoolOf(buf);
            ++Count(kLocks + pool);
            Count(kLockBytes + pool) += At<uint32_t>(buf, 0x14);
        }
        if (ThreadId() != g_mainThread) ++Count(kLocksOffThread);
        char* ptr = reinterpret_cast<char*(__fastcall*)(void*, void*, void*)>(g_msGxStock[slot::BufLock])(self, edx, buf);
        if (capture::ActiveOrMirror() && !g_inBufData) capture::Locked(buf, ptr);
        return ptr;
    }

    void __fastcall BufDataThunk(void* self, void* edx, void* buf, const void* data, uint32_t size, uint32_t offset)
    {
        ++Calls(slot::BufData);
        if (buf)
        {
            const uint32_t pool = PoolOf(buf);
            ++Count(kData + pool);
            Count(kDataBytes + pool) += size;
            if (capture::ActiveOrMirror()) capture::BufData(buf, data, size, offset);
        }
        if (ThreadId() != g_mainThread) ++Count(kLocksOffThread);
        ++g_inBufData;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*, const void*, uint32_t, uint32_t)>(g_msGxStock[slot::BufData])(
            self, edx, buf, data, size, offset);
        --g_inBufData;
    }

    void __fastcall ShaderCreateThunk(void* self, void* edx, void* shaders, int32_t target, const char* path, const char* name,
                                      uint32_t permutations)
    {
        ++Calls(slot::ShaderCreate);
        Count(kShaderPermutations) += permutations;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*, int32_t, const char*, const char*, uint32_t)>(
            g_msGxStock[slot::ShaderCreate])(self, edx, shaders, target, path, name, permutations);
    }

    void __fastcall ConstantsThunk(void* self, void* edx, int32_t target, uint32_t index, const float* constants, uint32_t count)
    {
        ++Calls(slot::ShaderConstantsSet);
        Count(target == 0 ? kConstantRowsVertex : kConstantRowsPixel) += count;
        if (capture::ActiveOrMirror()) capture::Registers(static_cast<uint32_t>(target), index, count, constants);
        reinterpret_cast<void(__fastcall*)(void*, void*, int32_t, uint32_t, const float*, uint32_t)>(
            g_msGxStock[slot::ShaderConstantsSet])(self, edx, target, index, constants, count);
    }

    // ---- Additional capture thunks (active only when g_captureHooks is true) ------------------------------------

    void __fastcall SceneClearThunk(void* self, void* edx, uint32_t mask, uint32_t color)
    {
        ++Calls(slot::SceneClear);
        if (capture::Active()) capture::Clear(self, mask, color);
        reinterpret_cast<void(__fastcall*)(void*, void*, uint32_t, uint32_t)>(g_msGxStock[slot::SceneClear])(self, edx, mask, color);
    }

    void __fastcall DeviceSetRenderTargetThunk(void* self, void* edx, uint32_t buffer, void* texture, uint32_t plane)
    {
        ++Calls(slot::DeviceSetRenderTarget);
        if (capture::Active()) capture::Target(self, buffer, texture, plane);
        reinterpret_cast<void(__fastcall*)(void*, void*, uint32_t, void*, uint32_t)>(
            g_msGxStock[slot::DeviceSetRenderTarget])(self, edx, buffer, texture, plane);
    }

    void __fastcall PoolDestroyThunk(void* self, void* edx, void* pool)
    {
        ++Calls(slot::PoolDestroy);
        capture::PoolReleased(pool);
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(g_msGxStock[slot::PoolDestroy])(self, edx, pool);
    }

    void __fastcall BufUnlockThunk(void* self, void* edx, void* buf, uint32_t size)
    {
        ++Calls(slot::BufUnlock);
        if (capture::ActiveOrMirror() && !g_inBufData) capture::Unlocking(buf);
        reinterpret_cast<void(__fastcall*)(void*, void*, void*, uint32_t)>(g_msGxStock[slot::BufUnlock])(self, edx, buf, size);
    }

    void __fastcall TexDestroyThunk(void* self, void* edx, void* tex)
    {
        ++Calls(slot::TexDestroy);
        if (capture::ActiveOrMirror()) capture::TexDestroyed(tex);
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(g_msGxStock[slot::TexDestroy])(self, edx, tex);
    }

    int32_t __fastcall TexCopyThunk(void* self, void* edx, void* dest, const int32_t* destPos, const int32_t* srcPos,
                                    const int32_t* size, uint32_t level, uint32_t plane)
    {
        ++Calls(slot::TexCopy);
        if (capture::Active()) capture::Copy(self, dest, destPos, srcPos, size, level, plane);
        return reinterpret_cast<int32_t(__fastcall*)(void*, void*, void*, const int32_t*, const int32_t*, const int32_t*, uint32_t, uint32_t)>(
            g_msGxStock[slot::TexCopy])(self, edx, dest, destPos, srcPos, size, level, plane);
    }

    int32_t __fastcall TexStretchThunk(void* self, void* edx, void* dest, const int32_t* destRect, const int32_t* srcRect,
                                       uint32_t level, uint32_t face)
    {
        ++Calls(slot::TexStretch);
        if (capture::Active()) capture::Stretch(self, dest, destRect, srcRect, level, face);
        return reinterpret_cast<int32_t(__fastcall*)(void*, void*, void*, const int32_t*, const int32_t*, uint32_t, uint32_t)>(
            g_msGxStock[slot::TexStretch])(self, edx, dest, destRect, srcRect, level, face);
    }

    const void* CaptureThunkOf(uint32_t index)
    {
        switch (index)
        {
        case slot::DeviceSetRenderTarget: return reinterpret_cast<const void*>(&DeviceSetRenderTargetThunk);
        case slot::SceneClear: return reinterpret_cast<const void*>(&SceneClearThunk);
        case slot::PoolDestroy: return reinterpret_cast<const void*>(&PoolDestroyThunk);
        case slot::BufUnlock: return reinterpret_cast<const void*>(&BufUnlockThunk);
        case slot::TexDestroy: return reinterpret_cast<const void*>(&TexDestroyThunk);
        case slot::TexCopy: return reinterpret_cast<const void*>(&TexCopyThunk);
        case slot::TexStretch: return reinterpret_cast<const void*>(&TexStretchThunk);
        default: return nullptr;
        }
    }

    const void* ThunkOf(uint32_t index)
    {
        switch (index)
        {
        case slot::ITexMarkAsUpdated: return reinterpret_cast<const void*>(&TexMarkThunk);
        case slot::Destructor: return reinterpret_cast<const void*>(&DestructorThunk);
        case slot::ScenePresent: return reinterpret_cast<const void*>(&ScenePresentThunk);
        case slot::Draw: return reinterpret_cast<const void*>(&DrawThunk);
        case slot::BufLock: return reinterpret_cast<const void*>(&BufLockThunk);
        case slot::BufData: return reinterpret_cast<const void*>(&BufDataThunk);
        case slot::ShaderCreate: return reinterpret_cast<const void*>(&ShaderCreateThunk);
        case slot::ShaderConstantsSet: return reinterpret_cast<const void*>(&ConstantsThunk);
        default:
            if (g_captureHooks)
            {
                if (const void* cap = CaptureThunkOf(index)) return cap;
            }
            return kStubs[index];
        }
    }

    // ---- Formatting -------------------------------------------------------------------------------------------------

    double PerFrame(const Interval& in, uint64_t sum) { return in.frames ? double(sum) / double(in.frames) : 0.0; }

    std::string Pools(const Interval& in, uint32_t calls, uint32_t bytes)
    {
        static const char* const kPools[6] = { "static vertex", "dynamic vertex", "stream vertex",
                                               "static index", "dynamic index", "stream index" };
        std::string out;
        for (uint32_t p = 0; p < 6; ++p)
        {
            if (!out.empty()) out += ", ";
            out += std::format("{} {:.1f}/{:.1f}", kPools[p], PerFrame(in, in.counters[calls + p]),
                               PerFrame(in, in.counters[bytes + p]) / 1024.0);
        }
        return out;
    }
}

namespace wxl::vulkan::extension::gx
{
    const char* SlotName(uint32_t index) { return index < kSlotCount ? kNames[index] : "?"; }

    Installed InstallOn(void* device, const void* expected, uint32_t mainThread)
    {
        if (!device) return Installed::NoDevice;
        auto*              vptr  = static_cast<const void* const**>(device);
        const void* const* table = *vptr;
        if (table == g_copy) return Installed::Already;
        if (expected && table != expected) return Installed::NotStock;
        g_copyStorage[0] = table[-1];
        for (uint32_t i = 0; i < kSlotCount; ++i)
        {
            g_msGxStock[i] = const_cast<void*>(table[i]);
            g_copy[i]      = ThunkOf(i);
        }
        g_stock      = table;
        g_mainThread = mainThread;
        g_device     = device;
        std::memset(&g_msGxFrame, 0, sizeof g_msGxFrame);
        InterlockedExchangePointer(static_cast<void* volatile*>(device), static_cast<void*>(g_copy));
        return Installed::Done;
    }

    bool Uninstall(void* liveDevice)
    {
        if (!g_device || liveDevice != g_device) return false;
        auto* vptr = static_cast<void* volatile*>(g_device);
        void* const stock = const_cast<void*>(static_cast<const void*>(g_stock));
        if (InterlockedCompareExchangePointer(vptr, stock, static_cast<void*>(g_copy)) != static_cast<void*>(g_copy)) return false;
        g_device = nullptr;
        return true;
    }

    void* Device() { return g_device; }
    const void* const* CopiedVtable() { return g_copy; }
    const void* const* StockVtable() { return g_msGxStock; }

    void WorldBegin()
    {
        if (g_worldDepth++ == 0) g_phase = 1;
        g_sawWorld = true;
    }

    void WorldEnd()
    {
        if (g_worldDepth && --g_worldDepth == 0) g_phase = 2;
    }

    void SetFrameEnd(FrameEndFn fn) { g_frameEnd = fn; }

    void StartInterval(int64_t qpc, bool skipFrame)
    {
        std::memset(&g_interval, 0, sizeof g_interval);
        g_interval.qpcStart = qpc;
        if (skipFrame) g_skipFrame = true;
    }

    Interval Roll(int64_t qpc, bool skipFrame)
    {
        Interval done = g_interval;
        done.qpcEnd   = qpc;
        StartInterval(qpc, skipFrame);
        return done;
    }

    const Interval& Running() { return g_interval; }
    const Frame& Current() { return g_msGxFrame; }

    double CallsPerFrame(const Interval& in)
    {
        uint64_t calls = 0;
        for (uint32_t i = 0; i < kSlotCount; ++i) calls += in.calls[i];
        return PerFrame(in, calls);
    }

    bool ReadsArguments(uint32_t index) { return index < kSlotCount && ThunkOf(index) != kStubs[index]; }

    void SetCaptureHooksEnabled(bool enabled)
    {
        if (g_captureHooks == enabled) return;
        g_captureHooks = enabled;
        for (uint32_t i = 0; i < kSlotCount; ++i)
        {
            if (CaptureThunkOf(i))
            {
                g_copy[i] = enabled ? CaptureThunkOf(i) : kStubs[i];
            }
        }
    }

    bool CaptureHooksEnabled() { return g_captureHooks; }

    std::string FormatSummary(const Interval& in, const char* when, uint32_t mapId, bool inWorld, int64_t qpcFrequency,
                              double nsPerThunk, double nsPerStub)
    {
        const double seconds = qpcFrequency > 0 ? double(in.qpcEnd - in.qpcStart) / double(qpcFrequency) : 0.0;
        const auto   c       = [&](Counter k) { return PerFrame(in, in.counters[k]); };
        const auto   s       = [&](uint32_t index) { return PerFrame(in, in.calls[index]); };
        const double calls   = CallsPerFrame(in);
        double       thunked = 0;
        for (uint32_t i = 0; i < kSlotCount; ++i)
            if (ReadsArguments(i)) thunked += PerFrame(in, in.calls[i]);
        const double costMs = (thunked * nsPerThunk + (calls - thunked) * nsPerStub) / 1e6;
        std::string  where   = inWorld ? std::format("map {}", mapId) : std::string("no world");
        return std::format(
            "gx stream ({}, {}, {:.0f} s, {} frames, {:.1f} fps; per frame avg [min/max]): draws {:.1f} [{}/{}] (issued "
            "{:.1f}, indexed {:.1f}; interface before the world {:.1f}, world {:.1f}, interface after the world {:.1f}; "
            "{} of {} frames drew the world), primitives {:.0f}; off the device's thread: draws {}, buffer calls {}; "
            "BufLock calls/KiB {}; BufData calls/KiB {}; BufUnlock {:.1f}; textures: TexCreate {:.2f}, made on the "
            "device {:.2f}, uploads {:.2f} ({:.1f} Ktexels), TexDestroy {:.2f}; targets: SetRenderTarget {:.1f}, depth "
            "save/restore {:.1f}/{:.1f}, resolve {:.1f}, CopyTex {:.1f}, TexCopy {:.1f}, TexStretch {:.1f}, SceneClear "
            "{:.1f}; shaders: ShaderCreate {:.2f} ({:.1f} permutations), IShaderCreate {:.2f}, ShaderDestroy {:.2f}, "
            "constants {:.1f} calls ({:.1f} vertex rows, {:.1f} pixel rows); queries: create {:.2f}, begin {:.1f}, end "
            "{:.1f}, get data {:.1f}, destroy {:.2f}; device: ScenePresent {:.2f}, DeviceSetFormat {}, DeviceWM {}; "
            "observed {:.0f} calls per frame ({:.0f} through a thunk), ~{:.3f} ms on the main thread ({:.1f} and {:.1f} ns a call, "
            "measured off the game)",
            when, where, seconds, in.frames, seconds > 0 ? in.frames / seconds : 0.0, c(kDraws), in.drawsMin, in.drawsMax,
            c(kDrawsIssued), c(kDrawsIndexed), c(kDrawsBeforeWorld), c(kDrawsWorld), c(kDrawsAfterWorld),
            in.counters[kWorldFrames], in.frames, c(kPrimitives), in.counters[kDrawsOffThread], in.counters[kLocksOffThread],
            Pools(in, kLocks, kLockBytes), Pools(in, kData, kDataBytes), s(slot::BufUnlock), s(slot::TexCreate),
            c(kTexCreatedOnDevice), c(kTexUploaded), c(kTexelsUploaded) / 1000.0, s(58), s(23), s(24), s(25), s(26), s(27),
            s(59), s(60), s(39), s(slot::ShaderCreate), c(kShaderPermutations), s(72), s(69), s(slot::ShaderConstantsSet),
            c(kConstantRowsVertex), c(kConstantRowsPixel), s(62), s(64), s(65), s(67), s(63), s(slot::ScenePresent),
            in.calls[13], in.calls[22], calls, thunked, costMs, nsPerThunk, nsPerStub);
    }

    std::string FormatSlots(const Interval& in)
    {
        std::string out = "gx stream slots (calls per frame, every slot called in the interval):";
        bool        first = true;
        for (uint32_t i = 0; i < kSlotCount; ++i)
        {
            if (!in.calls[i]) continue;
            out += std::format("{} {} {} {:.2f}", first ? "" : ",", i, kNames[i], PerFrame(in, in.calls[i]));
            first = false;
        }
        if (first) out += " none";
        return out;
    }
}
