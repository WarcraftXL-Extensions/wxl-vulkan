// See GxBridge.hpp.

#include "gx/GxBridge.hpp"
#include "gx/GxCapture.hpp"
#include "gx/GxStream.hpp"
#include "LongLog.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

using namespace wxl;
namespace gx = wxl::vulkan::extension::gx;

namespace
{
    constexpr uintptr_t kTheGxDevicePtr = 0x00C5DF88; ///< g_theGxDevicePtr (GxDevCreate 0x00681290 writes it)
    constexpr uintptr_t kStockVtable    = 0x00A2E718; ///< CGxDeviceD3d's vtable (its constructor 0x0068FD50 writes it)
    constexpr uintptr_t kRenderWorld    = 0x004FAF90; ///< CGWorldFrame::RenderWorld (wxl-core's hook point of the name)
    constexpr uintptr_t kGxDevCreate    = 0x00681290; ///< GxDevCreate (wxl-core's hook point "CreateGxDevice")
    constexpr uintptr_t kISceneBegin    = 0x006A3350; ///< CGxDeviceD3d::ISceneBegin (wxl-sdk CGxDeviceD3d.hpp)
    constexpr uintptr_t kIStateSync     = 0x006A5940; ///< CGxDeviceD3d::IStateSync
    constexpr uintptr_t kConstFlush     = 0x006A9FE0; ///< CGxDeviceD3d::IShaderConstantsFlush
    constexpr uintptr_t kConstUnlock    = 0x00683580; ///< CGxDevice::ShaderConstantsUnlock
    constexpr uintptr_t kShadowConsts   = 0x00C5DFE0; ///< CGxDevice::s_shadowConstants[2] (0=PS, 1=VS)

    struct ShadowConstantsView
    {
        float    constants[256 * 4];
        uint32_t dirtyMax;
        uint32_t dirtyMin;
    };
    static_assert(sizeof(ShadowConstantsView) == 0x1008);

    const ShadowConstantsView& ShadowOf(uint32_t target)
    {
        return reinterpret_cast<const ShadowConstantsView*>(kShadowConsts)[target ? 0 : 1];
    }

    /// Outside the frame profiler's RenderWorld span (wxl-engine-fixes FrameProfile.cpp kOutermost, -0x20000000) and
    /// outside wxl-core's detours (priority 0): every draw the profiler counts as the world's, this counts too.
    /// One less than the profiler's, so that the order between the two never depends on the load order.
    constexpr int kOutermost = -0x20000001;

    /// What one slot call costs the main thread on top of the client's own call, measured off the game by
    /// wxl-vulkan-gx-stream-x86's bench (the copy against the stock vtable on the same fake device, best of five rounds of
    /// 4 million calls, on a 16-core desktop): a thunk that reads its arguments (Draw) +1.9 ns, a counting stub
    /// +0.1 ns. Used only to print the cost; an estimate on another machine.
    constexpr double kNsPerThunk = 1.9;
    constexpr double kNsPerStub  = 0.1;

    Hook<void*(__cdecl*)(int, void*, void*)>                         g_devCreate;
    Hook<void(__cdecl*)(void*)>                                      g_renderWorld;
    Hook<void(__fastcall*)(void*, void*)>                            g_sceneBegin;
    Hook<void(__fastcall*)(void*, void*)>                            g_stateSync;
    Hook<void(__fastcall*)(void*, void*)>                            g_constFlush;
    Hook<void(__fastcall*)(void*, void*, uint32_t, uint32_t, uint32_t)> g_constUnlock;
    bool                                     g_on = false;
    bool                                     g_installed = false;
    bool                                     g_inWorld = false;
    bool                                     g_lastCaptureRequested = false;
    uint32_t                                 g_mapId = 0;
    int64_t                                  g_qpcFrequency = 1;

    int64_t Qpc()
    {
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        return now.QuadPart;
    }

    void* LiveDevice() { return *reinterpret_cast<void* const*>(kTheGxDevicePtr); }

    void TryInstall(const char* where)
    {
        void* device = LiveDevice();
        if (!device) return;
        const void* before = *static_cast<const void* const*>(device);
        switch (gx::InstallOn(device, reinterpret_cast<const void*>(kStockVtable), GetCurrentThreadId()))
        {
        case gx::Installed::Done:
            g_installed = true;
            gx::StartInterval(Qpc(), true);
            Log::Info("gx stream: CGxDevice vtable copied on the device {} at {}: vptr {} -> {} (84 slots, 8 read their "
                      "arguments, the others count and jump; thread {}); \"gx stream (periodic, ...)\" every interval "
                      "(Gx.Stream)",
                      device, where, before, static_cast<const void*>(gx::CopiedVtable()), GetCurrentThreadId());
            break;
        case gx::Installed::Already: g_installed = true; break;
        case gx::Installed::NotStock:
            Log::Warn("gx stream: not observed: the device {} holds the vtable {}, not CGxDeviceD3d's 0x{:08X} (another "
                      "API, gxApi; or another module's device)",
                      device, before, kStockVtable);
            g_installed = true; // nothing to retry
            break;
        case gx::Installed::NoDevice: break;
        }
    }

    void* __cdecl DevCreateDetour(int api, void* windowProc, void* context)
    {
        void* device = g_devCreate(api, windowProc, context);
        if (device) TryInstall("GxDevCreate");
        return device;
    }

    bool                                     g_captureHooksAttached = false;

    void __cdecl RenderWorldDetour(void* frame)
    {
        gx::WorldBegin();
        g_renderWorld(frame);
        gx::WorldEnd();
    }

    void __fastcall SceneBeginDetour(void* self, void* edx)
    {
        g_sceneBegin(self, edx);
        if (gx::capture::Active()) gx::capture::SceneBegin(self);
    }

    void __fastcall StateSyncDetour(void* self, void* edx)
    {
        g_stateSync(self, edx);
        if (gx::capture::Active()) gx::capture::FlushDeferredDraw();
    }

    void __fastcall ConstFlushDetour(void* self, void* edx)
    {
        if (gx::capture::ActiveOrMirror())
        {
            for (uint32_t target : { 0u, 1u })
            {
                const ShadowConstantsView& s = ShadowOf(target);
                if (s.dirtyMin <= s.dirtyMax && s.dirtyMax < 256)
                {
                    gx::capture::Registers(target, s.dirtyMin, s.dirtyMax - s.dirtyMin + 1, &s.constants[s.dirtyMin * 4]);
                }
            }
        }
        g_constFlush(self, edx);
    }

    void __fastcall ConstUnlockDetour(void* self, void* edx, uint32_t target, uint32_t index, uint32_t count)
    {
        g_constUnlock(self, edx, target, index, count);
        if (gx::capture::ActiveOrMirror() && index < 256 && count > 0 && count <= 256 - index)
        {
            gx::capture::Registers(target, index, count, &ShadowOf(target).constants[index * 4]);
        }
    }

    void CaptureLog(const char* line)
    {
        wxl::vulkan::extension::LogLong(line);
    }

    void EnsureCaptureWiring(bool need)
    {
        if (need && !g_installed) TryInstall("capture");
        if (need && !g_captureHooksAttached)
        {
            g_captureHooksAttached = true;
            if (!g_sceneBegin.Attach("CGxDeviceD3d::ISceneBegin (gx capture)", kISceneBegin, &SceneBeginDetour, kOutermost))
            {
                Log::Warn("gx capture: CGxDeviceD3d::ISceneBegin 0x{:08X} not hooked", kISceneBegin);
            }
            if (!g_stateSync.Attach("CGxDeviceD3d::IStateSync (gx capture)", kIStateSync, &StateSyncDetour, kOutermost))
            {
                Log::Warn("gx capture: CGxDeviceD3d::IStateSync 0x{:08X} not hooked", kIStateSync);
            }
            if (!g_constFlush.Attach("CGxDeviceD3d::IShaderConstantsFlush (gx capture)", kConstFlush, &ConstFlushDetour, kOutermost))
            {
                Log::Warn("gx capture: CGxDeviceD3d::IShaderConstantsFlush 0x{:08X} not hooked", kConstFlush);
            }
            if (!g_constUnlock.Attach("CGxDevice::ShaderConstantsUnlock (gx capture)", kConstUnlock, &ConstUnlockDetour, kOutermost))
            {
                Log::Warn("gx capture: CGxDevice::ShaderConstantsUnlock 0x{:08X} not hooked", kConstUnlock);
            }
        }
        gx::SetCaptureHooksEnabled(need);
    }

    void Write(const gx::Interval& in, const char* when)
    {
        if (!in.frames) return;
        wxl::vulkan::extension::LogLong(gx::FormatSummary(in, when, g_mapId, g_inWorld, g_qpcFrequency, kNsPerThunk, kNsPerStub));
        wxl::vulkan::extension::LogLong(gx::FormatSlots(in));
    }
}

namespace wxl::vulkan::extension::gxbridge
{
    bool Install(bool streamOn, bool capture, int captureFrames, bool captureMirror)
    {
        g_on = streamOn;
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        g_qpcFrequency = frequency.QuadPart;

        gx::capture::SetLogger(&CaptureLog);
        gx::capture::SetMirror(captureMirror);

        const bool needHooks = streamOn || capture || captureMirror;
        if (!needHooks)
        {
            Log::Info("gx stream: off (Gx.Stream): the device keeps the client's vtable");
            return true;
        }
        const bool created = g_devCreate.Attach("GxDevCreate (gx stream)", kGxDevCreate, &DevCreateDetour, kOutermost);
        const bool world   = g_renderWorld.Attach("CGWorldFrame::RenderWorld (gx stream)", kRenderWorld, &RenderWorldDetour, kOutermost);
        if (!created) Log::Warn("gx stream: GxDevCreate 0x{:08X} not hooked: the copy is laid at the first frame", kGxDevCreate);
        if (!world)
            Log::Warn("gx stream: CGWorldFrame::RenderWorld 0x{:08X} not hooked: every draw counted as before the world",
                      kRenderWorld);
        TryInstall("the extension's start");
        EnsureCaptureWiring(capture || captureMirror);
        g_lastCaptureRequested = capture;
        if (capture)
        {
            gx::capture::Start(static_cast<uint32_t>(captureFrames > 0 ? captureFrames : 1));
        }
        return created && world;
    }

    void OnFrame(int intervalSeconds, bool capture, int captureFrames, bool captureMirror)
    {
        gx::capture::SetMirror(captureMirror || gx::capture::LiveMirrorActive());
        const bool triggered = capture && !g_lastCaptureRequested;
        g_lastCaptureRequested = capture;

        if (triggered || captureMirror || gx::capture::Active())
        {
            EnsureCaptureWiring(true);
        }
        else if (gx::CaptureHooksEnabled() && !gx::capture::ActiveOrMirror())
        {
            EnsureCaptureWiring(false);
        }

        if (triggered && !gx::capture::Active())
        {
            gx::capture::Start(static_cast<uint32_t>(captureFrames > 0 ? captureFrames : 1));
        }

        if (!g_on) return;
        if (!g_installed)
        {
            TryInstall("a frame (GxDevCreate not seen)");
            return;
        }
        if (!gx::Device()) return;
        const int64_t now = Qpc();
        if (now - gx::Running().qpcStart < int64_t(intervalSeconds > 0 ? intervalSeconds : 60) * g_qpcFrequency) return;
        Write(gx::Roll(now, false), "periodic");
    }

    void WorldEnter(uint32_t mapId)
    {
        if (!g_on || !gx::Device()) return;
        Write(gx::Roll(Qpc(), true), g_inWorld ? "world enter, leaving the last map" : "world enter");
        g_inWorld = true;
        g_mapId   = mapId;
    }

    void WorldLeave(uint32_t mapId)
    {
        if (!g_on || !gx::Device()) return;
        g_mapId = mapId;
        Write(gx::Roll(Qpc(), true), "world leave");
        g_inWorld = false;
    }

    void Stop()
    {
        gx::capture::Stop();
        gx::capture::StopLiveMirror();
        gx::capture::SetMirror(false);
        EnsureCaptureWiring(false);
        if (!g_on && !g_installed) return;
        if (g_on && gx::Device()) Write(gx::Roll(Qpc(), true), "exit");
        if (gx::Uninstall(LiveDevice())) Log::Info("gx stream: stock vtable put back on the device at the exit");
        else Log::Info("gx stream: the device was already gone (or never observed) at the exit");
    }
}
