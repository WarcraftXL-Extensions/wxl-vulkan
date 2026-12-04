// wxl-vulkan: the x86 half of the Vulkan switch, a WarcraftXL extension of its own. It makes the client's CGxDevice without
// D3D9, captures the GX calls into the shared stream ring, shows the images the engine's Vulkan plugin
// (wxl-host-vulkan64.dll) renders through a D3D11 display, and publishes wxl.gxnative. It reaches the x64 side only through the
// public wxl.host service of the wxl-host extension: it has the engine load the plugin, posts and receives the plugin's
// messages, and finds the engine's process to hand it the shared images.
//
// Loaded at the "engine" stage (wxl.json), after wxl-host's "startup" stage (which publishes wxl.host) and before the client
// makes its device (GxDevCreate 0x00681290, inside InitializeGlobal 0x004067F0): the device factory and the observer's hooks
// are in place when the client asks for its device. Without the wxl.host service this extension does nothing but log one line:
// no Vulkan without the host, and the client's device is left alone.
//
// Two modes, chosen once at the start by Render.VulkanBackend:
//   - on: the game is drawn by the host in Vulkan (SwitchHost.hpp); a missing GPU, floor, plugin or engine stops the game with
//     its reason, there is no Direct3D 9 fallback;
//   - off: the client's Direct3D 9 draws, and the GX stream observer and the capture look at its device (gx/GxBridge.hpp).

#include "GxSettings.settings.hpp"
#include "RenderSettings.settings.hpp"
#include "SwitchHost.hpp"
#include "gx/GxBridge.hpp"
#include "gx/GxCapture.hpp"
#include "host/WxlHostPort.hpp"
#include "wxl/host/settings/MultiSettings.hpp"

#include <wxl/Host.hpp>
#include <wxl/offsets/free/S.hpp>
#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <memory>
#include <string>

using namespace wxl;

namespace
{
    constexpr uintptr_t kReleaseD3dResources = 0x00690150; ///< CGxDeviceD3d::IReleaseD3dResources (wxl/offsets/CGxDeviceD3d.hpp)

    using ReleaseResourcesFn = void(__fastcall*)(void* self, void* edx, int32_t freeTextures);
    Hook<ReleaseResourcesFn>        g_releaseResources;

    /// The client lets its device's objects go before each of its Resets and before it destroys the device: the
    /// capture forgets the shader registers it holds, which the device no longer keeps.
    void __fastcall ReleaseResourcesDetour(void* self, void* edx, int32_t freeTextures)
    {
        wxl::vulkan::extension::gx::capture::RegistersLost();
        g_releaseResources(self, edx, freeTextures);
    }

    /// Stops the game through the client's error path; never returns.
    [[noreturn]] void StopTheGame(const char* reason)
    {
        Log::Error("wxl-vulkan: FATAL {} - the game stops (no Direct3D 9 fallback once Vulkan is chosen)", reason);
        const auto fatal = reinterpret_cast<offsets::SErrDisplayAppFatalFn>(offsets::SErrDisplayAppFatal);
        fatal("wxl-vulkan: %s", reason);
        // SErrDisplayAppFatal exits the process; should it ever return, leave anyway.
        MessageBoxA(nullptr, reason, "wxl-vulkan", MB_OK | MB_ICONERROR);
        ExitProcess(1);
    }
}

class VulkanExtension : public Extension
{
    Service<Host>                                                    m_hostService;
    std::unique_ptr<wxl::vulkan::extension::WxlHostPort>                  m_port;
    wxl::host::settings::MultiSettings<RenderSettings, GxSettings>   m_settings;
    Listener                                                         m_renderFollow;
    wxl::vulkan::extension::switchhost::SwitchHost                        m_switch;
    bool                                                             m_running = false;  ///< the host is there: the extension works

    void OnStart() override
    {
        const Host* host = m_hostService.Get();
        if (!host)
        {
            Log::Warn("wxl-vulkan: the wxl.host service is not published (wxl-host is not installed or did not load): no Vulkan, "
                      "the client's device is left alone");
            return;
        }
        m_running = true;
        m_port    = std::make_unique<wxl::vulkan::extension::WxlHostPort>(*host);

        m_settings.Start();
        const auto& sRender = m_settings.Get<RenderSettings>();
        const auto& sGx     = m_settings.Get<GxSettings>();

        // The per-draw timers' sample: the capture's timers and the Vulkan plugin's (a setting of its load).
        const int timingSample = std::clamp(sGx.TimingSample, 1, 64);
        wxl::vulkan::extension::gx::capture::SetCostSample(static_cast<uint32_t>(timingSample));
        Log::Info("wxl-vulkan: capture and engine timers (Gx.TimingSample): {}; a draw and a constants write are timed one call in {} and "
                  "scaled, the other calls every time",
                  timingSample == 1 ? "every call" : "sampled", timingSample);

        // The Vulkan side (the switch, or the probe alone) is the engine's plugin wxl-host-vulkan64.dll, in the host extension's
        // folder: its settings and the switch's device factory are prepared here, then the plugin is loaded into the engine
        // before anything asks it for the GPU. Without Render.VulkanBackend or Render.Probe the plugin is not loaded and
        // nothing of Vulkan starts.
        const char* hostDir = host->HostDir();
        m_switch.Configure(sRender, timingSample, hostDir ? hostDir : "", *m_port, &StopTheGame);
        m_switch.LoadPlugin();

        if (m_switch.Active())
        {
            m_switch.Start(sGx, sRender);
            m_renderFollow = On(m_settings.Changed(), [this](const SettingChangedArgs&) {
                m_switch.Follow(m_settings.Get<RenderSettings>());
            });
            return;
        }

        // The GX stream observer and the capture (D3D9 mode).
        wxl::vulkan::extension::gxbridge::Install(sGx.Stream, sGx.Capture, sGx.CaptureFrames, sGx.CaptureMirror);

        // The release before the client's own (IReleaseD3dResources) is attached once: it costs nothing a frame.
        if (!g_releaseResources.Attach("CGxDeviceD3d::IReleaseD3dResources (gx capture)", kReleaseD3dResources, &ReleaseResourcesDetour))
            Log::Warn("gx capture: CGxDeviceD3d::IReleaseD3dResources 0x{:08X} not hooked: the capture keeps its shader registers across a reset",
                      kReleaseD3dResources);
    }

    void OnStop() override
    {
        if (!m_running) return;
        m_switch.Stop();
        wxl::vulkan::extension::gxbridge::Stop();
    }

    void OnUpdate(float, uint32_t) override
    {
        if (m_running && m_switch.Active()) m_switch.Update(m_settings.Get<GxSettings>());
    }

    /// The world's frame block, at its begin and its end (wxl.gxnative v3).
    void OnWorldRender(void*) override
    {
        if (m_running && m_switch.Active()) m_switch.WorldRender();
    }

    void OnWorldSceneEnd(void*, void*) override
    {
        if (m_running && m_switch.Active()) m_switch.WorldSceneEnd();
    }

    /// Render.SwitchNativePassTest: the test pass over the world (before the interface).
    void OnWorldRenderEnd(void*) override
    {
        if (m_running && m_switch.Active()) m_switch.WorldRenderEnd(m_settings.Get<RenderSettings>());
    }

    void OnFrame(void*) override
    {
        if (!m_running) return;
        const auto& gx = m_settings.Get<GxSettings>();
        if (m_switch.Active())
        {
            m_switch.Frame(gx);
            return;
        }
        wxl::vulkan::extension::gxbridge::OnFrame(gx.StreamInterval, gx.Capture, gx.CaptureFrames, gx.CaptureMirror);
    }

    void OnWorldEnter(MapId map) override
    {
        if (!m_running) return;
        if (m_switch.Active())
        {
            m_switch.WorldEnter();
            return;
        }
        wxl::vulkan::extension::gxbridge::WorldEnter(map);
    }

    void OnWorldLeave(MapId map) override
    {
        if (!m_running) return;
        if (m_switch.Active())
        {
            m_switch.WorldLeave();
            return;
        }
        wxl::vulkan::extension::gxbridge::WorldLeave(map);
    }
};

Export<VulkanExtension> extension;
