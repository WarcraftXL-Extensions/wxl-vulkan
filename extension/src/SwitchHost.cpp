// The extension's side of the Vulkan switch (SwitchHost.hpp): the load of the engine's Vulkan plugin, the device factory, the
// settings it follows, the frame events.

#include "SwitchHost.hpp"

#include "LongLog.hpp"
#include "gx/GxCapture.hpp"
#include "gx/GxDeviceVk.hpp"
#include "gx/GxNative.hpp"
#include "gx/NativeM2.hpp"
#include "gx/SceneTags.hpp"
#include "gx/switch/VulkanPlugin.hpp"
#include "host/HostPort.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <string>

namespace wxl::vulkan::extension::switchhost
{
    namespace vk = wxl::vulkan::extension::gx::vkdevice;
    namespace m2 = wxl::vulkan::extension::gx::nativem2;
    namespace sw = wxl::vulkan::extension::gx::sw;

    void SwitchHost::Configure(const RenderSettings& render, int timingSample, const std::string& pluginFolderUtf8, HostPort& host,
                               FatalFn onFatal)
    {
        m_host    = &host;
        m_onFatal = onFatal;
        m_active  = render.VulkanBackend;
        // The engine starts nothing of Vulkan unless the plugin is loaded: with Render.VulkanBackend for the switch (which
        // needs the plugin's GPU probe, the answer to its RenderGpuQuery), with Render.Probe for the probe alone (a diagnostic).
        m_loadPlugin = m_active || render.Probe;
        if (m_loadPlugin)
        {
            sw::VulkanPluginOptions options;
            options.vulkanBackend = m_active;
            options.probe         = render.Probe;
            const std::string& adapter = render.Adapter;
            if (!adapter.empty() && adapter.find_first_of(" \t\"") == std::string::npos)
                options.adapter = adapter;
            else if (!adapter.empty())
                wxl::Log::Warn("wxl-vulkan: Render.Adapter '{}' ignored: an index or vvvv:dddd, without spaces", adapter);
            options.floorFatal = render.Floor == 1 || m_active;
            // Where the plugin writes the texels on their way to an image, and how far the GPU got for a lost device's report
            // (read at the plugin's start).
            options.texelsInSystemMemory = render.SwitchTexelsInSystemMemory;
            options.gpuTrail             = std::clamp(render.SwitchGpuTrail, 0, 3);
            options.timingSample         = timingSample;
            m_pluginPath                 = sw::VulkanPluginPath(pluginFolderUtf8);
            m_pluginSettings             = sw::VulkanPluginSettings(options);
        }
        if (m_active)
            wxl::Log::Info("wxl-vulkan: the switch's texels written by the engine into {} (Render.SwitchTexelsInSystemMemory)",
                           render.SwitchTexelsInSystemMemory ? "the system's memory, copied by the GPU" : "the GPU's memory through the bus");
        // wxl.gxnative in both modes (Available() answers 0 with the client's D3D9).
        wxl::vulkan::extension::gx::native::Publish(m_active);
        if (m_active)
        {
            vk::RegisterMessages(host);
            if (!vk::InstallFactory(onFatal))
                onFatal("Render.VulkanBackend is on but this core has no wxl.graphics.device v2 (see wxl-core.log)");
        }
    }

    void SwitchHost::LoadPlugin()
    {
        if (!m_loadPlugin) return;
        std::string error;
        if (!m_host->EnsureReady())
            error = "the engine is not ready (see the host's log)";
        else if (sw::LoadVulkanPlugin(*m_host, m_pluginPath, m_pluginSettings, error))
        {
            wxl::Log::Info("wxl-vulkan: the engine's Vulkan plugin is loaded ({})", m_active ? "Render.VulkanBackend" : "Render.Probe, the probe alone");
            return;
        }
        // No fallback with the switch on: the game stops with the reason, as for a missing engine.
        if (m_active) m_onFatal(error.c_str());
        wxl::Log::Warn("wxl-vulkan: {} (Render.Probe: the game goes on)", error);
    }

    void SwitchHost::Start(const GxSettings& gx, const RenderSettings& render)
    {
        wxl::vulkan::extension::gx::capture::SetLogger([](const char* line) { wxl::vulkan::extension::LogLong(line); });
        m_capture = gx.Capture;
        wxl::Log::Info("gx switch: Gx.Stream does not apply (no D3D9 device); Gx.Capture writes a "
                       "keyframe of the switch's stream and the engine's image of it{}",
                       m_capture ? " (on: after the first 300 frames)" : "");
        ApplyDevice(render);
        wxl::vulkan::extension::gx::scenetags::Install();
        ApplyNativeM2(render);
        m2::Install();
    }

    void SwitchHost::ApplyDevice(const RenderSettings& render)
    {
        vk::SetOptions(render.SwitchFramesInFlight, render.SwitchShadowAnisotropy);
        vk::SetCaptureDeltas(render.SwitchCaptureDeltas);
        vk::SetPipelineWarm(render.SwitchPipelineWarm);
        vk::SetAlphaTestVariants(render.SwitchAlphaTestVariants);
        vk::SetDisplayCheck(render.SwitchDisplayCheck);
        vk::SetNativePasses(render.SwitchNativePasses);
        vk::SetKeyedMutex(render.SwitchKeyedMutex);
    }

    void SwitchHost::ApplyNativeM2(const RenderSettings& render)
    {
        m2::SetEnabled(render.SwitchNativeM2);
        m2::SetDebugTint(render.SwitchNativeM2DebugTint);
    }

    void SwitchHost::Follow(const RenderSettings& render)
    {
        ApplyDevice(render);
        ApplyNativeM2(render);
    }

    void SwitchHost::Stop()
    {
        m2::Shutdown();
        wxl::vulkan::extension::gx::scenetags::Shutdown();
        vk::Shutdown();
    }

    void SwitchHost::Roll(const char* when, bool force, int streamInterval)
    {
        LARGE_INTEGER now, frequency;
        QueryPerformanceCounter(&now);
        QueryPerformanceFrequency(&frequency);
        const int interval = streamInterval > 0 ? streamInterval : 60;
        if (!force && now.QuadPart - m_roll < int64_t(interval) * frequency.QuadPart) return;
        m_roll = now.QuadPart;
        const std::string line = vk::Roll(when);
        if (!line.empty()) wxl::vulkan::extension::LogLong(line);
        const std::string native = wxl::vulkan::extension::gx::native::Roll(when);
        if (!native.empty()) wxl::vulkan::extension::LogLong(native);
        const std::string m2Line = m2::Roll(when);
        if (!m2Line.empty()) wxl::vulkan::extension::LogLong(m2Line);
    }

    void SwitchHost::Update(const GxSettings& gx) { Roll("periodic", false, gx.StreamInterval); }

    void SwitchHost::WorldRender() { wxl::vulkan::extension::gx::native::WorldBegin(); }

    void SwitchHost::WorldSceneEnd() { wxl::vulkan::extension::gx::native::WorldEnd(); }

    void SwitchHost::WorldRenderEnd(const RenderSettings& render)
    {
        wxl::vulkan::extension::gx::native::TestPass(render.SwitchNativePassTest);
    }

    void SwitchHost::Frame(const GxSettings& gx)
    {
        const bool capture = gx.Capture;
        if (capture && !m_capture)
        {
            vk::ArmKeyframe();
            m_captureDone = true;
        }
        if (capture && m_capture && !m_captureDone && ++m_frames >= 300 && vk::Active()) m_captureDone = vk::ArmKeyframe();
        m_capture = capture;
    }

    void SwitchHost::WorldEnter() { Roll("world enter", true, 0); }

    void SwitchHost::WorldLeave()
    {
        m2::Reset();
        Roll("world leave", true, 0);
    }
}
