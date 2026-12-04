// SPDX-License-Identifier: GPL-3.0-or-later
// The extension's side of loading the engine's Vulkan plugin (wxl-host-vulkan64.dll, plugin/): the settings block
// it carries (the Render.* values) and the load call, made through the HostPort. Without the SDK: the extension and its test
// without the game (tests/extension/GxSwitchTest.cpp) share it.
//
// The plugin is loaded once the engine is up (after HostPort::EnsureReady) and before the first message to it
// (RenderGpuQuery, SwitchDisplay::Start). A failure is returned with its reason: the extension stops the game with it
// when Render.VulkanBackend is on, as for a missing engine.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace wxl::vulkan::extension
{
    class HostPort;
}

namespace wxl::vulkan::extension::gx::sw
{
    /// What the extension passes to the plugin (protocol/VulkanOpcodes.hpp, namespace settings).
    struct VulkanPluginOptions
    {
        bool        vulkanBackend        = true;   ///< Render.VulkanBackend
        bool        probe                = false;  ///< Render.Probe: the probe alone, when the switch is off
        std::string adapter;                       ///< Render.Adapter, without spaces or line breaks
        bool        floorFatal           = true;   ///< Render.Floor 1, or the switch on
        bool        texelsInSystemMemory = false;  ///< Render.SwitchTexelsInSystemMemory
        int         gpuTrail             = 1;      ///< Render.SwitchGpuTrail, 0 to 3
        bool        implicitLayers       = false;  ///< the Vulkan loader's implicit layers stay on (a diagnostic)
        std::string exe;                           ///< the program whose Windows GPU preference is read (tests)
        int         timingSample         = 8;      ///< Gx.TimingSample, 1 to 64
    };

    /// The plugin's settings block: UTF-8 "key=value" lines.
    std::string VulkanPluginSettings(const VulkanPluginOptions& options);

    /// <folder>\wxl-host-vulkan64.dll: the plugin sits beside wxl-host64.exe, in the host extension's folder (UTF-8).
    std::string VulkanPluginPath(std::string_view folderUtf8);

    /// A wide string as UTF-8 (the paths of a test's command line).
    std::string Utf8(const std::wstring& wide);

    /// Loads the plugin into the engine with @p settings (a block as VulkanPluginSettings makes it, plus any lines a test
    /// adds). Waits for the engine and for the plugin's start. False with the reason in @p error: the engine holds no such
    /// plugin, the file is missing, the plugin speaks another protocol, or it failed to start.
    bool LoadVulkanPlugin(HostPort& host, const std::string& pluginPathUtf8, std::string_view settings, std::string& error);
}
