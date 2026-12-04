// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's settings: the values the terminal's Render.* settings carry in the load call's block
// (protocol/VulkanOpcodes.hpp, namespace settings), read once from the host when the plugin starts.

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::plugin
{
    struct Settings
    {
        /// Render.VulkanBackend: the switch is selected. Nothing of Vulkan starts without it, but the probe alone.
        bool selected = false;
        /// Render.Probe: the probe alone, when the switch is not selected.
        bool probeAlone = false;
        /// Render.Adapter: an index or vvvv:dddd; empty is Windows' choice for the exe, else the best GPU.
        std::string adapter;
        /// Render.Floor "fatal": a GPU below the Vulkan 1.3 floor stops the engine with the reason.
        bool floorFatal = false;
        /// Render.SwitchTexelStaging "system": the texels go through a ring in the system's memory.
        bool systemTexelStaging = false;
        /// Render.SwitchGpuTrail, 0 to 3.
        uint32_t gpuTrail = 1;
        /// Render.ImplicitLayers: the Vulkan loader's implicit layers stay enabled.
        bool implicitLayers = false;
        /// Render.Exe: the program whose Windows GPU preference is read; empty is the terminal's process.
        std::string exe;
        /// Gx.TimingSample: the timers read the clock on one call in this many, 1 to 64.
        uint32_t timingSample = 8;

        /// Whether any part of the plugin runs: the switch or the probe alone.
        bool Active() const { return selected || probeAlone; }
    };

    /// Reads the settings from the host (HostAccess.hpp).
    Settings ReadSettings();
}
