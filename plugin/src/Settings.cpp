// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's settings (Settings.hpp).

#include "Settings.hpp"

#include "HostAccess.hpp"

#include "wxl/host/protocol/TimingSample.hpp"
#include "wxl/host/protocol/VulkanOpcodes.hpp"

#include <algorithm>
#include <cstdlib>

namespace wxl::vulkan::plugin
{
    namespace
    {
        namespace keys = host::protocol::vulkan::settings;

        bool Flag(const char* key, bool otherwise)
        {
            const std::optional<std::string> value = Setting(key);
            if (!value) return otherwise;
            return *value == "1";
        }
    }

    Settings ReadSettings()
    {
        Settings s;
        s.selected           = Flag(keys::kVulkanBackend, false);
        s.probeAlone         = Flag(keys::kProbe, false);
        s.implicitLayers     = Flag(keys::kImplicitLayers, false);
        s.adapter            = Setting(keys::kAdapter).value_or(std::string());
        s.exe                = Setting(keys::kExe).value_or(std::string());
        s.floorFatal         = Setting(keys::kFloor).value_or(std::string()) == "fatal";
        s.systemTexelStaging = Setting(keys::kTexelStaging).value_or(std::string()) == "system";
        // Without the key, level 1; a value outside 0 to 3 is clamped.
        if (const std::optional<std::string> trail = Setting(keys::kGpuTrail))
            s.gpuTrail = static_cast<uint32_t>(std::clamp(std::atoi(trail->c_str()), 0, 3));
        s.timingSample = host::protocol::kDefaultTimingSample;
        if (const std::optional<std::string> sample = Setting(keys::kTimingSample))
            s.timingSample = static_cast<uint32_t>(std::clamp(std::atoi(sample->c_str()), 1, 64));
        return s;
    }
}
