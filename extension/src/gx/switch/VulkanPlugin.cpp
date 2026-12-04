// SPDX-License-Identifier: GPL-3.0-or-later
// The extension's side of loading the engine's Vulkan plugin (VulkanPlugin.hpp).

#include "gx/switch/VulkanPlugin.hpp"

#include "host/HostPort.hpp"
#include "wxl/host/protocol/VulkanOpcodes.hpp"

#include <windows.h>

#include <algorithm>
#include <string>

namespace wxl::vulkan::extension::gx::sw
{
    namespace
    {
        namespace keys = host::protocol::vulkan::settings;

        void Add(std::string& block, const char* key, std::string_view value)
        {
            block += key;
            block += '=';
            block += value;
            block += '\n';
        }
    }

    std::string VulkanPluginSettings(const VulkanPluginOptions& options)
    {
        std::string block;
        Add(block, keys::kVulkanBackend, options.vulkanBackend ? "1" : "0");
        Add(block, keys::kProbe, options.probe ? "1" : "0");
        // A value with a line break would end its line: only plain values go in.
        if (!options.adapter.empty() && options.adapter.find_first_of("\r\n") == std::string::npos)
            Add(block, keys::kAdapter, options.adapter);
        Add(block, keys::kFloor, options.floorFatal ? "fatal" : "log");
        Add(block, keys::kTexelStaging, options.texelsInSystemMemory ? "system" : "device");
        Add(block, keys::kGpuTrail, std::to_string(std::clamp(options.gpuTrail, 0, 3)));
        Add(block, keys::kImplicitLayers, options.implicitLayers ? "1" : "0");
        if (!options.exe.empty() && options.exe.find_first_of("\r\n") == std::string::npos) Add(block, keys::kExe, options.exe);
        Add(block, keys::kTimingSample, std::to_string(std::clamp(options.timingSample, 1, 64)));
        return block;
    }

    std::string VulkanPluginPath(std::string_view folderUtf8)
    {
        const std::string file = host::protocol::vulkan::kPluginFile;
        std::string       path(folderUtf8);
        if (!path.empty() && path.back() != '\\' && path.back() != '/') path += '\\';
        return path + file;
    }

    std::string Utf8(const std::wstring& wide)
    {
        if (wide.empty()) return {};
        const int length = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
        if (length <= 0) return {};
        std::string utf8(static_cast<size_t>(length), '\0');
        WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), static_cast<int>(wide.size()), utf8.data(), length, nullptr, nullptr);
        return utf8;
    }

    bool LoadVulkanPlugin(HostPort& host, const std::string& pluginPathUtf8, std::string_view settings, std::string& error)
    {
        std::string reason;
        if (host.LoadPlugin(pluginPathUtf8.c_str(), std::string(settings), host::protocol::vulkan::kProtocolVersion, reason)) return true;
        error = "the engine's Vulkan plugin did not load: " + reason;
        return false;
    }
}
