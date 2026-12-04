// SPDX-License-Identifier: GPL-3.0-or-later
// The native programs' files through the host's files service (NativeFiles.hpp).

#include "NativeFiles.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace wxl::vulkan::plugin
{
    void ChainAccess(wxl::vulkan::render::native::RegistryDesc& desc, const WXL_HostFilesApi& files)
    {
        const WXL_HostFilesApi* api = &files;
        desc.chain.read = [api](const std::string& path, std::vector<uint8_t>& bytes) {
            if (!api->IsChainReady()) return false;  // the client's archives are not all open yet
            constexpr uint64_t kMaxBytes = 64ull << 20;
            uint64_t           size      = 0;
            if (!api->GetFileSize(path.c_str(), &size) || size > kMaxBytes) return false;
            bytes.resize(static_cast<size_t>(size));
            uint32_t got = 0;
            return api->ReadFile(path.c_str(), bytes.data(), static_cast<uint32_t>(bytes.size()), &got) && got == bytes.size();
        };
        desc.chain.stamp = [api](const std::string& path) -> std::optional<uint64_t> {
            if (!api->IsChainReady()) return std::nullopt;
            WXL_HostFileStamp stamp{};
            if (!api->GetLoose(path.c_str(), nullptr, 0, &stamp)) return std::nullopt;  // inside an archive (or absent): never reloaded
            return stamp.size * 0x9E3779B97F4A7C15ull ^ stamp.writeTime;
        };
    }
}
