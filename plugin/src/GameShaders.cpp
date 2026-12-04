// SPDX-License-Identifier: GPL-3.0-or-later
// The game's shader files for the plugin's translated programs (GameShaders.hpp).

#include "GameShaders.hpp"

#include "PathText.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace wxl::vulkan::plugin
{
    namespace
    {
        /// The largest .bls read.
        constexpr uint64_t kMaxBlsBytes = 64ull << 20;

        int __cdecl CollectPath(void* user, const char* path)
        {
            static_cast<std::vector<std::string>*>(user)->emplace_back(path);
            return 0;
        }
    }

    wxl::vulkan::render::legacy::Dx9BlsSource BlsSourceOf(const WXL_HostFilesApi& files)
    {
        const WXL_HostFilesApi* api = &files;
        wxl::vulkan::render::legacy::Dx9BlsSource source;
        source.list = [api](std::string_view folder) {
            std::vector<std::string> paths;
            const std::string        prefix(folder);
            api->List(prefix.c_str(), nullptr, &CollectPath, &paths);
            return paths;
        };
        source.read = [api](std::string_view path, std::vector<uint8_t>& bytes) {
            const std::string name(path);
            uint64_t          size = 0;
            if (!api->GetFileSize(name.c_str(), &size) || size > kMaxBlsBytes) return false;
            bytes.resize(static_cast<size_t>(size));
            uint32_t got = 0;
            return api->ReadFile(name.c_str(), bytes.data(), static_cast<uint32_t>(bytes.size()), &got) && got == bytes.size();
        };
        return source;
    }

    std::filesystem::path ShaderFolderOf(const char* gameDirUtf8)
    {
        if (!gameDirUtf8 || !gameDirUtf8[0]) return {};
        return PathFromUtf8(gameDirUtf8) / L"Cache" / L"VulkanShaders";
    }
}
