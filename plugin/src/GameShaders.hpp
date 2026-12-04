// SPDX-License-Identifier: GPL-3.0-or-later
// The game's shader files for the plugin's translated programs (render/legacy/Dx9ShaderLibrary.hpp): where the .bls are read
// from (the host's files service) and where the library lives on disk.

#pragma once

#include "wxl/HostPluginApi.h"
#include "wxl/vulkan/render/legacy/Dx9Bls.hpp"

#include <filesystem>

namespace wxl::vulkan::plugin
{
    /// The .bls of the client's own archive chain, listed and read through the host's files service (List, GetFileSize and
    /// ReadFile). @p files must outlive every call; its calls fail until the chain is ready.
    wxl::vulkan::render::legacy::Dx9BlsSource BlsSourceOf(const WXL_HostFilesApi& files);

    /// <game>\Cache\VulkanShaders, from the game folder the host reports (@p gameDirUtf8, empty when it does not know the
    /// folder, as in tests); empty then.
    std::filesystem::path ShaderFolderOf(const char* gameDirUtf8);
}
