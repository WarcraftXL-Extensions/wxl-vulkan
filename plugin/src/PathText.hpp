// SPDX-License-Identifier: GPL-3.0-or-later
// Paths and text the host hands over as UTF-8 (the host's directories, the settings), made into the types the renderer takes.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace wxl::vulkan::plugin
{
    /// The path named by a UTF-8 string.
    std::filesystem::path PathFromUtf8(std::string_view text);

    /// The UTF-8 string of a path.
    std::string PathToUtf8(const std::filesystem::path& path);

    /// The UTF-16 text of a UTF-8 string (empty when it is not valid UTF-8).
    std::wstring WideFromUtf8(std::string_view text);
}
