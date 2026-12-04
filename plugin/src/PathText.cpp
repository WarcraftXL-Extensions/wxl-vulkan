// SPDX-License-Identifier: GPL-3.0-or-later
// Paths and text the host hands over as UTF-8 (PathText.hpp).

#include "PathText.hpp"

#include <windows.h>

namespace wxl::vulkan::plugin
{
    std::wstring WideFromUtf8(std::string_view text)
    {
        if (text.empty()) return {};
        const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
        if (length <= 0) return {};
        std::wstring wide(static_cast<size_t>(length), L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), wide.data(), length);
        return wide;
    }

    std::filesystem::path PathFromUtf8(std::string_view text) { return std::filesystem::path(WideFromUtf8(text)); }

    std::string PathToUtf8(const std::filesystem::path& path)
    {
        const std::u8string utf8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
    }
}
