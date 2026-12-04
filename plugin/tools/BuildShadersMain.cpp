// SPDX-License-Identifier: GPL-3.0-or-later
// wxl-host-vulkan-shaders64 <game folder> [--cache <folder>] [--locale <xxXX>]: opens the archives of <game>\Data in the
// client's order (wxl-vulkan-mpq, ClientArchives.hpp), translates every program of the game's .bls into the library of
// <game>\Cache\VulkanShaders (or --cache), writes the pack and prints the library's lines. The plugin reads that pack when
// it starts, so that even the first session reads every program from it. The install may run this tool after it copies
// the engine. Exit codes: 0 done, 1 the game's archives cannot be opened, 2 usage.

#include "wxl/vulkan/mpq/ClientArchives.hpp"
#include "wxl/vulkan/render/legacy/Dx9Bls.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"

#include <windows.h>

#include <cstdio>
#include <cwchar>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace
{
    /// The word after @p name, or null.
    const wchar_t* Arg(int argc, wchar_t** argv, const wchar_t* name)
    {
        for (int i = 1; i + 1 < argc; ++i)
            if (std::wcscmp(argv[i], name) == 0) return argv[i + 1];
        return nullptr;
    }

    std::string Narrow(const wchar_t* text)
    {
        std::string out;
        for (; text && *text; ++text) out += *text < 128 ? static_cast<char>(*text) : '?';
        return out;
    }

    void PrintRender(void*, wxl::vulkan::render::LogLevel, std::string_view line)
    {
        std::printf("%.*s\n", static_cast<int>(line.size()), line.data());
    }
}

int wmain(int argc, wchar_t** argv)
{
    if (argc < 2 || argv[1][0] == L'-')
    {
        std::printf("usage: wxl-host-vulkan-shaders64 <game folder> [--cache <folder>] [--locale <xxXX>]\n");
        return 2;
    }
    const wchar_t*              game   = argv[1];
    const wchar_t*              cache  = Arg(argc, argv, L"--cache");
    const wchar_t*              locale = Arg(argc, argv, L"--locale");
    const std::filesystem::path folder = cache ? std::filesystem::path(cache) : std::filesystem::path(game) / L"Cache" / L"VulkanShaders";

    const std::filesystem::path data = std::filesystem::path(game) / L"Data";
    std::string                 error;
    const std::unique_ptr<wxl::vulkan::mpq::ClientArchives> files =
        wxl::vulkan::mpq::ClientArchives::Open(data, locale ? Narrow(locale) : std::string("frFR"), error);
    if (!files)
    {
        std::printf("build-shaders: %ls cannot be opened: %s\n", data.c_str(), error.c_str());
        return 1;
    }
    std::printf("build-shaders: %ls, locale %s, %zu archives\n", data.c_str(), files->Locale().c_str(), files->Archives().size());

    wxl::vulkan::render::legacy::Dx9BlsSource source;
    source.list = [&files](std::string_view prefix) {
        std::vector<std::string> paths;
        files->Enumerate(std::string(prefix) + "*", [&](std::string_view path, uint64_t) { paths.emplace_back(path); });
        return paths;
    };
    source.read = [&files](std::string_view path, std::vector<uint8_t>& bytes) { return files->Read(path, bytes); };

    wxl::vulkan::render::legacy::Dx9ShaderLibraryDesc desc;
    desc.folder = folder;
    desc.log    = wxl::vulkan::render::Logger(PrintRender, nullptr);
    const auto library = wxl::vulkan::render::legacy::Dx9ShaderLibrary::Open(std::move(desc));
    library->BuildBase(std::move(source));
    library->WaitBase();
    return 0;
}
