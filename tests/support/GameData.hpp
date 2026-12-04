// What the tests that read the game's files share: the game's Data folder, named by the variable WXL_HOST_TEST_GAME
// (build.sh --wow), a whole-file read from disk, and the main of such a test program, which exits 77 (skipped for
// ctest) when the variable is not given. Include it after <doctest/doctest.h> in a unit that says
// DOCTEST_CONFIG_IMPLEMENT.

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace wxl::vulkan::test {

    /// <WXL_HOST_TEST_GAME>\Data, or an empty path when the variable is not given.
    inline std::filesystem::path GameDataFolder() {
        const char* game = std::getenv("WXL_HOST_TEST_GAME");
        return (game && game[0]) ? std::filesystem::path(game) / "Data" : std::filesystem::path();
    }

    /// The whole file @p path into @p out; false when it cannot be read.
    inline bool ReadDiskFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return false;
        }
        const auto size = file.tellg();
        if (size <= 0) {
            out.clear();
            return size == 0;
        }
        out.resize(static_cast<size_t>(size));
        file.seekg(0, std::ios::beg);
        return static_cast<bool>(file.read(reinterpret_cast<char*>(out.data()), size));
    }

    /// The main of a test program that reads the game's files: 77 without WXL_HOST_TEST_GAME, else doctest's result.
    inline int RunGameDataTests(int argc, char** argv) {
        if (GameDataFolder().empty()) {
            std::printf("WXL_HOST_TEST_GAME is not set (build.sh --wow): skipped\n");
            return 77;
        }
        doctest::Context context;
        context.applyCommandLine(argc, argv);
        return context.run();
    }

} // namespace wxl::vulkan::test
