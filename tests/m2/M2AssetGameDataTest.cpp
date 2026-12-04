// The M2 / SKIN / SKEL parser on the game's own files (WXL_HOST_TEST_GAME, build.sh --wow): the loose files of the
// data folder's patch folders, then the files of its archives when the loose ones are few. Without the variable the
// program exits 77 (skipped).

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "support/GameData.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/vulkan/mpq/ClientArchives.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace wxl::vulkan::m2;
using namespace wxl::vulkan::mpq;
using namespace wxl::vulkan::test;

TEST_CASE("M2Asset real game data parse benchmark (auto-skips if WXL_HOST_TEST_GAME Data absent)") {
    const std::filesystem::path dataRoot = GameDataFolder();
    std::error_code ec;
    if (!std::filesystem::exists(dataRoot, ec)) {
        MESSAGE("Data folder not present (set WXL_HOST_TEST_GAME to run): skipped");
        return;
    }

    // 1. Scan loose patch directories under Data\ for .m2/.skin/.skel files (including large HD .skel files!).
    std::vector<std::filesystem::path> looseM2s;
    std::vector<std::filesystem::path> looseSkels;
    for (const auto& entry : std::filesystem::directory_iterator(dataRoot, ec)) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        for (auto it = std::filesystem::recursive_directory_iterator(entry.path(), ec);
             it != std::filesystem::recursive_directory_iterator();
             it.increment(ec)) {
            if (ec || !it->is_regular_file(ec)) {
                continue;
            }
            std::string ext = it->path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            });
            if (ext == ".m2" && looseM2s.size() < 200u) {
                looseM2s.push_back(it->path());
            } else if (ext == ".skel") {
                looseSkels.push_back(it->path());
            }
        }
    }

    // Sort loose .skel largest-first so >10 MiB HD character skeletons are exercised first.
    std::sort(looseSkels.begin(), looseSkels.end(), [&](const auto& a, const auto& b) {
        std::error_code e1, e2;
        return std::filesystem::file_size(a, e1) > std::filesystem::file_size(b, e2);
    });

    size_t parsedM2    = 0u;
    size_t parsedSkins = 0u;
    size_t parsedSkels = 0u;
    size_t maxBones    = 0u;
    size_t maxVerts    = 0u;
    size_t largeSkels  = 0u;
    double totalM2Ms   = 0.0;
    double totalSkelMs = 0.0;

    std::vector<uint8_t> bytes;
    std::string err;

    const size_t maxM2ToTest = (std::min)(looseM2s.size(), size_t{ 40u });
    for (size_t i = 0u; i < maxM2ToTest; ++i) {
        if (!ReadDiskFile(looseM2s[i], bytes)) {
            continue;
        }
        M2ModelData m;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ParseM2(bytes, m, err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        REQUIRE_MESSAGE(ok, looseM2s[i].string() << ": " << err);
        ++parsedM2;
        totalM2Ms += ms;
        maxBones = (std::max)(maxBones, m.bones.size());
        maxVerts = (std::max)(maxVerts, m.vertices.size());

        // Try matching 00.skin next to the .m2
        std::filesystem::path skinPath = looseM2s[i];
        skinPath.replace_extension();
        skinPath += "00.skin";
        if (std::filesystem::exists(skinPath, ec) && ReadDiskFile(skinPath, bytes)) {
            M2SkinData s;
            REQUIRE_MESSAGE(ParseM2Skin(bytes, static_cast<uint32_t>(m.vertices.size()), s, err),
                            skinPath.string() << ": " << err);
            ++parsedSkins;
        }
    }

    const size_t maxSkelToTest = (std::min)(looseSkels.size(), size_t{ 20u });
    for (size_t i = 0u; i < maxSkelToTest; ++i) {
        if (!ReadDiskFile(looseSkels[i], bytes)) {
            continue;
        }
        M2SkeletonData sk;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ParseM2Skel(bytes, sk, err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        REQUIRE_MESSAGE(ok, looseSkels[i].string() << ": " << err);
        ++parsedSkels;
        totalSkelMs += ms;
        maxBones = (std::max)(maxBones, sk.bones.size());
        if (bytes.size() >= (10u << 20)) {
            ++largeSkels;
            std::printf("[M2AssetTest] Large SKEL %s (%.2f MiB): %zu bones, %zu seqs parsed in %.2f ms\n",
                        looseSkels[i].filename().string().c_str(),
                        static_cast<double>(bytes.size()) / (1024.0 * 1024.0),
                        sk.bones.size(), sk.sequences.size(), ms);
        }
    }

    // 2. Also read the game's archives to exercise archive-resident MD20/MD21/SKIN/SKEL if loose folders had few.
    if (parsedM2 < 10u || parsedSkels == 0u) {
        std::string error;
        const auto archives = ClientArchives::Open(dataRoot, {}, error);
        if (archives) {
            std::vector<std::string> archM2s;
            std::vector<std::pair<std::string, uint64_t>> archSkels;
            archives->Enumerate("*.m2", [&](std::string_view p, uint64_t) {
                if (archM2s.size() < 25u) archM2s.emplace_back(p);
            });
            archives->Enumerate("*.skel", [&](std::string_view p, uint64_t size) {
                if (archSkels.size() < 15u || size >= (10u << 20)) {
                    archSkels.emplace_back(p, size);
                }
            });

            for (const std::string& p : archM2s) {
                if (!archives->Read(p, bytes)) continue;
                M2ModelData m;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = ParseM2(bytes, m, err);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                REQUIRE_MESSAGE(ok, p << ": " << err);
                ++parsedM2;
                totalM2Ms += ms;
                maxBones = (std::max)(maxBones, m.bones.size());
                maxVerts = (std::max)(maxVerts, m.vertices.size());

                std::string skinP = p.substr(0, p.size() - 3u) + "00.skin";
                if (archives->Read(skinP, bytes)) {
                    M2SkinData s;
                    REQUIRE_MESSAGE(ParseM2Skin(bytes, static_cast<uint32_t>(m.vertices.size()), s, err),
                                    skinP << ": " << err);
                    ++parsedSkins;
                }
            }

            // Test up to 10 archived .skel files (prioritizing largest)
            std::sort(archSkels.begin(), archSkels.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t i = 0u; i < (std::min)(archSkels.size(), size_t{ 10u }); ++i) {
                if (!archives->Read(archSkels[i].first, bytes)) continue;
                M2SkeletonData sk;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = ParseM2Skel(bytes, sk, err);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                REQUIRE_MESSAGE(ok, archSkels[i].first << ": " << err);
                ++parsedSkels;
                totalSkelMs += ms;
                maxBones = (std::max)(maxBones, sk.bones.size());
                if (bytes.size() >= (10u << 20)) {
                    ++largeSkels;
                    std::printf("[M2AssetTest] Mounted Large SKEL %s (%.2f MiB): %zu bones, %zu seqs parsed in %.2f ms\n",
                                archSkels[i].first.c_str(),
                                static_cast<double>(bytes.size()) / (1024.0 * 1024.0),
                                sk.bones.size(), sk.sequences.size(), ms);
                }
            }
        }
    }

    std::printf("[M2AssetTest] Real data summary: %zu M2 (%.2f ms total), %zu SKIN, %zu SKEL (%zu >=10 MiB, %.2f ms total), maxBones=%zu, maxVerts=%zu\n",
                parsedM2, totalM2Ms, parsedSkins, parsedSkels, largeSkels, totalSkelMs, maxBones, maxVerts);
    std::fflush(stdout);
    CHECK(parsedM2 > 0u);
}

int main(int argc, char** argv) {
    return RunGameDataTests(argc, argv);
}
