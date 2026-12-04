// The animation engine on the game's own models and skeletons (WXL_HOST_TEST_GAME, build.sh --wow): loose .m2 and
// .skel files of the data folder, else the large .skel files of its archives. Without the variable the program exits
// 77 (skipped).

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "support/GameData.hpp"
#include "wxl/vulkan/animation/M2AnimationSystem.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/vulkan/mpq/ClientArchives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

using namespace wxl::vulkan::animation;
using namespace wxl::vulkan::m2;
using namespace wxl::vulkan::mpq;
using namespace wxl::vulkan::test;

TEST_CASE("M2AnimationSystem: Real-asset smoke test on loose .m2 / .skel if present") {
    const std::filesystem::path dataRoot = GameDataFolder();
    std::error_code             ec;
    if (!std::filesystem::exists(dataRoot, ec)) {
        MESSAGE("Skipping real-asset animation smoke test (set WXL_HOST_TEST_GAME to run)");
        return;
    }

    std::vector<std::filesystem::path> m2Files;
    std::vector<std::filesystem::path> skelFiles;
    for (auto it = std::filesystem::recursive_directory_iterator(dataRoot, ec);
         it != std::filesystem::recursive_directory_iterator() && (m2Files.size() < 12u || skelFiles.size() < 6u);
         it.increment(ec)) {
        if (ec || !it->is_regular_file(ec)) continue;
        std::string ext = it->path().extension().string();
        for (char& c : ext) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (ext == ".m2" && m2Files.size() < 12u) {
            m2Files.push_back(it->path());
        } else if (ext == ".skel" && skelFiles.size() < 6u) {
            skelFiles.push_back(it->path());
        }
    }

    std::vector<uint8_t> bytes;
    std::string          err;
    uint32_t             evaluatedModels = 0u;
    uint32_t             evaluatedSkels  = 0u;
    uint32_t             maxBones        = 0u;

    for (const auto& p : m2Files) {
        if (!ReadDiskFile(p, bytes)) continue;
        M2ModelData m;
        if (!ParseM2(bytes, m, err) || m.bones.empty()) continue;

        SkeletonEvalInput in;
        in.model             = &m;
        in.anim.timeMs       = 350u;
        in.anim.globalTimeMs = 350u;
        std::vector<Mat4>       mats(m.bones.size());
        std::vector<BoneMat3x4> gpu(m.bones.size());
        REQUIRE(EvaluateSkeleton(in, mats, gpu) == m.bones.size());
        for (const BoneMat3x4& b : gpu) {
            CHECK(std::isfinite(b.row0[0]));
            CHECK(std::isfinite(b.row1[1]));
            CHECK(std::isfinite(b.row2[2]));
        }
        maxBones = (std::max)(maxBones, static_cast<uint32_t>(m.bones.size()));
        ++evaluatedModels;
    }

    for (const auto& p : skelFiles) {
        if (!ReadDiskFile(p, bytes)) continue;
        M2SkeletonData sk;
        if (!ParseM2Skel(bytes, sk, err) || sk.bones.empty()) continue;

        SkeletonEvalInput in;
        in.skeleton          = &sk;
        in.anim.timeMs       = 350u;
        in.anim.globalTimeMs = 350u;
        std::vector<Mat4>       mats(sk.bones.size());
        std::vector<BoneMat3x4> gpu(sk.bones.size());
        REQUIRE(EvaluateSkeleton(in, mats, gpu) == sk.bones.size());
        for (const BoneMat3x4& b : gpu) {
            CHECK(std::isfinite(b.row0[0]));
            CHECK(std::isfinite(b.row1[1]));
            CHECK(std::isfinite(b.row2[2]));
        }
        maxBones = (std::max)(maxBones, static_cast<uint32_t>(sk.bones.size()));
        ++evaluatedSkels;
    }

    // If loose folders had no .skel files, read the game's archives to exercise real 252-bone HD .skel assets.
    if (evaluatedSkels == 0u) {
        std::string error;
        if (const auto archives = ClientArchives::Open(dataRoot, {}, error)) {
            std::vector<std::string> archSkels;
            archives->Enumerate("*.skel", [&](std::string_view p, uint64_t size) {
                if (archSkels.size() < 4u && size >= (10u << 20)) {
                    archSkels.emplace_back(p);
                }
            });
            for (const std::string& p : archSkels) {
                if (!archives->Read(p, bytes)) continue;
                M2SkeletonData sk;
                if (!ParseM2Skel(bytes, sk, err) || sk.bones.empty()) continue;

                SkeletonEvalInput in;
                in.skeleton          = &sk;
                in.anim.timeMs       = 350u;
                in.anim.globalTimeMs = 350u;
                std::vector<Mat4>       mats(sk.bones.size());
                std::vector<BoneMat3x4> gpu(sk.bones.size());
                REQUIRE(EvaluateSkeleton(in, mats, gpu) == sk.bones.size());
                for (const BoneMat3x4& b : gpu) {
                    CHECK(std::isfinite(b.row0[0]));
                    CHECK(std::isfinite(b.row1[1]));
                    CHECK(std::isfinite(b.row2[2]));
                }
                maxBones = (std::max)(maxBones, static_cast<uint32_t>(sk.bones.size()));
                ++evaluatedSkels;
            }
        }
    }

    std::printf("[M2AnimationTest] Real-asset smoke: %u M2 + %u SKEL evaluated cleanly (maxBones=%u)\n",
                evaluatedModels, evaluatedSkels, maxBones);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    return RunGameDataTests(argc, argv);
}
