// The game's .bls files and the choice of IShaderLoad (Dx9Bls.hpp).

#include "wxl/vulkan/render/legacy/Dx9Bls.hpp"

#include <array>
#include <cstring>
#include <map>

namespace wxl::vulkan::render::legacy {

    namespace {
        constexpr uint32_t kBlsVersion = 0x10003;  // IShaderLoad 0x00684970

        uint32_t ReadWord(std::span<const uint8_t> bytes, size_t at) {
            uint32_t value;
            std::memcpy(&value, bytes.data() + at, 4);
            return value;
        }

        // ASCII lower case, '/' as '\': the archives' own folding (assets/Path.hpp).
        std::string Fold(std::string_view path) {
            std::string out(path);
            for (char& c : out) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
                if (c == '/') c = '\\';
            }
            return out;
        }

        // The profiles in IShaderLoad's order of trial (CGxDevice::s_vertexShaderTargetNames 0x00AD8834 and
        // s_pixelShaderTargetNames 0x00AD87FC, from the switch's vertex 3 and pixel 4 down).
        constexpr std::array<Dx9BlsProfile, 7> kProfiles = { {
            { "shaders\\vertex\\vs_3_0\\", "vs_3_0", false },
            { "shaders\\vertex\\vs_2_0\\", "vs_2_0", false },
            { "shaders\\vertex\\vs_1_1\\", "vs_1_1", false },
            { "shaders\\pixel\\ps_3_0\\", "ps_3_0", true },
            { "shaders\\pixel\\ps_2_0\\", "ps_2_0", true },
            { "shaders\\pixel\\ps_1_4\\", "ps_1_4", true },
            { "shaders\\pixel\\ps_1_1\\", "ps_1_1", true },
        } };
    }

    bool SplitBls(std::span<const uint8_t> bytes, std::vector<std::span<const uint8_t>>& programs) {
        programs.clear();

        if (bytes.size() < 12 || std::memcmp(bytes.data(), "HSXG", 4) != 0 || ReadWord(bytes, 4) != kBlsVersion) {
            return false;
        }

        size_t at = 12;

        while (at + 16 <= bytes.size()) {
            const uint32_t size = ReadWord(bytes, at + 12);
            at += 16;

            if (size > bytes.size() - at) {
                return false;
            }

            programs.push_back(bytes.subspan(at, size));
            at += (static_cast<size_t>(size) + 3) & ~static_cast<size_t>(3);
        }

        return at == bytes.size();
    }

    std::span<const Dx9BlsProfile> Dx9BlsProfiles() {
        return kProfiles;
    }

    Dx9BlsCensus FindGameBls(const Dx9BlsSource& source, const std::function<void(Dx9BlsFile&&)>& use) {
        Dx9BlsCensus census;

        if (!source.list || !source.read) {
            return census;
        }

        // (pixel, name) -> the path in each profile that has it.
        std::map<std::pair<bool, std::string>, std::array<std::string, kProfiles.size()>> names;

        for (size_t p = 0; p < kProfiles.size(); p++) {
            const std::string_view folder = kProfiles[p].folder;

            for (const std::string& path : source.list(folder)) {
                const std::string folded = Fold(path);

                if (folded.size() <= folder.size() || !folded.starts_with(folder) || !folded.ends_with(".bls")) {
                    continue;
                }

                names[{ kProfiles[p].pixel, folded.substr(folder.size()) }][p] = path;
            }
        }

        census.names = static_cast<uint32_t>(names.size());
        std::vector<std::span<const uint8_t>> programs;

        for (auto& [name, paths] : names) {
            for (size_t p = 0; p < kProfiles.size(); p++) {
                if (paths[p].empty()) {
                    continue;
                }

                Dx9BlsFile file;
                file.path = paths[p];

                if (!source.read(file.path, file.bytes)) {
                    census.unread++;
                    continue;
                }

                if (!SplitBls(file.bytes, programs)) {
                    census.invalid++;  // IShaderLoad tries the next profile
                    continue;
                }

                file.profile  = kProfiles[p].name;
                file.fallback = p != (kProfiles[p].pixel ? 3u : 0u);
                census.files++;
                census.fallbacks += file.fallback;
                census.byProfile[p]++;
                use(std::move(file));
                break;
            }
        }

        return census;
    }

} // namespace wxl::vulkan::render::legacy
