// The archive order of a data folder (ArchiveOrder.hpp).

#include "ArchiveOrder.hpp"

#include "GamePath.hpp"

#include <algorithm>
#include <array>

namespace wxl::vulkan::mpq::internal {

    namespace {

        constexpr std::array<std::string_view, 12> kKnownLocales = {
            "deDE", "enGB", "enUS", "esES", "frFR", "koKR", "zhCN", "zhTW", "enCN", "enTW", "esMX", "ruRU",
        };

        struct BaseArchive {
            std::string_view name;  ///< "{}" stands for the locale
            bool             inLocaleFolder;
            bool             required;
        };

        // The base archives, then the locale archives; a read searches them in this order.
        constexpr std::array<BaseArchive, 10> kBaseArchives = { {
            { "expansion.MPQ", false, false },
            { "lichking.MPQ", false, false },
            { "common.MPQ", false, true },
            { "common-2.MPQ", false, false },
            { "locale-{}.MPQ", true, true },
            { "speech-{}.MPQ", true, true },
            { "expansion-locale-{}.MPQ", true, false },
            { "lichking-locale-{}.MPQ", true, false },
            { "expansion-speech-{}.MPQ", true, false },
            { "lichking-speech-{}.MPQ", true, false },
        } };

        bool EqualsNoCase(std::string_view a, std::string_view b) noexcept {
            return a.size() == b.size() &&
                   std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return FoldPathChar(x) == FoldPathChar(y); });
        }

        const ListedFile* FindFile(std::span<const ListedFile> listing, std::string_view name) noexcept {
            for (const ListedFile& file : listing) {
                if (EqualsNoCase(file.name, name)) {
                    return &file;
                }
            }
            return nullptr;
        }

        std::string WithLocale(std::string_view pattern, std::string_view locale) {
            const size_t at = pattern.find("{}");
            if (at == std::string_view::npos) {
                return std::string(pattern);
            }
            std::string out(pattern.substr(0, at));
            out.append(locale);
            out.append(pattern.substr(at + 2));
            return out;
        }

        std::string InFolder(std::string_view folder, std::string_view name) {
            std::string out(folder);
            out += '\\';
            out.append(name);
            return out;
        }

        PlannedArchive Planned(const ListedFile& file, std::string_view folder, bool patch) {
            return { folder.empty() ? file.name : InFolder(folder, file.name), file.path, patch };
        }

        // The named patches, lowest priority first: ascending on the folded relative path.
        void AppendNamedPatches(std::span<const ListedFile> root, std::span<const ListedFile> localeFolder, std::string_view locale,
                                std::string_view localeFolderName, std::vector<PlannedArchive>& out) {
            struct Sorted {
                std::string    key;
                PlannedArchive archive;
            };
            std::vector<Sorted> sorted;
            const std::string   foldedLocale = FoldPath(locale);
            for (const ListedFile& file : root) {
                const std::string name = FoldPath(file.name);
                if (MatchPattern(name, "patch-*.mpq")) {
                    sorted.push_back({ name, Planned(file, {}, true) });
                }
            }
            const std::string localePattern = "patch-" + foldedLocale + "-*.mpq";
            for (const ListedFile& file : localeFolder) {
                const std::string name = FoldPath(file.name);
                if (MatchPattern(name, localePattern)) {
                    sorted.push_back({ InFolder(foldedLocale, name), Planned(file, localeFolderName, true) });
                }
            }
            std::sort(sorted.begin(), sorted.end(), [](const Sorted& a, const Sorted& b) { return a.key < b.key; });
            for (Sorted& patch : sorted) {
                out.push_back(std::move(patch.archive));
            }
        }

    } // namespace

    std::span<const std::string_view> KnownLocales() noexcept {
        return kKnownLocales;
    }

    std::string ChooseLocale(std::string_view requested, std::span<const std::string> available) {
        if (requested.empty()) {
            requested = "enUS";
        }
        auto isAvailable = [&](std::string_view locale) {
            return std::any_of(available.begin(), available.end(), [&](const std::string& item) { return EqualsNoCase(item, locale); });
        };
        size_t start = 0;
        for (size_t i = 0; i < kKnownLocales.size(); ++i) {
            if (EqualsNoCase(kKnownLocales[i], requested)) {
                if (isAvailable(requested)) {
                    return std::string(kKnownLocales[i]);
                }
                start = i;
                break;
            }
        }
        for (size_t step = 1; step <= kKnownLocales.size(); ++step) {
            const std::string_view candidate = kKnownLocales[(start + step) % kKnownLocales.size()];
            if (isAvailable(candidate)) {
                return std::string(candidate);
            }
        }
        return {};
    }

    bool PlanArchives(std::span<const ListedFile> root, std::span<const ListedFile> localeFolder, std::string_view locale,
                      std::string_view localeFolderName, std::vector<PlannedArchive>& out, std::string& error) {
        out.clear();
        for (const BaseArchive& base : kBaseArchives) {
            const std::string name = WithLocale(base.name, locale);
            const ListedFile* file = FindFile(base.inLocaleFolder ? localeFolder : root, name);
            if (!file) {
                if (base.required) {
                    error = "required archive " + (base.inLocaleFolder ? InFolder(locale, name) : name) + " is missing";
                    return false;
                }
                continue;
            }
            out.push_back(Planned(*file, base.inLocaleFolder ? localeFolderName : std::string_view{}, false));
        }
        if (const ListedFile* file = FindFile(localeFolder, WithLocale("patch-{}.MPQ", locale))) {
            out.push_back(Planned(*file, localeFolderName, true));
        }
        if (const ListedFile* file = FindFile(root, "patch.MPQ")) {
            out.push_back(Planned(*file, {}, true));
        }
        AppendNamedPatches(root, localeFolder, locale, localeFolderName, out);
        return true;
    }

    std::vector<size_t> SearchOrder(std::span<const PlannedArchive> archives) {
        std::vector<size_t> order;
        order.reserve(archives.size());
        for (size_t i = archives.size(); i-- > 0;) {
            if (archives[i].patch) order.push_back(i);
        }
        for (size_t i = 0; i < archives.size(); ++i) {
            if (!archives[i].patch) order.push_back(i);
        }
        return order;
    }

} // namespace wxl::vulkan::mpq::internal
