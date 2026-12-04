// Which archives of a 3.3.5a data folder are opened, in what order, and which one a read searches first. Pure: it
// works on folder listings.
//
// The order is the client's, three tiers from the lowest priority up:
//   - the base archives, then the locale archives, in a fixed table (a required one missing stops the plan); inside
//     this tier the table's first archive is searched first;
//   - the two general patches, "<locale>\patch-<locale>.MPQ" then "patch.MPQ";
//   - the named patches, "patch-*.MPQ" and "<locale>\patch-<locale>-*.MPQ", sorted together on their folded relative
//     path, the greatest last. A later patch is searched before an earlier one.
// A folder named like an archive is not an archive here: it is left out.

#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::mpq::internal {

    /// A file of a folder listing: its name as the disk spells it (ASCII; another character reads as '?') and its path.
    struct ListedFile {
        std::string           name;
        std::filesystem::path path;
    };

    struct PlannedArchive {
        std::string           relativePath;  ///< from the data folder: "patch-3.MPQ", "frFR\locale-frFR.MPQ"
        std::filesystem::path path;
        bool                  patch = false;
    };

    /// The locales a 3.3.5a client knows, in the order of the fallback.
    std::span<const std::string_view> KnownLocales() noexcept;

    /// @p requested ("" is "enUS") when @p available holds it, else the next available one after it in KnownLocales(),
    /// wrapping around; empty when none is available. The result is spelled as KnownLocales() spells it.
    std::string ChooseLocale(std::string_view requested, std::span<const std::string> available);

    /// The archives to open, in opening order (lowest priority first), from the files of the data folder (@p root) and
    /// of its locale folder (@p localeFolder, named @p localeFolderName on disk). False, with @p error set, when a
    /// required archive is missing.
    bool PlanArchives(std::span<const ListedFile> root, std::span<const ListedFile> localeFolder, std::string_view locale,
                      std::string_view localeFolderName, std::vector<PlannedArchive>& out, std::string& error);

    /// The indices of @p archives in the order a read searches them: the patches from the last opened, then the base
    /// archives in their table's order.
    std::vector<size_t> SearchOrder(std::span<const PlannedArchive> archives);

} // namespace wxl::vulkan::mpq::internal
