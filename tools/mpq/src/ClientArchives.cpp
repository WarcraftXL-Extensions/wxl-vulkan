// The client's archives through StormLib (ClientArchives.hpp). StormLib calls used: SFileOpenArchive, SFileCloseArchive,
// SFileOpenFileEx, SFileGetFileSize, SFileGetFileInfo (a file's flags), SFileReadFile, SFileCloseFile and
// SErrGetLastError. Nothing of StormLib leaves this file.
//
// A StormLib handle is not made for several threads at once (opening a file may write into the archive's tables), so
// every call holds one lock. The archives are opened without StormLib's own name list: Enumerate reads each archive's
// "(listfile)" itself and looks up only the names that match.

#include "wxl/vulkan/mpq/ClientArchives.hpp"

#include "ArchiveOrder.hpp"
#include "GamePath.hpp"

#include <StormLib.h>

#include <mutex>
#include <unordered_set>
#include <utility>

namespace wxl::vulkan::mpq {

    namespace {

        constexpr DWORD kOpenFlags = MPQ_OPEN_READ_ONLY | MPQ_OPEN_NO_LISTFILE | MPQ_OPEN_NO_ATTRIBUTES;

        /// The largest file read: an archive is a file anyone can edit, and its tables may announce up to 4 GiB.
        constexpr DWORD kMaxFileBytes = DWORD{ 256 } << 20;

        /// The name list of an archive is read whole only up to this size.
        constexpr DWORD kMaxListBytes = DWORD{ 64 } << 20;

        /// The ASCII spelling of a disk name; another character reads as '?'.
        std::string AsciiName(const std::filesystem::path& path) {
            std::string out;
            for (const wchar_t c : path.filename().wstring()) {
                out += c > 0 && c < 128 ? static_cast<char>(c) : '?';
            }
            return out;
        }

        /// The files of @p folder; false when it cannot be listed.
        bool ListFiles(const std::filesystem::path& folder, std::vector<internal::ListedFile>& files) {
            std::error_code ec;
            std::filesystem::directory_iterator it(folder, ec);
            if (ec) return false;
            for (; it != std::filesystem::directory_iterator(); it.increment(ec)) {
                if (ec) return false;
                if (it->is_regular_file(ec)) files.push_back({ AsciiName(it->path()), it->path() });
            }
            return true;
        }

        /// What a lookup in one archive found.
        enum class Found { Absent, Deleted, File };

        /// Opens @p path in @p archive; @p file is open only when the result is Found::File.
        Found OpenFile(HANDLE archive, const std::string& path, HANDLE& file) {
            if (!SFileOpenFileEx(archive, path.c_str(), SFILE_OPEN_FROM_MPQ, &file)) return Found::Absent;
            DWORD flags = 0;
            if (SFileGetFileInfo(file, SFileInfoFlags, &flags, sizeof(flags), nullptr) && (flags & MPQ_FILE_DELETE_MARKER) != 0) {
                SFileCloseFile(file);
                return Found::Deleted;
            }
            return Found::File;
        }

        /// The whole of an open file; false when it is too large or its read fails.
        bool ReadWhole(HANDLE file, DWORD maxBytes, std::vector<uint8_t>& bytes) {
            DWORD       high = 0;
            const DWORD size = SFileGetFileSize(file, &high);
            if (size == SFILE_INVALID_SIZE || high != 0 || size > maxBytes) return false;
            bytes.resize(size);
            DWORD read = 0;
            return size == 0 || (SFileReadFile(file, bytes.data(), size, &read, nullptr) && read == size);
        }

        /// The names of an archive's "(listfile)": one per line, or separated by ';'.
        std::vector<std::string> ListedNames(HANDLE archive) {
            std::vector<std::string> names;
            HANDLE                   file = nullptr;
            if (!SFileOpenFileEx(archive, "(listfile)", SFILE_OPEN_FROM_MPQ, &file)) return names;
            std::vector<uint8_t> list;
            const bool           ok = ReadWhole(file, kMaxListBytes, list);
            SFileCloseFile(file);
            if (!ok) return names;
            std::string name;
            for (const uint8_t byte : list) {
                if (byte == '\r' || byte == '\n' || byte == ';' || byte == 0) {
                    if (!name.empty()) names.push_back(std::move(name));
                    name.clear();
                } else {
                    name += static_cast<char>(byte);
                }
            }
            if (!name.empty()) names.push_back(std::move(name));
            return names;
        }

    } // namespace

    struct ClientArchives::State {
        std::string              locale;
        std::vector<std::string> archives;     ///< relative paths, in opening order
        std::vector<HANDLE>      handles;      ///< in opening order
        std::vector<size_t>      searchOrder;  ///< indices into handles, the first searched first
        mutable std::mutex       lock;

        ~State() {
            for (HANDLE handle : handles) SFileCloseArchive(handle);
        }
    };

    std::unique_ptr<ClientArchives> ClientArchives::Open(const std::filesystem::path& dataFolder, std::string_view locale,
                                                         std::string& error) {
        std::vector<internal::ListedFile> root;
        if (!ListFiles(dataFolder, root)) {
            error = "the data folder cannot be listed";
            return nullptr;
        }

        // The locales whose folder holds its locale archive.
        std::vector<std::string>           available;
        std::vector<std::filesystem::path> localeFolders;
        std::error_code                    ec;
        for (std::filesystem::directory_iterator it(dataFolder, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            const std::string name = AsciiName(it->path());
            for (const std::string_view known : internal::KnownLocales()) {
                if (internal::FoldPath(name) == internal::FoldPath(known) &&
                    std::filesystem::is_regular_file(it->path() / ("locale-" + std::string(known) + ".MPQ"), ec)) {
                    available.push_back(name);
                    localeFolders.push_back(it->path());
                }
            }
        }
        const std::string chosen = internal::ChooseLocale(locale, available);
        if (chosen.empty()) {
            error = "no locale archive found (requested " + std::string(locale.empty() ? "enUS" : locale) + ")";
            return nullptr;
        }
        size_t folderIndex = 0;
        while (internal::FoldPath(available[folderIndex]) != internal::FoldPath(chosen)) ++folderIndex;
        std::vector<internal::ListedFile> localeFiles;
        ListFiles(localeFolders[folderIndex], localeFiles);

        std::vector<internal::PlannedArchive> plan;
        if (!internal::PlanArchives(root, localeFiles, chosen, available[folderIndex], plan, error)) return nullptr;

        auto state    = std::make_unique<State>();
        state->locale = chosen;
        for (const internal::PlannedArchive& archive : plan) {
            HANDLE handle = nullptr;
            if (!SFileOpenArchive(archive.path.c_str(), 0, kOpenFlags, &handle)) {
                error = archive.relativePath + " does not open (StormLib error " + std::to_string(SErrGetLastError()) + ")";
                return nullptr;
            }
            state->handles.push_back(handle);
            state->archives.push_back(archive.relativePath);
        }
        state->searchOrder = internal::SearchOrder(plan);
        return std::unique_ptr<ClientArchives>(new ClientArchives(std::move(state)));
    }

    ClientArchives::ClientArchives(std::unique_ptr<State> state) noexcept : m_state(std::move(state)) {}

    ClientArchives::~ClientArchives() = default;

    const std::string& ClientArchives::Locale() const noexcept {
        return m_state->locale;
    }

    const std::vector<std::string>& ClientArchives::Archives() const noexcept {
        return m_state->archives;
    }

    bool ClientArchives::Read(std::string_view path, std::vector<uint8_t>& bytes) const {
        const std::string           name = internal::FoldPath(path);
        std::lock_guard<std::mutex> guard(m_state->lock);
        for (const size_t index : m_state->searchOrder) {
            HANDLE      file  = nullptr;
            const Found found = OpenFile(m_state->handles[index], name, file);
            if (found == Found::Absent) continue;
            if (found == Found::Deleted) return false;
            const bool ok = ReadWhole(file, kMaxFileBytes, bytes);
            SFileCloseFile(file);
            return ok;
        }
        return false;
    }

    void ClientArchives::Enumerate(std::string_view pattern,
                                   const std::function<void(std::string_view path, uint64_t size)>& visit) const {
        std::vector<std::pair<std::string, uint64_t>> found;  // visited once the lock is released: a visit may read
        {
            std::unordered_set<std::string> seen;  // found in an archive searched before, deleted or not
            std::lock_guard<std::mutex>     guard(m_state->lock);
            for (const size_t index : m_state->searchOrder) {
                HANDLE archive = m_state->handles[index];
                for (const std::string& listed : ListedNames(archive)) {
                    std::string name = internal::FoldPath(listed);
                    if (!internal::MatchPattern(name, pattern) || seen.contains(name)) continue;
                    HANDLE      file   = nullptr;
                    const Found lookup = OpenFile(archive, name, file);
                    if (lookup == Found::Absent) continue;  // a name the list holds but the archive does not
                    if (lookup == Found::File) {
                        DWORD       high = 0;
                        const DWORD size = SFileGetFileSize(file, &high);
                        SFileCloseFile(file);
                        if (size != SFILE_INVALID_SIZE) found.emplace_back(name, (uint64_t{ high } << 32) | size);
                    }
                    seen.insert(std::move(name));
                }
            }
        }
        for (const auto& [path, size] : found) visit(path, size);
    }

} // namespace wxl::vulkan::mpq
