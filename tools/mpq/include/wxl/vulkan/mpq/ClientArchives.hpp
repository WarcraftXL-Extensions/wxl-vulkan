// The 3.3.5a client's archives, read only, for the offline tools and the tests (never the plugin, which reads the game's
// files through the host's files service). A data folder's MPQ archives are opened with StormLib in the client's order:
// the base archives, the locale archives, then the patches; a path is read from the last archive of that order that
// holds it, and a deletion marker in a patch hides the archives below it.
//
// Paths are game paths ("Shaders\Pixel\ps_3_0\Desert.bls"): case and separator style do not matter. Every method may
// be called from any thread: the archives are read one call at a time.

#ifndef WXL_VULKAN_MPQ_CLIENTARCHIVES_HPP
#define WXL_VULKAN_MPQ_CLIENTARCHIVES_HPP

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::mpq {

    class ClientArchives {
    public:
        /// Opens the archives of @p dataFolder (the client's Data folder) for @p locale ("frFR"; empty means "enUS").
        /// A locale without its archives gives way to the next known locale that has them. Null, with @p error set, when
        /// the folder or a required archive (common.MPQ, the locale and speech archives) is missing, or when an archive
        /// does not open.
        static std::unique_ptr<ClientArchives> Open(const std::filesystem::path& dataFolder, std::string_view locale,
                                                    std::string& error);

        ~ClientArchives();
        ClientArchives(const ClientArchives&)            = delete;
        ClientArchives& operator=(const ClientArchives&) = delete;

        /// The locale opened, after the fallback if any.
        const std::string& Locale() const noexcept;

        /// The archives opened, relative to the data folder ("frFR\locale-frFR.MPQ"), in the order they were opened.
        const std::vector<std::string>& Archives() const noexcept;

        /// The whole file @p path into @p bytes; false when no archive holds it, a patch deletes it, it is larger than
        /// 256 MiB, or its read fails.
        bool Read(std::string_view path, std::vector<uint8_t>& bytes) const;

        /// Calls @p visit(path, size) once for every file the archives' name lists hold that matches @p pattern ('*' any
        /// run of characters, '?' one character, case and separator style folded), with the path in lower case and
        /// backslashes, and the size of the copy Read returns. A file a patch deletes is left out. The order is
        /// unspecified.
        void Enumerate(std::string_view pattern, const std::function<void(std::string_view path, uint64_t size)>& visit) const;

    private:
        struct State;
        explicit ClientArchives(std::unique_ptr<State> state) noexcept;

        std::unique_ptr<State> m_state;
    };

} // namespace wxl::vulkan::mpq

#endif
