// The translated programs on disk: one file, <cache>\VulkanShaders\shaders.pack, that
// holds every SPIR-V module the DX9 translator made, so that a program is translated once, ever.
//
// Key of a module: the XXH64 of the Direct3D 9 bytecode, the bytecode's size, the variant (Dx9Variant) and the
// translator's version (kDx9TranslatorVersion, in the file's name and header: a new translator starts an empty
// pack and the old file is removed).
//
// Layout, little-endian:
//
//   header   magic "MSDX9PAK", format version, translator version, entry count, XXH64 of the body, body bytes
//   body     entries one after the other, each:
//              entry header: key, size, variant, what the translation reports (stage, inputs, targets,
//              samplers, rows, flags), word count, error bytes, XXH64 of its own words and error
//              words: the SPIR-V module (none when the translator refused the program)
//              error: the translator's reason, padded to 4 bytes
//
// Robustness:
//   - written whole to a temporary file of the same folder, flushed, read back and checked entry by entry,
//     then renamed over the pack (MoveFileEx, write-through): a crash or a full disk leaves the old pack, never
//     half of a new one;
//   - read: a pack whose body hash matches is taken whole; otherwise (cut short, a byte changed) each entry is
//     checked by its own hash and the good ones before the first broken one are kept ("salvaged"): the rest are
//     translated again and the pack is rewritten at the next save.

#ifndef WXL_VULKAN_RENDER_LEGACY_DX9SHADERPACK_HPP
#define WXL_VULKAN_RENDER_LEGACY_DX9SHADERPACK_HPP

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"

namespace wxl::vulkan::render::legacy {

    /// How a program is translated (Dx9TranslateOptions), as a word of the key.
    enum class Dx9Variant : uint32_t {
        Default     = 0,  ///< as Direct3D 9 runs it: a pixel program writing oC0 carries the alpha test
        NoAlphaTest = 1,  ///< a pixel program writing oC0 without the alpha test
    };
    constexpr uint32_t kDx9VariantCount = 2;

    /// The key of one module.
    struct Dx9ModuleKey {
        uint64_t   hash = 0;  ///< XXH64 of the bytecode
        uint32_t   size = 0;  ///< the bytecode's bytes
        Dx9Variant variant = Dx9Variant::Default;

        bool operator==(const Dx9ModuleKey&) const = default;
    };

    /// The key of @p bytecode in @p variant.
    Dx9ModuleKey Dx9KeyOf(const uint8_t* bytecode, size_t size, Dx9Variant variant);

    /// A translated program: its module, or the reason the translator gave (spirv empty then).
    struct Dx9Module {
        Dx9Translation translation;
        std::string    error;

        bool Valid() const { return !translation.spirv.empty(); }
    };

    struct Dx9PackEntry {
        Dx9ModuleKey key;
        Dx9Module    module;
    };

    /// What reading a pack found.
    enum class Dx9PackState : uint8_t {
        Missing,       ///< no file
        Whole,         ///< read, every entry checked
        Salvaged,      ///< damaged or cut short: the entries before the first broken one kept
        OtherVersion,  ///< another translator's or format's file: nothing kept
        Unreadable,    ///< not a pack, or the disk refused
    };
    const char* Dx9PackStateName(Dx9PackState state);

    struct Dx9PackRead {
        Dx9PackState state = Dx9PackState::Missing;
        uint32_t     announced = 0;  ///< entries the header announces
        uint64_t     bytes = 0;      ///< the file's size
    };

    /// The pack's file under @p folder for the current translator.
    std::filesystem::path Dx9PackFile(const std::filesystem::path& folder);

    /// Reads @p path into @p entries (appended).
    Dx9PackRead ReadDx9Pack(const std::filesystem::path& path, std::vector<Dx9PackEntry>& entries);

    /// The bytes of a pack holding @p entries, in their order.
    std::vector<uint8_t> EncodeDx9Pack(const std::vector<const Dx9PackEntry*>& entries);

    /// Writes @p entries to @p path atomically and checked (see the file's head). False with @p error when the
    /// disk refused or the file read back differs: the old pack is then left as it was.
    bool WriteDx9Pack(const std::filesystem::path& path, const std::vector<const Dx9PackEntry*>& entries, std::string& error);

} // namespace wxl::vulkan::render::legacy

#endif
