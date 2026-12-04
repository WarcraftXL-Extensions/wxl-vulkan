// The translated programs on disk (Dx9ShaderPack.hpp).

#include "wxl/vulkan/render/legacy/Dx9ShaderPack.hpp"

#include <windows.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <system_error>
#include "wxl/vulkan/render/legacy/Hash64.hpp"

namespace wxl::vulkan::render::legacy {

    namespace {
        constexpr char     kMagic[8] = { 'M', 'S', 'D', 'X', '9', 'P', 'A', 'K' };
        constexpr uint32_t kFormatVersion = 1;

        enum Flags : uint32_t {
            kIntRegisters = 1, kBoolRegisters = 2, kKills = 4, kWritesDepth = 8, kWritesPointSize = 16,
        };

        struct FileHeader {
            char     magic[8];
            uint32_t format;
            uint32_t translator;
            uint32_t entries;
            uint32_t reserved;
            uint64_t bodyHash;
            uint64_t bodyBytes;
        };
        static_assert(sizeof(FileHeader) == 40, "the pack's header, without padding");

        struct EntryHeader {
            uint64_t hash;
            uint32_t size;
            uint32_t variant;
            uint32_t stage;
            uint32_t inputs;
            uint32_t colorTargets;
            uint32_t samplers;
            uint32_t cubeSamplers;
            uint32_t volumeSamplers;
            uint32_t floatRows;
            uint32_t flags;
            uint32_t wordCount;
            uint32_t errorBytes;
            uint64_t contentHash;  ///< XXH64 of the words and the error, padding included
        };
        static_assert(sizeof(EntryHeader) == 64, "an entry's header, without padding");

        size_t Padded(size_t bytes) {
            return (bytes + 3) & ~static_cast<size_t>(3);
        }

        // The entries of a body: false at the first one cut short or whose hash differs (those before are kept).
        bool DecodeBody(const uint8_t* at, size_t bytes, uint32_t count, std::vector<Dx9PackEntry>& entries) {
            for (uint32_t i = 0; i < count; i++) {
                if (bytes < sizeof(EntryHeader)) {
                    return false;
                }

                EntryHeader h;
                std::memcpy(&h, at, sizeof(h));
                const size_t content = static_cast<size_t>(h.wordCount) * 4 + Padded(h.errorBytes);

                if (h.wordCount > (bytes >> 2) || content > bytes - sizeof(EntryHeader) || h.variant >= kDx9VariantCount ||
                        XxHash64(at + sizeof(EntryHeader), content) != h.contentHash) {
                    return false;
                }

                Dx9PackEntry entry;
                entry.key = { h.hash, h.size, static_cast<Dx9Variant>(h.variant) };
                Dx9Translation& t = entry.module.translation;
                t.stage = h.stage ? Dx9Stage::Pixel : Dx9Stage::Vertex;
                t.inputs = h.inputs;
                t.colorTargets = h.colorTargets;
                t.samplers = h.samplers;
                t.cubeSamplers = h.cubeSamplers;
                t.volumeSamplers = h.volumeSamplers;
                t.floatRows = h.floatRows;
                t.intRegisters = (h.flags & kIntRegisters) != 0;
                t.boolRegisters = (h.flags & kBoolRegisters) != 0;
                t.kills = (h.flags & kKills) != 0;
                t.writesDepth = (h.flags & kWritesDepth) != 0;
                t.writesPointSize = (h.flags & kWritesPointSize) != 0;
                t.spirv.resize(h.wordCount);
                std::memcpy(t.spirv.data(), at + sizeof(EntryHeader), static_cast<size_t>(h.wordCount) * 4);
                entry.module.error.assign(reinterpret_cast<const char*>(at + sizeof(EntryHeader) + static_cast<size_t>(h.wordCount) * 4), h.errorBytes);
                entries.push_back(std::move(entry));

                at += sizeof(EntryHeader) + content;
                bytes -= sizeof(EntryHeader) + content;
            }

            return bytes == 0;
        }

        // A pack's bytes into @p entries.
        Dx9PackRead DecodePack(const std::vector<uint8_t>& file, std::vector<Dx9PackEntry>& entries) {
            Dx9PackRead read;
            read.bytes = file.size();
            FileHeader header;

            if (file.size() < sizeof(header)) {
                read.state = Dx9PackState::Unreadable;
                return read;
            }

            std::memcpy(&header, file.data(), sizeof(header));

            if (std::memcmp(header.magic, kMagic, sizeof(kMagic)) != 0) {
                read.state = Dx9PackState::Unreadable;
                return read;
            }

            if (header.format != kFormatVersion || header.translator != kDx9TranslatorVersion) {
                read.state = Dx9PackState::OtherVersion;
                return read;
            }

            read.announced = header.entries;
            const uint8_t* body = file.data() + sizeof(header);
            const size_t bodyBytes = file.size() - sizeof(header);
            const bool whole = header.bodyBytes == bodyBytes && XxHash64(body, bodyBytes) == header.bodyHash;
            const size_t before = entries.size();
            const bool decoded = DecodeBody(body, bodyBytes, header.entries, entries);
            read.state = whole && decoded && entries.size() - before == header.entries ? Dx9PackState::Whole : Dx9PackState::Salvaged;
            return read;
        }

        bool ReadFile(const std::filesystem::path& path, std::vector<uint8_t>& bytes, bool& missing) {
            missing = false;
            std::error_code ec;

            if (!std::filesystem::exists(path, ec)) {
                missing = true;
                return false;
            }

            std::ifstream file(path, std::ios::binary | std::ios::ate);

            if (!file) {
                return false;
            }

            const std::streamoff length = file.tellg();

            if (length < 0) {
                return false;
            }

            bytes.resize(static_cast<size_t>(length));
            file.seekg(0);
            return length == 0 || static_cast<bool>(file.read(reinterpret_cast<char*>(bytes.data()), length));
        }

        // The bytes to @p path, flushed to the disk before the handle closes.
        bool WriteFlushed(const std::filesystem::path& path, const std::vector<uint8_t>& bytes, std::string& error) {
            HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);

            if (file == INVALID_HANDLE_VALUE) {
                error = "CreateFile " + std::to_string(GetLastError());
                return false;
            }

            size_t done = 0;
            bool ok = true;

            while (ok && done < bytes.size()) {
                const DWORD part = static_cast<DWORD>((std::min)(bytes.size() - done, size_t{ 64 } << 20));
                DWORD written = 0;
                ok = WriteFile(file, bytes.data() + done, part, &written, nullptr) && written == part;
                done += written;
            }

            if (!ok) {
                error = "WriteFile " + std::to_string(GetLastError());
            } else if (!FlushFileBuffers(file)) {
                error = "FlushFileBuffers " + std::to_string(GetLastError());
                ok = false;
            }

            CloseHandle(file);
            return ok;
        }
    }

    Dx9ModuleKey Dx9KeyOf(const uint8_t* bytecode, size_t size, Dx9Variant variant) {
        return { XxHash64(bytecode, size), static_cast<uint32_t>(size), variant };
    }

    const char* Dx9PackStateName(Dx9PackState state) {
        switch (state) {
            case Dx9PackState::Missing: return "no pack yet";
            case Dx9PackState::Whole: return "whole";
            case Dx9PackState::Salvaged: return "damaged or cut short, the good entries kept";
            case Dx9PackState::OtherVersion: return "another translator's, ignored";
            case Dx9PackState::Unreadable: return "unreadable, ignored";
        }
        return "?";
    }

    std::filesystem::path Dx9PackFile(const std::filesystem::path& folder) {
        return folder / "shaders.pack";
    }

    Dx9PackRead ReadDx9Pack(const std::filesystem::path& path, std::vector<Dx9PackEntry>& entries) {
        std::vector<uint8_t> bytes;
        bool missing = false;

        if (!ReadFile(path, bytes, missing)) {
            Dx9PackRead read;
            read.state = missing ? Dx9PackState::Missing : Dx9PackState::Unreadable;
            return read;
        }

        return DecodePack(bytes, entries);
    }

    std::vector<uint8_t> EncodeDx9Pack(const std::vector<const Dx9PackEntry*>& entries) {
        size_t total = sizeof(FileHeader);

        for (const Dx9PackEntry* entry : entries) {
            total += sizeof(EntryHeader) + entry->module.translation.spirv.size() * 4 + Padded(entry->module.error.size());
        }

        std::vector<uint8_t> bytes(total, 0);
        uint8_t* at = bytes.data() + sizeof(FileHeader);

        for (const Dx9PackEntry* entry : entries) {
            const Dx9Translation& t = entry->module.translation;
            const std::string& error = entry->module.error;
            EntryHeader h = {};
            h.hash = entry->key.hash;
            h.size = entry->key.size;
            h.variant = static_cast<uint32_t>(entry->key.variant);
            h.stage = t.stage == Dx9Stage::Pixel ? 1 : 0;
            h.inputs = t.inputs;
            h.colorTargets = t.colorTargets;
            h.samplers = t.samplers;
            h.cubeSamplers = t.cubeSamplers;
            h.volumeSamplers = t.volumeSamplers;
            h.floatRows = t.floatRows;
            h.flags = (t.intRegisters ? kIntRegisters : 0) | (t.boolRegisters ? kBoolRegisters : 0) | (t.kills ? kKills : 0) |
                      (t.writesDepth ? kWritesDepth : 0) | (t.writesPointSize ? kWritesPointSize : 0);
            h.wordCount = static_cast<uint32_t>(t.spirv.size());
            h.errorBytes = static_cast<uint32_t>(error.size());
            uint8_t* content = at + sizeof(EntryHeader);
            std::memcpy(content, t.spirv.data(), t.spirv.size() * 4);
            std::memcpy(content + t.spirv.size() * 4, error.data(), error.size());
            const size_t contentBytes = t.spirv.size() * 4 + Padded(error.size());
            h.contentHash = XxHash64(content, contentBytes);
            std::memcpy(at, &h, sizeof(h));
            at += sizeof(EntryHeader) + contentBytes;
        }

        FileHeader header = {};
        std::memcpy(header.magic, kMagic, sizeof(kMagic));
        header.format = kFormatVersion;
        header.translator = kDx9TranslatorVersion;
        header.entries = static_cast<uint32_t>(entries.size());
        header.bodyBytes = total - sizeof(FileHeader);
        header.bodyHash = XxHash64(bytes.data() + sizeof(FileHeader), header.bodyBytes);
        std::memcpy(bytes.data(), &header, sizeof(header));
        return bytes;
    }

    bool WriteDx9Pack(const std::filesystem::path& path, const std::vector<const Dx9PackEntry*>& entries, std::string& error) {
        const std::vector<uint8_t> bytes = EncodeDx9Pack(entries);
        // A name of this process's own beside the pack: two engines (the game's, a bench's) never share one.
        std::filesystem::path temporary = path;
        temporary += "." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(GetCurrentThreadId()) + ".tmp";
        auto drop = [&] {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
        };

        if (!WriteFlushed(temporary, bytes, error)) {
            drop();
            return false;
        }

        // The check: the file as the disk gives it back, decoded entry by entry.
        std::vector<uint8_t> back;
        std::vector<Dx9PackEntry> decoded;
        bool missing = false;

        if (!ReadFile(temporary, back, missing) || back != bytes || DecodePack(back, decoded).state != Dx9PackState::Whole ||
                decoded.size() != entries.size()) {
            error = "the file read back differs from what was written";
            drop();
            return false;
        }

        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            error = "MoveFileEx " + std::to_string(GetLastError());
            drop();
            return false;
        }

        return true;
    }

} // namespace wxl::vulkan::render::legacy
