// The files a native pass reads (NativeFiles.hpp): KTX2 and DDS parsed into their levels.
//
// Sources: KTX 2.0 (Khronos, "KTX File Format Specification" 2.0: identifier, the header of 17 words from vkFormat to
// sgdByteLength, then the level index of levelCount { byteOffset, byteLength, uncompressedByteLength } u64);
// DDS (Microsoft, "DDS_HEADER" 124 bytes after "DDS ", DDS_PIXELFORMAT at 72, "DDS_HEADER_DXT10" 20 bytes).

#include "wxl/vulkan/render/native/NativeFiles.hpp"

#include <cstring>
#include <format>

namespace wxl::vulkan::render::native {

    namespace {
        template <class T>
        T Get(std::span<const uint8_t> b, size_t at) {
            T v{};
            std::memcpy(&v, b.data() + at, sizeof v);
            return v;
        }

        constexpr uint32_t FourCc(char a, char b, char c, char d) {
            return static_cast<uint32_t>(static_cast<uint8_t>(a)) | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
        }

        bool Known(uint32_t format) { return FileFormatBytes(format) != 0; }

        /// The levels' sizes and what they hold together; false when a size is out of the limits.
        bool Shape(FileImage& out, uint32_t levels, std::string& why) {
            if (out.width < 1 || out.height < 1 || out.depth < 1) {
                why = "an empty size";
                return false;
            }
            const bool three = out.depth > 1;
            const uint32_t side = three ? kMaxSide3d : kMaxSide2d;
            if (out.width > side || out.height > side || out.depth > kMaxSide3d) {
                why = std::format("{}x{}x{} past the limits ({} a side {})", out.width, out.height, out.depth, side, three ? "in 3D" : "in 2D");
                return false;
            }
            if (three && FileFormatBlock(out.format)) {
                why = "a block-compressed 3D image";
                return false;
            }
            if (levels < 1 || levels > kMaxLevels) {
                why = std::format("{} levels (1 to {})", levels, kMaxLevels);
                return false;
            }
            uint32_t largest = out.width > out.height ? out.width : out.height;
            if (out.depth > largest) largest = out.depth;
            uint32_t possible = 1;
            while ((largest >> possible) > 0) ++possible;
            if (levels > possible) {
                why = std::format("{} levels for a {}x{}x{} image (at most {})", levels, out.width, out.height, out.depth, possible);
                return false;
            }
            out.levels.resize(levels);
            out.texelBytes = 0;
            for (uint32_t l = 0; l < levels; ++l) {
                FileLevel& level = out.levels[l];
                level.width  = (out.width >> l) ? (out.width >> l) : 1;
                level.height = (out.height >> l) ? (out.height >> l) : 1;
                level.depth  = (out.depth >> l) ? (out.depth >> l) : 1;
                level.bytes  = LevelBytes(out.format, level.width, level.height, level.depth);
                out.texelBytes += level.bytes;
            }
            return true;
        }

        bool ParseKtx2(std::span<const uint8_t> b, FileImage& out, std::string& why) {
            out.container = "KTX2";
            if (b.size() < 80) {
                why = "a KTX2 file shorter than its header";
                return false;
            }
            const uint32_t vkFormat = Get<uint32_t>(b, 12), typeSize = Get<uint32_t>(b, 16);
            const uint32_t w = Get<uint32_t>(b, 20), h = Get<uint32_t>(b, 24), d = Get<uint32_t>(b, 28);
            const uint32_t layers = Get<uint32_t>(b, 32), faces = Get<uint32_t>(b, 36), levels = Get<uint32_t>(b, 40);
            const uint32_t scheme = Get<uint32_t>(b, 44);
            if (!Known(vkFormat)) {
                why = std::format("KTX2 vkFormat {} not one the passes read", vkFormat);
                return false;
            }
            const uint32_t wantTypeSize = FileFormatBlock(vkFormat) ? 1u : (vkFormat == kFileR8 || vkFormat == kFileRg8 || vkFormat == kFileRgba8) ? 1u
                                          : (vkFormat == kFileR16f || vkFormat == kFileRg16f || vkFormat == kFileRgba16f)                    ? 2u
                                                                                                                                             : 4u;
            if (typeSize != wantTypeSize) {
                why = std::format("KTX2 typeSize {} for {} (it is {})", typeSize, FileFormatName(vkFormat), wantTypeSize);
                return false;
            }
            if (scheme != 0) {
                why = std::format("KTX2 supercompression {} (none is read)", scheme);
                return false;
            }
            if (layers > 1 || faces != 1) {
                why = std::format("KTX2 with {} layers and {} faces (one of each is read)", layers, faces);
                return false;
            }
            if (levels == 0) {
                why = "KTX2 levelCount 0 (mips to make: they are not made, the file gives them)";
                return false;
            }
            if (h == 0) {
                why = "a 1D KTX2 (pixelHeight 0)";
                return false;
            }
            out.format = vkFormat;
            out.width  = w;
            out.height = h;
            out.depth  = d ? d : 1;
            if (!Shape(out, levels, why)) return false;
            const size_t index = 80;
            if (b.size() < index + 24ull * levels) {
                why = "a KTX2 file shorter than its level index";
                return false;
            }
            for (uint32_t l = 0; l < levels; ++l) {
                const uint64_t at = Get<uint64_t>(b, index + 24ull * l), length = Get<uint64_t>(b, index + 24ull * l + 8),
                               plain = Get<uint64_t>(b, index + 24ull * l + 16);
                FileLevel& level = out.levels[l];
                if (length != level.bytes || plain != level.bytes) {
                    why = std::format("KTX2 level {} of {} bytes ({} uncompressed) for {}x{}x{} {} ({} bytes)", l, length, plain, level.width,
                                      level.height, level.depth, FileFormatName(vkFormat), level.bytes);
                    return false;
                }
                if (at > b.size() || b.size() - at < length) {
                    why = std::format("KTX2 level {} past the file's end", l);
                    return false;
                }
                level.offset = at;
            }
            return true;
        }

        uint32_t DxgiFormat(uint32_t dxgi) {
            switch (dxgi) {
            case 61: return kFileR8;
            case 49: return kFileRg8;
            case 28: return kFileRgba8;
            case 54: return kFileR16f;
            case 34: return kFileRg16f;
            case 10: return kFileRgba16f;
            case 41: return kFileR32f;
            case 16: return kFileRg32f;
            case 2: return kFileRgba32f;
            case 80: return kFileBc4;
            case 83: return kFileBc5;
            default: return 0;
            }
        }

        bool ParseDds(std::span<const uint8_t> b, FileImage& out, std::string& why) {
            out.container = "DDS";
            if (b.size() < 128 || Get<uint32_t>(b, 4) != 124) {
                why = "a DDS file shorter than its header (or a header not of 124 bytes)";
                return false;
            }
            constexpr uint32_t kDepthFlag = 0x800000u, kVolumeCaps = 0x200000u, kFourCcFlag = 0x4u;
            const uint32_t flags = Get<uint32_t>(b, 8), h = Get<uint32_t>(b, 12), w = Get<uint32_t>(b, 16), d = Get<uint32_t>(b, 24);
            const uint32_t mips = Get<uint32_t>(b, 28), pfFlags = Get<uint32_t>(b, 80), fourCc = Get<uint32_t>(b, 84), caps2 = Get<uint32_t>(b, 112);
            if (!(pfFlags & kFourCcFlag)) {
                why = "a DDS of bit masks (no FourCC): give a DX10 header or a FourCC format";
                return false;
            }
            size_t   data   = 128;
            bool     volume = (flags & kDepthFlag) && (caps2 & kVolumeCaps) && d > 1;
            uint32_t format = 0;
            if (fourCc == FourCc('D', 'X', '1', '0')) {
                if (b.size() < 148) {
                    why = "a DDS file shorter than its DX10 header";
                    return false;
                }
                const uint32_t dxgi = Get<uint32_t>(b, 128), dimension = Get<uint32_t>(b, 132), arraySize = Get<uint32_t>(b, 140);
                format = DxgiFormat(dxgi);
                if (!format) {
                    why = std::format("DDS DXGI format {} not one the passes read", dxgi);
                    return false;
                }
                if (dimension != 3 && dimension != 4) {
                    why = std::format("DDS dimension {} (3: 2D, 4: 3D)", dimension);
                    return false;
                }
                if (arraySize > 1) {
                    why = "a DDS array";
                    return false;
                }
                volume = dimension == 4 && d > 1;
                data   = 148;
            } else {
                switch (fourCc) {
                case 111: format = kFileR16f; break;
                case 112: format = kFileRg16f; break;
                case 113: format = kFileRgba16f; break;
                case 114: format = kFileR32f; break;
                case 115: format = kFileRg32f; break;
                case 116: format = kFileRgba32f; break;
                case FourCc('A', 'T', 'I', '1'):
                case FourCc('B', 'C', '4', 'U'): format = kFileBc4; break;
                case FourCc('A', 'T', 'I', '2'):
                case FourCc('B', 'C', '5', 'U'): format = kFileBc5; break;
                default:
                    why = std::format("DDS FourCC 0x{:08X} not one the passes read", fourCc);
                    return false;
                }
            }
            out.format = format;
            out.width  = w;
            out.height = h;
            out.depth  = volume ? d : 1;
            if (!Shape(out, mips ? mips : 1, why)) return false;
            uint64_t at = data;
            for (FileLevel& level : out.levels) {
                if (at > b.size() || b.size() - at < level.bytes) {
                    why = std::format("DDS levels past the file's end ({} bytes of texels from byte {}, the file has {})", out.texelBytes, data, b.size());
                    return false;
                }
                level.offset = at;
                at += level.bytes;
            }
            return true;
        }
    }

    const char* FileFormatName(uint32_t format) {
        switch (format) {
        case kFileR8: return "R8";
        case kFileRg8: return "RG8";
        case kFileRgba8: return "RGBA8";
        case kFileR16f: return "R16F";
        case kFileRg16f: return "RG16F";
        case kFileRgba16f: return "RGBA16F";
        case kFileR32f: return "R32F";
        case kFileRg32f: return "RG32F";
        case kFileRgba32f: return "RGBA32F";
        case kFileBc4: return "BC4";
        case kFileBc5: return "BC5";
        default: return "?";
        }
    }

    uint32_t FileFormatBytes(uint32_t format) {
        switch (format) {
        case kFileR8: return 1;
        case kFileRg8: return 2;
        case kFileRgba8: return 4;
        case kFileR16f: return 2;
        case kFileRg16f: return 4;
        case kFileRgba16f: return 8;
        case kFileR32f: return 4;
        case kFileRg32f: return 8;
        case kFileRgba32f: return 16;
        case kFileBc4: return 8;
        case kFileBc5: return 16;
        default: return 0;
        }
    }

    bool FileFormatBlock(uint32_t format) { return format == kFileBc4 || format == kFileBc5; }

    uint64_t LevelBytes(uint32_t format, uint32_t width, uint32_t height, uint32_t depth) {
        if (FileFormatBlock(format))
            return static_cast<uint64_t>((width + 3) / 4) * ((height + 3) / 4) * FileFormatBytes(format);
        return static_cast<uint64_t>(width) * height * depth * FileFormatBytes(format);
    }

    bool ParseImageFile(std::span<const uint8_t> bytes, FileImage& out, std::string& why) {
        out = {};
        if (bytes.size() > kMaxFileBytes) {
            why = std::format("a file of {} bytes (at most {} MiB)", bytes.size(), kMaxFileBytes >> 20);
            return false;
        }
        static constexpr uint8_t kKtx2[12] = { 0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n' };
        if (bytes.size() >= 12 && std::memcmp(bytes.data(), kKtx2, 12) == 0) return ParseKtx2(bytes, out, why);
        if (bytes.size() >= 4 && std::memcmp(bytes.data(), "DDS ", 4) == 0) return ParseDds(bytes, out, why);
        why = "neither a KTX2 nor a DDS file";
        return false;
    }

} // namespace wxl::vulkan::render::native
