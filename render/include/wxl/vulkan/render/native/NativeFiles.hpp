// The files a native pass reads (wxl.gxnative version 3, kNativeInputFile): an image the engine reads itself
// (KTX2, or DDS), parsed here into what the upload needs. Pure: no Vulkan call, no file access (the caller reads the
// bytes through the registry, NativeShaders.hpp Registry::ReadData), so that the tests parse what they write.
//
// The format (fixed for mist-bake):
//   KTX2 (Khronos KTX 2.0): no supercompression, one layer (layerCount 0), one face, levelCount >= 1 (0, "generate the
//   mips", is refused), pixelWidth and pixelHeight >= 1, pixelDepth 0 (2D) or more (3D; 1 is 2D); vkFormat one of
//   kFormats; each level's byteLength and uncompressedByteLength exactly its texels (max(1, w >> l) x max(1, h >> l) x
//   max(1, d >> l), tightly packed rows, x then y then z; a BC level its 4x4 blocks), anywhere in the file (the index's
//   offsets). The data format descriptor and the key/value data are read past, not checked.
//   DDS: "DDS " and its 124-byte header; a DX10 header (FourCC "DX10") gives a DXGI format and a dimension (3: 2D, 4: 3D);
//   without it, the numeric FourCCs 111 to 116 (R16F, G16R16F, A16B16G16R16F, R32F, G32R32F, A32B32G32R32F), "ATI1" /
//   "BC4U" (BC4) and "ATI2" / "BC5U" (BC5). A volume has DDSD_DEPTH and DDSCAPS2_VOLUME. mipMapCount 0 is 1. Its levels,
//   the largest first, each whole (all its slices), tightly packed.
// Estimated, not specified: the limits (kMaxSide2d, kMaxSide3d, kMaxFileBytes).

#ifndef WXL_VULKAN_RENDER_NATIVE_NATIVEFILES_HPP
#define WXL_VULKAN_RENDER_NATIVE_NATIVEFILES_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace wxl::vulkan::render::native {

    /// The formats a file may hold, by their VkFormat number (KTX2 stores it as it is).
    enum FileFormat : uint32_t {
        kFileR8       = 9,    ///< VK_FORMAT_R8_UNORM
        kFileRg8      = 16,   ///< VK_FORMAT_R8G8_UNORM
        kFileRgba8    = 37,   ///< VK_FORMAT_R8G8B8A8_UNORM
        kFileR16f     = 76,   ///< VK_FORMAT_R16_SFLOAT
        kFileRg16f    = 83,   ///< VK_FORMAT_R16G16_SFLOAT
        kFileRgba16f  = 97,   ///< VK_FORMAT_R16G16B16A16_SFLOAT
        kFileR32f     = 100,  ///< VK_FORMAT_R32_SFLOAT
        kFileRg32f    = 103,  ///< VK_FORMAT_R32G32_SFLOAT
        kFileRgba32f  = 109,  ///< VK_FORMAT_R32G32B32A32_SFLOAT
        kFileBc4      = 139,  ///< VK_FORMAT_BC4_UNORM_BLOCK
        kFileBc5      = 141,  ///< VK_FORMAT_BC5_UNORM_BLOCK
    };

    inline constexpr uint32_t kMaxSide2d    = 8192;
    inline constexpr uint32_t kMaxSide3d    = 1024;
    inline constexpr uint64_t kMaxFileBytes = 256ull << 20;
    inline constexpr uint32_t kMaxLevels    = 16;

    /// The format's name ("R8", "RGBA16F", "BC4"...), "?" when unknown.
    const char* FileFormatName(uint32_t format);
    /// The bytes of a texel, or of a 4x4 block for BC; 0 when unknown.
    uint32_t FileFormatBytes(uint32_t format);
    bool FileFormatBlock(uint32_t format);

    /// One level of a parsed file: where its texels lie in the file's bytes, and its size.
    struct FileLevel {
        uint64_t offset = 0, bytes = 0;
        uint32_t width = 1, height = 1, depth = 1;
    };

    /// A parsed image file.
    struct FileImage {
        const char* container = "";  ///< "KTX2" or "DDS"
        uint32_t    format = 0;      ///< FileFormat (a VkFormat)
        uint32_t    width = 0, height = 0, depth = 1;  ///< depth 1: a 2D image
        std::vector<FileLevel> levels;
        uint64_t    texelBytes = 0;  ///< the levels' bytes together
    };

    /// The bytes of a level of @p format and size (blocks for BC, one slice: BC is 2D only).
    uint64_t LevelBytes(uint32_t format, uint32_t width, uint32_t height, uint32_t depth);

    /// Parses @p bytes (a KTX2 or DDS file). False with the reason in @p why.
    bool ParseImageFile(std::span<const uint8_t> bytes, FileImage& out, std::string& why);

} // namespace wxl::vulkan::render::native

#endif
