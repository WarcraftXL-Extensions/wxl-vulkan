// The game's shader files (.bls) and which of them Wow.exe loads.
//
// A .bls holds every permutation of one program for one profile (CGxDevice::IShaderLoad 0x00684970,
// CGxShader::Load 0x00689A70, wow_x64 Engine/Source/Gx/CGxDevice/CGxDevice.cpp:1672 and CGxShader.cpp:19):
//
//   'GXSH' (the bytes "HSXG"), version 0x10003, one word nobody reads;
//   then per permutation: three words of the program's header (+0x3C, +0x40, two halves at +0x44 and
//   +0x46), the code's size, the code, padded to 4 bytes.
//
// IShaderLoad builds "<path>\<profile>\<name>.bls" from the device's profile (m_caps.m_shaderTargets) and,
// when that file is missing or not a GXSH 0x10003 file, tries the next lower profile: vertex 3 -> 2 -> 1,
// pixel 4 -> 3 -> 2 -> 1 (the switch's device announces vs_3_0 and ps_3_0: GxDeviceVk.cpp). The paths
// are "Shaders\Vertex" and "Shaders\Pixel" (CGxDeviceD3d::ICreateD3dDevice, CMaterialProcWater...).

#ifndef WXL_VULKAN_RENDER_LEGACY_DX9BLS_HPP
#define WXL_VULKAN_RENDER_LEGACY_DX9BLS_HPP

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::render::legacy {

    /// The permutations' code of a .bls, in the file's order. False when @p bytes is not a GXSH 0x10003
    /// file whose records fill it exactly (IShaderLoad then tries the next profile).
    bool SplitBls(std::span<const uint8_t> bytes, std::vector<std::span<const uint8_t>>& programs);

    /// Where the game's .bls are read from: an archive chain, a folder. Both calls may come from any thread.
    struct Dx9BlsSource {
        /// The file paths under @p folder ("shaders\vertex\vs_3_0\"), sub-folders included, in any spelling
        /// the source keeps (case and separators are folded by the caller).
        std::function<std::vector<std::string>(std::string_view folder)> list;
        /// The whole file @p path into @p bytes; false when it cannot be read.
        std::function<bool(std::string_view path, std::vector<uint8_t>& bytes)> read;
    };

    /// One .bls Wow.exe would load for a vertex or pixel program name, read.
    struct Dx9BlsFile {
        std::string          path;     ///< as the source lists it
        std::string          profile;  ///< "vs_3_0", "ps_2_0"...
        bool                 fallback = false;  ///< a lower profile than the device's: the higher one is missing or invalid
        std::vector<uint8_t> bytes;
    };

    /// What FindGameBls met, for the log.
    struct Dx9BlsCensus {
        uint32_t names = 0;      ///< distinct program names (vertex and pixel apart)
        uint32_t files = 0;      ///< files chosen
        uint32_t fallbacks = 0;  ///< of them, at a lower profile
        uint32_t invalid = 0;    ///< files read that are not GXSH 0x10003 (skipped, as IShaderLoad does)
        uint32_t unread = 0;     ///< files listed that could not be read
        uint32_t byProfile[8] = {};  ///< files chosen per entry of Dx9BlsProfiles()
    };

    /// The profiles IShaderLoad tries, highest first, for the switch's device: vs_3_0, vs_2_0, vs_1_1,
    /// ps_3_0, ps_2_0, ps_1_4, ps_1_1 (with the folder of each).
    struct Dx9BlsProfile {
        const char* folder;   ///< "shaders\vertex\vs_3_0\"
        const char* name;     ///< "vs_3_0"
        bool        pixel;
    };
    std::span<const Dx9BlsProfile> Dx9BlsProfiles();

    /// Every .bls Wow.exe loads with the switch's device: for each program name found in a profile folder,
    /// the file of the highest profile that is a valid .bls, as IShaderLoad picks it. Calls @p use for each,
    /// in no set order, from the calling thread.
    Dx9BlsCensus FindGameBls(const Dx9BlsSource& source, const std::function<void(Dx9BlsFile&&)>& use);

} // namespace wxl::vulkan::render::legacy

#endif
