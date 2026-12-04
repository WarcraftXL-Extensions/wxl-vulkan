// A Direct3D 9 program (vs_2_0, vs_3_0, ps_1_1 to ps_1_4, ps_2_0 or ps_3_0, decoded by Dx9Program.hpp)
// translated to a SPIR-V 1.6 module for Vulkan 1.3, against the interface of Dx9Interface.h.
//
// The translation follows Microsoft's public reference of each instruction ("Asm Shader Reference"),
// with these rules of its own:
//
//   - rcp and rsq of 0 give the largest finite float rather than an infinity, and log of 0 its
//     negative, so that a product with zero stays zero, as these programs were written to expect.
//     Inferred, not confirmed: the reference gives infinities; the hardware they ran on folded them to zero products.
//   - pow(x, y) is exp2(y * log2(|x|)) with that log, so pow(0, 0) is 1 and pow(0, y > 0) is 0.
//   - mova rounds half away from zero. Inferred, not confirmed, for the halfway case (bone indices are whole).
//   - a register read through a0 or aL is clamped to c0-c255: the file is raw memory.
//   - texkill demotes the pixel to a helper: it writes nothing, but its neighbours' derivatives stay
//     defined, as Direct3D 9 left them.
//   - registers and outputs a program reads before it writes them read as 0, varyings it never
//     writes as (0, 0, 0, 1). Inferred, not confirmed: Direct3D 9 leaves both undefined.
//   - a pixel program that writes oC0 runs Direct3D 9's alpha test after it, as the pixel word of the
//     fixed state key says (Dx9Fixed.h, Dx9Push::fixedState[0]): the alpha rounded to 8 bits against
//     the reference. Inferred, not confirmed, for the rounding.
//
// vs_2_0, after the "Registers" page for vs_2_0: its outputs are typed registers without dcl, oPos (the
// position), oFog and oPts (scalars: their x, at the FOG varying's x and the point size), oD0-oD1 (the
// COLOR varyings) and oT0-oT7 (the TEXCOORD varyings). Inferred, not confirmed: oD# not clamped, as vs_3_0's colours.
//
// ps_1_1 to ps_1_4, after "ps_1_1__ps_1_2__ps_1_3__ps_1_4 Registers" and each instruction:
//   - nothing is declared: v0-v1 are COLOR0-1, saturated as the reference gives their range (0 to 1);
//     t# texture coordinate set # (TEXCOORD#); tex and texld read stage # of their destination as a 2D
//     texture. Inferred, not confirmed: 2D, the programs do not say (the game's are terrain layers, all 2D); the
//     D3DTTFF_PROJECTED of ps_1_1 to ps_1_3 is not followed (ps_1_4 ignores it, by the reference).
//   - c# reads are clamped to -1..+1 (the reference's range), def values too.
//   - r# and t# keep full float precision and range. Inferred, not confirmed: the reference gives
//     +-PixelShader1xMaxValue, a device cap; Direct3D 9 drivers of shader model 3 hardware report a
//     large one and run these programs in float.
//   - ps_1_1 to ps_1_3: t# is a read-write register: tex tN samples stage N at set N into it,
//     texcoord tN writes set N's (x, y, z) clamped to 0..1 with w 1, texkill tN reads set N.
//   - ps_1_4: t# is set # read-only; texld rN samples stage N at its source (t# or r#), texcrd copies
//     it; _dz and _dw divide x and y by z or w. Inferred, not confirmed: z and w are kept after the divide, texcrd
//     keeps the source's fourth component (the reference leaves them undefined).
//   - texkill drops the pixel when x, y or z is below zero (ps_1_x tests three components).
//   - a co-issued pair (+) runs in one slot: the second reads the registers as they were before
//     the first. Inferred, not confirmed, for a second that reads what the first writes (the game's pairs do not).
//   - phase: the alpha of the temporaries is kept. Inferred, not confirmed: the reference says it does not persist
//     (undefined); the game's only program with a phase does not read it.
//   - r0 at the end is the colour, saturated. Inferred, not confirmed: the targets it is drawn to clamp anyway.
//
// A program the translator cannot write is refused with the reason. Thread-safe, no device needed.

#ifndef RENDER_LEGACY_DX9TRANSLATE_HPP
#define RENDER_LEGACY_DX9TRANSLATE_HPP

#include <cstdint>
#include <string>
#include <vector>
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"

namespace wxl::vulkan::render::legacy {

    /// Bumped whenever a translation changes: a cache of modules keyed with it drops older ones.
    /// 3: 2D reads of depth textures with a comparison; 4: vs_2_0 and ps_1_1 to ps_1_4.
    constexpr uint32_t kDx9TranslatorVersion = 4;

    struct Dx9Translation {
        std::vector<uint32_t> spirv;
        Dx9Stage stage = Dx9Stage::Vertex;
        uint32_t inputs = 0;       ///< a vertex program: the input locations it reads; a pixel program: the varyings (a bit each)
        uint32_t colorTargets = 0; ///< a pixel program: the colour targets it writes (a bit each)
        uint32_t samplers = 0;     ///< the texture stages it samples (a bit each)
        uint32_t cubeSamplers = 0; ///< of those, the cube maps
        uint32_t volumeSamplers = 0; ///< and the 3D textures
        uint32_t floatRows = 0;    ///< c0 up to this row are read from the file (256 when a0 or aL index it)
        bool intRegisters = false; ///< i# read from the file (not set by defi)
        bool boolRegisters = false; ///< b# read from the file (not set by defb)
        bool kills = false;        ///< it uses texkill
        bool writesDepth = false;
        bool writesPointSize = false;
    };

    /// How a program is translated.
    struct Dx9TranslateOptions {
        /// A pixel program that writes oC0 runs the alpha test of the key's pixel word after it. Off, the module has no
        /// alpha test at all, for the draws whose key has the test off: a module that may discard a pixel makes
        /// the driver test and write depth after the program for every draw it serves, as Direct3D 9's drivers do only
        /// when the alpha test is on. Off changes no pixel of a draw whose test is off.
        bool alphaTest = true;
    };

    /// Translates @p program. False, with the reason in @p error, for a program it cannot write.
    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error);
    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error, const Dx9TranslateOptions& options);

} // namespace wxl::vulkan::render::legacy

#endif
