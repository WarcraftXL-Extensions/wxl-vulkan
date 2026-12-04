// A Direct3D 9 shader program (pixel shader model 1, shader models 2 and 3), decoded from its bytecode
// into instructions and operands, as the first step of translating it to SPIR-V.
//
// Legacy: this module exists for programs written for Direct3D 9. It follows Microsoft's public
// description of the bytecode ("Shader Code Format": version token; instruction tokens with the
// opcode in bits 0-15, controls in 16-23, the length from shader model 2 in 24-27, predication in
// 28, co-issue in 30; parameter tokens with bit 31 set; comment, phase and end tokens).
//
// ps_1_1 to ps_1_4 leave the length at 0: an instruction's operands are counted from its opcode, after
// the reference of each ("ps_1_1, ps_1_2, ps_1_3, ps_1_4 Instructions"): a destination and its
// sources, def a register and four values, tex and texcoord a destination alone before ps_1_4 and a
// destination and a source (texld, texcrd) in ps_1_4. Vertex programs before vs_2_0 are not decoded.

#ifndef RENDER_LEGACY_DX9PROGRAM_HPP
#define RENDER_LEGACY_DX9PROGRAM_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wxl::vulkan::render::legacy {

    enum class Dx9Stage : uint8_t {
        Vertex,
        Pixel,
    };

    /// D3DSHADER_PARAM_REGISTER_TYPE.
    enum class Dx9RegisterType : uint8_t {
        Temp = 0,
        Input = 1,
        Const = 2,
        Address = 3, ///< vertex shaders: a0; pixel shaders: t# (texture coordinates)
        RastOut = 4,
        AttrOut = 5,
        Output = 6, ///< vertex shaders 3.0: o#; before: oT#
        ConstInt = 7,
        ColorOut = 8,
        DepthOut = 9,
        Sampler = 10,
        Const2 = 11,
        Const3 = 12,
        Const4 = 13,
        ConstBool = 14,
        Loop = 15,
        TempFloat16 = 16,
        MiscType = 17,
        Label = 18,
        Predicate = 19,
    };

    /// D3DSHADER_INSTRUCTION_OPCODE_TYPE values the decoder names.
    enum Dx9Opcode : uint16_t {
        kDx9Nop = 0, kDx9Mov = 1, kDx9Add = 2, kDx9Sub = 3, kDx9Mad = 4, kDx9Mul = 5, kDx9Rcp = 6, kDx9Rsq = 7, kDx9Dp3 = 8, kDx9Dp4 = 9,
        kDx9Min = 10, kDx9Max = 11, kDx9Slt = 12, kDx9Sge = 13, kDx9Exp = 14, kDx9Log = 15, kDx9Lit = 16, kDx9Dst = 17, kDx9Lrp = 18, kDx9Frc = 19,
        kDx9M4x4 = 20, kDx9M4x3 = 21, kDx9M3x4 = 22, kDx9M3x3 = 23, kDx9M3x2 = 24, kDx9Call = 25, kDx9CallNz = 26, kDx9Loop = 27, kDx9Ret = 28,
        kDx9EndLoop = 29, kDx9Label = 30, kDx9Dcl = 31, kDx9Pow = 32, kDx9Crs = 33, kDx9Sgn = 34, kDx9Abs = 35, kDx9Nrm = 36, kDx9SinCos = 37,
        kDx9Rep = 38, kDx9EndRep = 39, kDx9If = 40, kDx9IfC = 41, kDx9Else = 42, kDx9EndIf = 43, kDx9Break = 44, kDx9BreakC = 45, kDx9MovA = 46,
        kDx9DefB = 47, kDx9DefI = 48, kDx9TexCoord = 64, kDx9TexKill = 65, kDx9Tex = 66, kDx9TexBem = 67, kDx9TexBemL = 68, kDx9TexReg2Ar = 69,
        kDx9TexReg2Gb = 70, kDx9TexM3x2Pad = 71, kDx9TexM3x2Tex = 72, kDx9TexM3x3Pad = 73, kDx9TexM3x3Tex = 74, kDx9TexM3x3Spec = 76,
        kDx9TexM3x3VSpec = 77, kDx9ExpP = 78, kDx9LogP = 79, kDx9Cnd = 80, kDx9Def = 81, kDx9TexReg2Rgb = 82, kDx9TexDp3Tex = 83,
        kDx9TexM3x2Depth = 84, kDx9TexDp3 = 85, kDx9TexM3x3 = 86, kDx9TexDepth = 87, kDx9Cmp = 88, kDx9Bem = 89, kDx9Dp2Add = 90, kDx9Dsx = 91,
        kDx9Dsy = 92, kDx9TexLdd = 93, kDx9SetP = 94, kDx9TexLdl = 95, kDx9BreakP = 96,
        kDx9OpcodeCount = 97,
        kDx9Phase = 0xFFFD, ///< ps_1_4: the end of the first phase (its own token, no operand)
    };

    struct Dx9Register {
        Dx9RegisterType type = Dx9RegisterType::Temp;
        uint16_t number = 0;
    };

    /// A source operand. The swizzle is four 2-bit component indices (x in bits 0-1).
    struct Dx9Source {
        Dx9Register reg;
        uint8_t swizzle = 0xE4;  ///< .xyzw
        uint8_t modifier = 0;    ///< D3DSHADER_PARAM_SRCMOD_TYPE (negate, bias, abs...)
        bool relative = false;
        Dx9Register relativeReg; ///< a0 or aL when relative
        uint8_t relativeComponent = 0;
    };

    struct Dx9Destination {
        Dx9Register reg;
        uint8_t writeMask = 0xF;   ///< x in bit 0
        uint8_t resultModifier = 0; ///< saturate 1, partial precision 2, centroid 4
        int8_t shift = 0;
        bool relative = false;
        Dx9Register relativeReg;
        uint8_t relativeComponent = 0;
    };

    /// What a dcl instruction declares.
    struct Dx9Declaration {
        uint8_t usage = 0;       ///< D3DDECLUSAGE for inputs and outputs
        uint8_t usageIndex = 0;
        uint8_t textureType = 0; ///< D3DSAMPLER_TEXTURE_TYPE for samplers (2: 2D, 3: cube, 4: volume)
    };

    struct Dx9Instruction {
        uint16_t opcode = kDx9Nop;
        uint8_t control = 0;  ///< bits 16-23: comparison of ifc/breakc/setp, texld variants
        bool predicated = false;
        bool coissue = false;
        bool hasDestination = false;
        Dx9Destination destination;
        Dx9Source predicate;  ///< when predicated
        uint8_t sourceCount = 0;
        Dx9Source sources[4];
        Dx9Declaration declaration; ///< for dcl
        uint32_t immediate[4] = {}; ///< for def (floats), defi (ints), defb (bool in [0])
    };

    struct Dx9Program {
        Dx9Stage stage = Dx9Stage::Vertex;
        uint8_t major = 0;
        uint8_t minor = 0;
        std::vector<Dx9Instruction> instructions;
    };

    /// Decodes @p size bytes. False, with the reason in @p error, for bytecode that is not ps_1_x or shader
    /// model 2 or 3, or that does not decode to the end.
    bool DecodeDx9(const uint8_t* code, size_t size, Dx9Program& program, std::string* error);

    /// "mad", "texld", "phase"... or "op?" for an opcode the decoder does not name.
    const char* Dx9OpcodeName(uint16_t opcode);

} // namespace wxl::vulkan::render::legacy

#endif
