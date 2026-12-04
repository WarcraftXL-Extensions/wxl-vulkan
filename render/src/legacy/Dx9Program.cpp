// Decoding Direct3D 9 shader bytecode (Dx9Program.hpp).

#include "wxl/vulkan/render/legacy/Dx9Program.hpp"

#include <cstring>

namespace wxl::vulkan::render::legacy {

    namespace {
        constexpr uint32_t kPhase = 0xFFFD;
        constexpr uint32_t kComment = 0xFFFE;
        constexpr uint32_t kEnd = 0x0000FFFF;

        struct Reader {
            const uint8_t* code;
            size_t count;

            uint32_t operator[](size_t index) const {
                uint32_t value;
                std::memcpy(&value, code + index * 4, sizeof(value));
                return value;
            }
        };

        Dx9Register Register(uint32_t token) {
            Dx9Register reg;
            reg.type = static_cast<Dx9RegisterType>(((token >> 28) & 0x7) | ((token >> 8) & 0x18));
            reg.number = static_cast<uint16_t>(token & 0x7FF);
            return reg;
        }

        bool HasDestination(uint16_t opcode) {
            switch (opcode) {
                case kDx9Nop:
                case kDx9Call:
                case kDx9CallNz:
                case kDx9Loop:
                case kDx9Ret:
                case kDx9EndLoop:
                case kDx9Label:
                case kDx9Rep:
                case kDx9EndRep:
                case kDx9If:
                case kDx9IfC:
                case kDx9Else:
                case kDx9EndIf:
                case kDx9Break:
                case kDx9BreakC:
                case kDx9BreakP:
                    return false;
                default:
                    return true;
            }
        }

        bool Fail(std::string* error, const char* why) {
            if (error) {
                *error = why;
            }

            return false;
        }

        // The operand tokens of a ps_1_x instruction, whose length field is 0 (Dx9Program.hpp): -1 for an opcode
        // pixel shader model 1 does not have.
        int LegacyPixelOperands(uint16_t opcode, uint8_t minor) {
            switch (opcode) {
                case kDx9Nop: return 0;
                case kDx9Mov: return 2;
                case kDx9Add: case kDx9Sub: case kDx9Mul: case kDx9Dp3: case kDx9Dp4: return 3;
                case kDx9Mad: case kDx9Lrp: case kDx9Cnd: case kDx9Cmp: return 4;
                case kDx9Def: return 5;
                case kDx9TexCoord: case kDx9Tex: return minor >= 4 ? 2 : 1; // texcrd and texld take a source in ps_1_4
                case kDx9TexKill: case kDx9TexDepth: return 1;
                case kDx9TexBem: case kDx9TexBemL: case kDx9TexReg2Ar: case kDx9TexReg2Gb: case kDx9TexReg2Rgb: case kDx9TexM3x2Pad:
                case kDx9TexM3x2Tex: case kDx9TexM3x3Pad: case kDx9TexM3x3Tex: case kDx9TexM3x3VSpec: case kDx9TexDp3Tex:
                case kDx9TexM3x2Depth: case kDx9TexDp3: case kDx9TexM3x3: return 2;
                case kDx9TexM3x3Spec: case kDx9Bem: return 3;
                default: return -1;
            }
        }

        // A relative operand is followed by the token of its address register.
        void Relative(const Reader& tokens, size_t& at, size_t end, bool& relative, Dx9Register& reg, uint8_t& component, uint32_t token) {
            relative = (token >> 13) & 1;

            if (relative && at < end) {
                const uint32_t address = tokens[at++];
                reg = Register(address);
                component = static_cast<uint8_t>((address >> 16) & 0x3); // the swizzle's x selects the component
            }
        }
    }

    const char* Dx9OpcodeName(uint16_t opcode) {
        static const char* const names[kDx9OpcodeCount] = {
            "nop", "mov", "add", "sub", "mad", "mul", "rcp", "rsq", "dp3", "dp4", "min", "max", "slt", "sge", "exp", "log", "lit", "dst", "lrp",
            "frc", "m4x4", "m4x3", "m3x4", "m3x3", "m3x2", "call", "callnz", "loop", "ret", "endloop", "label", "dcl", "pow", "crs", "sgn", "abs",
            "nrm", "sincos", "rep", "endrep", "if", "ifc", "else", "endif", "break", "breakc", "mova", "defb", "defi", nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "texcoord",
            "texkill", "texld", "texbem", "texbeml", "texreg2ar", "texreg2gb", "texm3x2pad", "texm3x2tex", "texm3x3pad", "texm3x3tex", nullptr,
            "texm3x3spec", "texm3x3vspec", "expp", "logp", "cnd", "def", "texreg2rgb", "texdp3tex", "texm3x2depth", "texdp3", "texm3x3",
            "texdepth", "cmp", "bem", "dp2add", "dsx", "dsy", "texldd", "setp", "texldl", "breakp",
        };
        if (opcode == kDx9Phase) {
            return "phase";
        }

        return opcode < kDx9OpcodeCount && names[opcode] ? names[opcode] : "op?";
    }

    bool DecodeDx9(const uint8_t* code, size_t size, Dx9Program& program, std::string* error) {
        program = Dx9Program();

        if (!code || size < 8 || size % 4) {
            return Fail(error, "the bytecode is not a whole number of tokens");
        }

        const Reader tokens = { code, size / 4 };
        const uint32_t version = tokens[0];
        const uint32_t kind = version >> 16;
        program.major = static_cast<uint8_t>((version >> 8) & 0xFF);
        program.minor = static_cast<uint8_t>(version & 0xFF);

        // Pixel shader model 1 (ps_1_1 to ps_1_4) has no length in its instruction tokens; vertex programs before vs_2_0 neither.
        const bool legacyPixel = kind == 0xFFFF && program.major == 1 && program.minor >= 1 && program.minor <= 4;

        if ((kind != 0xFFFE && kind != 0xFFFF) || ((program.major != 2 && program.major != 3) && !legacyPixel)) {
            return Fail(error, "not a ps 1.1-1.4, vs/ps 2.x or 3.x program");
        }

        program.stage = kind == 0xFFFE ? Dx9Stage::Vertex : Dx9Stage::Pixel;
        size_t at = 1;

        while (at < tokens.count) {
            const uint32_t token = tokens[at];
            const uint16_t opcode = static_cast<uint16_t>(token & 0xFFFF);

            if (token == kEnd) {
                return at + 1 == tokens.count ? true : Fail(error, "tokens follow the end token");
            }

            if (opcode == kComment) {
                at += 1 + ((token >> 16) & 0x7FFF);
                continue;
            }

            if (opcode == kPhase && legacyPixel && program.minor == 4) {
                Dx9Instruction phase;
                phase.opcode = kDx9Phase;
                program.instructions.push_back(phase);
                at++;
                continue;
            }

            if ((token & 0x80000000u) || opcode == kPhase) {
                return Fail(error, "an unexpected token where an instruction was expected");
            }

            size_t length = (token >> 24) & 0x0F;

            if (legacyPixel) {
                const int operands = LegacyPixelOperands(opcode, program.minor);

                if (operands < 0) {
                    return Fail(error, "an opcode pixel shader model 1 does not have");
                }

                length = static_cast<size_t>(operands);
            }

            const size_t end = at + 1 + length;

            if (end > tokens.count) {
                return Fail(error, "an instruction runs past the end of the bytecode");
            }

            Dx9Instruction instruction;
            instruction.opcode = opcode;
            instruction.control = static_cast<uint8_t>((token >> 16) & 0xFF);
            instruction.predicated = (token >> 28) & 1;
            instruction.coissue = (token >> 30) & 1;
            size_t p = at + 1;

            if (opcode == kDx9Dcl) {
                const uint32_t declaration = tokens[p++];
                instruction.declaration.usage = static_cast<uint8_t>(declaration & 0x1F);
                instruction.declaration.usageIndex = static_cast<uint8_t>((declaration >> 16) & 0xF);
                instruction.declaration.textureType = static_cast<uint8_t>((declaration >> 27) & 0xF);
            }

            if (HasDestination(opcode) && p < end) {
                const uint32_t dst = tokens[p++];
                instruction.hasDestination = true;
                Dx9Destination& d = instruction.destination;
                d.reg = Register(dst);
                d.writeMask = static_cast<uint8_t>((dst >> 16) & 0xF);
                d.resultModifier = static_cast<uint8_t>((dst >> 20) & 0xF);
                const int8_t shift = static_cast<int8_t>((dst >> 24) & 0xF);
                d.shift = shift > 7 ? static_cast<int8_t>(shift - 16) : shift;
                Relative(tokens, p, end, d.relative, d.relativeReg, d.relativeComponent, dst);
            }

            if (opcode == kDx9Def || opcode == kDx9DefI || opcode == kDx9DefB) {
                for (uint32_t i = 0; p < end && i < 4; i++) {
                    instruction.immediate[i] = tokens[p++];
                }
            } else if (opcode != kDx9Dcl) {
                if (instruction.predicated && p < end) {
                    const uint32_t predicate = tokens[p++];
                    instruction.predicate.reg = Register(predicate);
                    instruction.predicate.swizzle = static_cast<uint8_t>((predicate >> 16) & 0xFF);
                    instruction.predicate.modifier = static_cast<uint8_t>((predicate >> 24) & 0xF);
                }

                while (p < end) {
                    if (instruction.sourceCount == 4) {
                        return Fail(error, "an instruction with more than four sources");
                    }

                    const uint32_t src = tokens[p++];

                    if (!(src & 0x80000000u)) {
                        return Fail(error, "an instruction token where a source was expected");
                    }

                    Dx9Source& s = instruction.sources[instruction.sourceCount++];
                    s.reg = Register(src);
                    s.swizzle = static_cast<uint8_t>((src >> 16) & 0xFF);
                    s.modifier = static_cast<uint8_t>((src >> 24) & 0xF);
                    Relative(tokens, p, end, s.relative, s.relativeReg, s.relativeComponent, src);
                }
            }

            if (p != end) {
                return Fail(error, "an instruction's operands do not fill its length");
            }

            program.instructions.push_back(instruction);
            at = end;
        }

        return Fail(error, "no end token");
    }

} // namespace wxl::vulkan::render::legacy
