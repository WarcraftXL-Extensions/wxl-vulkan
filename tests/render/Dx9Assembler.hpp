// Minimal Direct3D 9 shader bytecode assembler for unit tests: shader model 3 by default, vs_2_0 and ps_1_x selected by
// version (in ps_1_x the instruction token carries no length).

#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"

namespace wxl::vulkan::render::tests {

    using namespace wxl::vulkan::render::legacy;

    enum Reg : uint32_t {
        R = 0, V = 1, C = 2, A = 3, T = 3, RASTOUT = 4, ATTROUT = 5, O = 6, I = 7, OC = 8, ODEPTH = 9, S = 10, B = 14, AL = 15, MISC = 17,
    };

    /// Source modifiers (D3DSHADER_PARAM_SRCMOD_TYPE) and result shifts used by the tests.
    constexpr uint32_t kSrcNegate = 1, kSrcBias = 2, kSrcBx2 = 4, kSrcComplement = 6, kSrcX2 = 7, kSrcDivideW = 10;
    constexpr uint32_t kSat = 1;

    /// A destination token with a result shift (1 _x2, 2 _x4, 15 _d2...).
    inline uint32_t Shifted(uint32_t destination, uint32_t shift) {
        return destination | ((shift & 0xF) << 24);
    }

    inline uint32_t Param(uint32_t type, uint32_t number) {
        return 0x80000000u | (number & 0x7FF) | ((type & 7) << 28) | ((type & 0x18) << 8);
    }

    inline uint32_t Dst(uint32_t type, uint32_t number, uint32_t mask = 0xF, uint32_t modifier = 0) {
        return Param(type, number) | (mask << 16) | (modifier << 20);
    }

    constexpr uint32_t Swz(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
        return x | (y << 2) | (z << 4) | (w << 6);
    }

    constexpr uint32_t kXyzw = Swz(0, 1, 2, 3);

    inline uint32_t Src(uint32_t type, uint32_t number, uint32_t swizzle = kXyzw, uint32_t modifier = 0) {
        return Param(type, number) | (swizzle << 16) | (modifier << 24);
    }

    constexpr uint32_t kUsagePosition = 0, kUsageBlendIndices = 2, kUsageNormal = 3, kUsageTexcoord = 5, kUsageColor = 10, kUsageFog = 11;

    struct Program {
        std::vector<uint32_t> tokens;

        bool lengths = true;  ///< false in ps_1_x

        explicit Program(bool pixel) {
            tokens.push_back(pixel ? 0xFFFF0300u : 0xFFFE0300u);
        }

        /// A program of version @p major.@p minor.
        Program(bool pixel, uint32_t major, uint32_t minor) {
            tokens.push_back((pixel ? 0xFFFF0000u : 0xFFFE0000u) | (major << 8) | minor);
            lengths = major >= 2;
        }

        Program& Op(uint32_t opcode, std::initializer_list<uint32_t> operands, uint32_t control = 0) {
            const uint32_t length = lengths ? static_cast<uint32_t>(operands.size()) << 24 : 0;
            tokens.push_back(opcode | (control << 16) | length);
            tokens.insert(tokens.end(), operands.begin(), operands.end());
            return *this;
        }

        /// ps_1_x: the second instruction of a pair (+).
        Program& CoIssue(uint32_t opcode, std::initializer_list<uint32_t> operands) {
            Op(opcode, operands);
            tokens[tokens.size() - 1 - operands.size()] |= 0x40000000u;
            return *this;
        }

        /// ps_1_4: the phase marker.
        Program& Phase() {
            tokens.push_back(0x0000FFFDu);
            return *this;
        }

        /// def c#, x, y, z, w.
        Program& Def(uint32_t number, float x, float y, float z, float w) {
            uint32_t words[4];
            const float values[4] = { x, y, z, w };
            std::memcpy(words, values, sizeof(words));
            return Op(kDx9Def, { Dst(C, number), words[0], words[1], words[2], words[3] });
        }

        Program& Dcl(uint32_t usage, uint32_t index, uint32_t destination) {
            return Op(kDx9Dcl, { 0x80000000u | usage | (index << 16), destination });
        }

        Program& DclSampler(uint32_t textureType, uint32_t stage) {
            return Op(kDx9Dcl, { 0x80000000u | (textureType << 27), Dst(S, stage) });
        }

        std::vector<uint8_t> Bytes() const {
            std::vector<uint32_t> all = tokens;
            all.push_back(0x0000FFFFu);
            std::vector<uint8_t> bytes(all.size() * 4);
            std::memcpy(bytes.data(), all.data(), bytes.size());
            return bytes;
        }
    };

} // namespace wxl::vulkan::render::tests
