// The translator's registers (Dx9Emitter.hpp): the register file's float, integer and boolean registers, the
// program's own definitions, the temporaries, a0, aL, ps_1_x's t# and the co-issue snapshot.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"
#include "legacy/Dx9EmitterInternal.hpp"

#include <algorithm>
#include <bit>

namespace wxl::vulkan::render::legacy {

    using namespace detail;

    namespace detail {
        // The key of a register in the co-issue snapshot.
        uint32_t RegisterKey(const Dx9Register& reg) {
            return (static_cast<uint32_t>(reg.type) << 16) | reg.number;
        }
    }

    Dx9Emitter::Id Dx9Emitter::TexRegister(uint32_t number) {
        Id& variable = m_texRegisters[number];

        if (!variable) {
            variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
        }

        return variable;
    }

    void Dx9Emitter::SnapshotForPair(const Dx9Instruction& first, const Dx9Instruction& second) {
        if (!first.hasDestination) {
            return;
        }

        const Dx9Register& written = first.destination.reg;
        const bool temp = written.type == Dx9RegisterType::Temp;
        const bool texRegister = written.type == Dx9RegisterType::Address && m_program.minor < 4;

        if (!temp && !texRegister) {
            return;
        }

        for (uint32_t i = 0; i < second.sourceCount; i++) {
            const Dx9Register& read = second.sources[i].reg;

            if (read.type == written.type && read.number == written.number && !m_snapshot.count(RegisterKey(read))) {
                const Id variable = temp ? TempVariable(read.number) : TexRegister(read.number);
                m_snapshot[RegisterKey(read)] = m_w.Op(spv::Op::OpLoad, m_vec4, { variable });
            }
        }
    }

    Dx9Emitter::Id Dx9Emitter::RegisterFile() {
        return m_registerFile;
    }

    Dx9Emitter::Id Dx9Emitter::FloatRegister(uint32_t number, const Dx9Source* relative) {
        constexpr uint32_t kAligned = static_cast<uint32_t>(spv::MemoryAccessMask::Aligned);

        if (!relative) {
            const auto def = m_floatDefs.find(number);

            if (def != m_floatDefs.end()) {
                const Id parts[] = { m_w.ConstFloat(std::bit_cast<float>(def->second[0])), m_w.ConstFloat(std::bit_cast<float>(def->second[1])),
                    m_w.ConstFloat(std::bit_cast<float>(def->second[2])), m_w.ConstFloat(std::bit_cast<float>(def->second[3])) };
                return m_w.ConstComposite(m_vec4, parts);
            }

            if (number >= RENDER_DX9_FLOAT_REGISTERS) {
                Refuse("a float register above c255");
                return Float4(0, 0, 0, 0);
            }

            m_out.floatRows = std::max(m_out.floatRows, number + 1);
            const Id element = m_w.Op(spv::Op::OpAccessChain, m_ptrFileVec4, { RegisterFile(), m_w.ConstInt(0), m_w.ConstInt(static_cast<int32_t>(number)) });
            return m_w.Op(spv::Op::OpLoad, m_vec4, { element, kAligned, 16 });
        }

        // c[number + a0.<component>] or c[number + aL], clamped to the file.
        Id offset = 0;

        if (relative->relativeReg.type == Dx9RegisterType::Loop) {
            const Id loopRegister = LoopRegister();

            if (!loopRegister) {
                Refuse("aL read outside a loop");
                return Float4(0, 0, 0, 0);
            }

            offset = m_w.Op(spv::Op::OpLoad, m_int, { loopRegister });
        } else if (relative->relativeReg.type == Dx9RegisterType::Address) {
            const Id address = m_w.Op(spv::Op::OpLoad, m_ivec4, { AddressVariable() });
            offset = m_w.Op(spv::Op::OpCompositeExtract, m_int, { address, relative->relativeComponent });
        } else {
            Refuse("a relative address that is neither a0 nor aL");
            return Float4(0, 0, 0, 0);
        }

        const Id sum = m_w.Op(spv::Op::OpIAdd, m_int, { offset, m_w.ConstInt(static_cast<int32_t>(number)) });
        const Id index = m_w.Glsl(GLSLstd450SClamp, m_int, { sum, m_w.ConstInt(0), m_w.ConstInt(RENDER_DX9_FLOAT_REGISTERS - 1) });
        m_out.floatRows = RENDER_DX9_FLOAT_REGISTERS;
        const Id element = m_w.Op(spv::Op::OpAccessChain, m_ptrFileVec4, { RegisterFile(), m_w.ConstInt(0), index });
        Id value = m_w.Op(spv::Op::OpLoad, m_vec4, { element, kAligned, 16 });

        // A register the program defines itself is its own value, also when indexed.
        for (const auto& [defined, words] : m_floatDefs) {
            const Id hit = m_w.Op(spv::Op::OpIEqual, m_bool, { index, m_w.ConstInt(static_cast<int32_t>(defined)) });
            value = m_w.Op(spv::Op::OpSelect, m_vec4, { hit, FloatRegister(defined, nullptr), value });
        }

        return value;
    }

    Dx9Emitter::Id Dx9Emitter::IntRegister(uint32_t number) {
        const auto def = m_intDefs.find(number);

        if (def != m_intDefs.end()) {
            const Id parts[] = { m_w.ConstInt(def->second[0]), m_w.ConstInt(def->second[1]), m_w.ConstInt(def->second[2]), m_w.ConstInt(def->second[3]) };
            return m_w.ConstComposite(m_ivec4, parts);
        }

        if (number >= RENDER_DX9_INT_REGISTERS) {
            Refuse("an integer register above i15");
            return m_w.ConstNull(m_ivec4);
        }

        m_out.intRegisters = true;
        const Id element = m_w.Op(spv::Op::OpAccessChain, m_ptrFileIVec4, { RegisterFile(), m_w.ConstInt(1), m_w.ConstInt(static_cast<int32_t>(number)) });
        return m_w.Op(spv::Op::OpLoad, m_ivec4, { element, static_cast<uint32_t>(spv::MemoryAccessMask::Aligned), 16 });
    }

    Dx9Emitter::Id Dx9Emitter::BoolRegister(uint32_t number) {
        const auto def = m_boolDefs.find(number);

        if (def != m_boolDefs.end()) {
            return m_w.ConstBool(def->second);
        }

        if (number >= RENDER_DX9_BOOL_REGISTERS) {
            Refuse("a boolean register above b15");
            return m_w.ConstBool(false);
        }

        m_out.boolRegisters = true;
        const Id element = m_w.Op(spv::Op::OpAccessChain, m_ptrFileUint, { RegisterFile(), m_w.ConstInt(2), m_w.ConstInt(static_cast<int32_t>(number)) });
        const Id word = m_w.Op(spv::Op::OpLoad, m_uint, { element, static_cast<uint32_t>(spv::MemoryAccessMask::Aligned), 4 });
        return m_w.Op(spv::Op::OpINotEqual, m_bool, { word, m_w.ConstUint(0) });
    }

    Dx9Emitter::Id Dx9Emitter::TempVariable(uint32_t number) {
        Id& variable = m_temps[number];

        if (!variable) {
            variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
        }

        return variable;
    }

    Dx9Emitter::Id Dx9Emitter::AddressVariable() {
        if (!m_address) {
            m_address = m_w.LocalVariable(m_ptrFunctionIVec4, m_w.ConstNull(m_ivec4));
        }

        return m_address;
    }

    Dx9Emitter::Id Dx9Emitter::LoopRegister() const {
        for (auto it = m_constructs.rbegin(); it != m_constructs.rend(); ++it) {
            if (it->loop && it->loopRegister) {
                return it->loopRegister;
            }
        }

        return 0;
    }

} // namespace wxl::vulkan::render::legacy
