// The translator's module, interface, registers and operands (Dx9Emitter.hpp).

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"

#include <algorithm>
#include <bit>

namespace wxl::vulkan::render::legacy {

    namespace {
        // D3DDECLUSAGE.
        constexpr uint8_t kUsagePosition = 0;
        constexpr uint8_t kUsageBlendWeight = 1;
        constexpr uint8_t kUsageBlendIndices = 2;
        constexpr uint8_t kUsageNormal = 3;
        constexpr uint8_t kUsagePointSize = 4;
        constexpr uint8_t kUsageTexcoord = 5;
        constexpr uint8_t kUsageTangent = 6;
        constexpr uint8_t kUsageBinormal = 7;
        constexpr uint8_t kUsageColor = 10;
        constexpr uint8_t kUsageFog = 11;

        // D3DSHADER_PARAM_SRCMOD_TYPE.
        enum SourceModifier : uint8_t {
            kModNone = 0, kModNegate, kModBias, kModBiasNegate, kModSign, kModSignNegate, kModComplement, kModX2, kModX2Negate,
            kModDivideZ, kModDivideW, kModAbs, kModAbsNegate, kModNot,
        };

        // A vertex input's location by its meaning, or -1 for one the interface does not carry.
        int InputLocation(uint8_t usage, uint8_t index) {
            switch (usage) {
                case kUsagePosition: return index == 0 ? RENDER_DX9_INPUT_POSITION : -1;
                case kUsageBlendWeight: return index == 0 ? RENDER_DX9_INPUT_BLENDWEIGHT : -1;
                case kUsageBlendIndices: return index == 0 ? RENDER_DX9_INPUT_BLENDINDICES : -1;
                case kUsageNormal: return index == 0 ? RENDER_DX9_INPUT_NORMAL : -1;
                case kUsageColor: return index < 2 ? RENDER_DX9_INPUT_COLOR0 + index : -1;
                case kUsageTangent: return index == 0 ? RENDER_DX9_INPUT_TANGENT : -1;
                case kUsageBinormal: return index == 0 ? RENDER_DX9_INPUT_BINORMAL : -1;
                case kUsageTexcoord: return index < 8 ? RENDER_DX9_INPUT_TEXCOORD0 + index : -1;
                default: return -1;
            }
        }

        // A varying's location by its meaning, or -1.
        int VaryingLocation(uint8_t usage, uint8_t index) {
            switch (usage) {
                case kUsageColor: return index < 2 ? RENDER_DX9_VARYING_COLOR0 + index : -1;
                case kUsageTexcoord: return index < 10 ? RENDER_DX9_VARYING_TEXCOORD0 + index : -1;
                case kUsageFog: return index == 0 ? RENDER_DX9_VARYING_FOG : -1;
                default: return -1;
            }
        }

        std::string Describe(const char* what, uint32_t a, uint32_t b) {
            return std::string(what) + " " + std::to_string(a) + "." + std::to_string(b);
        }

        // The key of a register in the co-issue snapshot.
        uint32_t RegisterKey(const Dx9Register& reg) {
            return (static_cast<uint32_t>(reg.type) << 16) | reg.number;
        }

        // vs_2_0's output registers without dcl (the "Registers" page for vs_2_0): their key among the declared outputs, above any o#.
        constexpr uint32_t kLegacyOutputKey = 0x1000000;
    }

    Dx9Emitter::Dx9Emitter(const Dx9Program& program, Dx9Translation& translation, const Dx9TranslateOptions& options)
        : m_program(program), m_out(translation), m_options(options) {
        m_pixel = program.stage == Dx9Stage::Pixel;
    }

    bool Dx9Emitter::Refuse(const std::string& why) {
        if (m_error.empty()) {
            m_error = why;
        }

        return false;
    }

    bool Dx9Emitter::Run(std::string* error) {
        m_out = Dx9Translation();
        m_out.stage = m_program.stage;
        m_legacyPixel = m_pixel && m_program.major == 1;
        m_legacyVertex = !m_pixel && m_program.major == 2;
        bool ok = ((m_program.major == 3 || m_program.major == 2) && m_program.minor == 0) ||
                  (m_legacyPixel && m_program.minor >= 1 && m_program.minor <= 4);

        if (!ok) {
            Refuse("only vs_2_0, vs_3_0, ps_1_1 to ps_1_4, ps_2_0 and ps_3_0 are translated");
        }

        if (ok) {
            DeclareTypes();
            BeginMain();
            ok = CollectDeclarations() && (!m_legacyPixel || DeclareLegacyPixel());
        }

        const std::vector<Dx9Instruction>& instructions = m_program.instructions;

        for (size_t i = 0; ok && i < instructions.size(); i++) {
            // ps_1_x co-issue: the second of a pair reads the registers as they were before the first.
            if (m_legacyPixel && i + 1 < instructions.size() && instructions[i + 1].coissue) {
                SnapshotForPair(instructions[i], instructions[i + 1]);
            }

            m_useSnapshot = m_legacyPixel && instructions[i].coissue;
            ok = EmitInstruction(instructions[i]) && m_error.empty();

            if (m_useSnapshot) {
                m_useSnapshot = false;
                m_snapshot.clear();
            }

            if (!ok) {
                m_error = "instruction " + std::to_string(i) + " (" + Dx9OpcodeName(instructions[i].opcode) + "): " + m_error;
            }
        }

        if (ok && !m_constructs.empty()) {
            ok = Refuse("an if or a loop is not closed");
        }

        if (ok && m_legacyPixel) {
            LegacyPixelOutput();
        }

        if (ok) {
            ok = DeclareInterface();
        }

        if (ok) {
            EndMain();
            m_out.spirv = m_w.Finish();
            return true;
        }

        if (error) {
            *error = m_error;
        }

        m_out.spirv.clear();
        return false;
    }

    void Dx9Emitter::DeclareTypes() {
        m_w.Capability(spv::Capability::Shader);
        m_w.Capability(spv::Capability::PhysicalStorageBufferAddresses);
        m_w.MemoryModel(spv::AddressingModel::PhysicalStorageBuffer64, spv::MemoryModel::GLSL450);

        m_void = m_w.TypeVoid();
        m_bool = m_w.TypeBool();
        m_float = m_w.TypeFloat();
        m_int = m_w.TypeInt(true);
        m_uint = m_w.TypeInt(false);
        m_vec2 = m_w.TypeVector(m_float, 2);
        m_vec3 = m_w.TypeVector(m_float, 3);
        m_vec4 = m_w.TypeVector(m_float, 4);
        m_ivec4 = m_w.TypeVector(m_int, 4);
        m_bvec4 = m_w.TypeVector(m_bool, 4);
        m_ptrFunctionVec4 = m_w.TypePointer(spv::StorageClass::Function, m_vec4);
        m_ptrFunctionInt = m_w.TypePointer(spv::StorageClass::Function, m_int);
        m_ptrFunctionIVec4 = m_w.TypePointer(spv::StorageClass::Function, m_ivec4);

        // The register file (Dx9Interface.h), reached through a PhysicalStorageBuffer pointer.
        const Id floats = m_w.TypeArray(m_vec4, RENDER_DX9_FLOAT_REGISTERS);
        const Id ints = m_w.TypeArray(m_ivec4, RENDER_DX9_INT_REGISTERS);
        const Id bools = m_w.TypeArray(m_uint, RENDER_DX9_BOOL_REGISTERS);
        m_w.Decorate(floats, spv::Decoration::ArrayStride, { 16 });
        m_w.Decorate(ints, spv::Decoration::ArrayStride, { 16 });
        m_w.Decorate(bools, spv::Decoration::ArrayStride, { 4 });
        const Id file = m_w.TypeStruct({ floats, ints, bools });
        m_w.Decorate(file, spv::Decoration::Block);
        m_w.MemberDecorate(file, 0, spv::Decoration::Offset, { 0 });
        m_w.MemberDecorate(file, 1, spv::Decoration::Offset, { RENDER_DX9_INT_OFFSET });
        m_w.MemberDecorate(file, 2, spv::Decoration::Offset, { RENDER_DX9_BOOL_OFFSET });
        m_w.Name(file, "Dx9Registers");
        m_pushRegisterType = m_w.TypePointer(spv::StorageClass::PhysicalStorageBuffer, file);
        m_ptrFileVec4 = m_w.TypePointer(spv::StorageClass::PhysicalStorageBuffer, m_vec4);
        m_ptrFileIVec4 = m_w.TypePointer(spv::StorageClass::PhysicalStorageBuffer, m_ivec4);
        m_ptrFileUint = m_w.TypePointer(spv::StorageClass::PhysicalStorageBuffer, m_uint);

        // The push constants: the two files' addresses, the stages' words, the fixed state key (Dx9Push).
        const Id stages = m_w.TypeArray(m_uint, RENDER_DX9_STAGES);
        m_w.Decorate(stages, spv::Decoration::ArrayStride, { 4 });
        const Id key = m_w.TypeArray(m_uint, RENDER_DX9_FIXED_WORDS);
        m_w.Decorate(key, spv::Decoration::ArrayStride, { 4 });
        const Id push = m_w.TypeStruct({ m_pushRegisterType, m_pushRegisterType, stages, key });
        m_w.Decorate(push, spv::Decoration::Block);
        m_w.MemberDecorate(push, 0, spv::Decoration::Offset, { 0 });
        m_w.MemberDecorate(push, 1, spv::Decoration::Offset, { 8 });
        m_w.MemberDecorate(push, 2, spv::Decoration::Offset, { 16 });
        m_w.MemberDecorate(push, 3, spv::Decoration::Offset, { 16 + 4 * RENDER_DX9_STAGES });
        m_w.Name(push, "Dx9Push");
        m_push = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::PushConstant, push), spv::StorageClass::PushConstant);
        m_ptrPushPointer = m_w.TypePointer(spv::StorageClass::PushConstant, m_pushRegisterType);
        m_ptrPushUint = m_w.TypePointer(spv::StorageClass::PushConstant, m_uint);
        m_interface.push_back(m_push);
    }

    void Dx9Emitter::BeginMain() {
        m_main = m_w.BeginFunction(m_void, m_w.TypeFunction(m_void));
        m_w.Name(m_main, "main");

        // The file's address is loaded once, in the first block, so that it dominates every read.
        const Id field = m_w.Op(spv::Op::OpAccessChain, m_ptrPushPointer, { m_push, m_w.ConstInt(m_pixel ? 1 : 0) });
        m_registerFile = m_w.Op(spv::Op::OpLoad, m_pushRegisterType, { field });
    }

    bool Dx9Emitter::DeclareInput(std::map<uint32_t, Declared>& table, uint32_t number, Declared declared, const char* kind) {
        if (table.count(number)) {
            return Refuse("an input register declared twice (packed)");
        }

        const int location = m_pixel ? VaryingLocation(declared.usage, declared.usageIndex) : InputLocation(declared.usage, declared.usageIndex);

        if (location < 0) {
            return Refuse(Describe(kind, declared.usage, declared.usageIndex));
        }

        declared.variable = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::Input, m_vec4), spv::StorageClass::Input);
        m_w.Decorate(declared.variable, spv::Decoration::Location, { static_cast<uint32_t>(location) });

        if (m_pixel && declared.centroid) {
            m_w.Decorate(declared.variable, spv::Decoration::Centroid);
        }

        m_out.inputs |= 1u << location;
        m_interface.push_back(declared.variable);
        table[number] = declared;
        return true;
    }

    bool Dx9Emitter::CollectDeclarations() {
        for (const Dx9Instruction& instruction : m_program.instructions) {
            const Dx9Register& reg = instruction.destination.reg;

            if (instruction.opcode == kDx9Def) {
                m_floatDefs[reg.number] = { instruction.immediate[0], instruction.immediate[1], instruction.immediate[2], instruction.immediate[3] };
            } else if (instruction.opcode == kDx9DefI) {
                m_intDefs[reg.number] = { static_cast<int32_t>(instruction.immediate[0]), static_cast<int32_t>(instruction.immediate[1]),
                    static_cast<int32_t>(instruction.immediate[2]), static_cast<int32_t>(instruction.immediate[3]) };
            } else if (instruction.opcode == kDx9DefB) {
                m_boolDefs[reg.number] = instruction.immediate[0] != 0;
            }

            if (instruction.opcode != kDx9Dcl) {
                continue;
            }

            const Dx9Declaration& declaration = instruction.declaration;
            Declared declared;
            declared.usage = declaration.usage;
            declared.usageIndex = declaration.usageIndex;
            declared.writeMask = instruction.destination.writeMask;
            declared.centroid = (instruction.destination.resultModifier & 4) != 0;

            if (reg.type == Dx9RegisterType::Sampler) {
                if (reg.number >= RENDER_DX9_STAGES) {
                    return Refuse("a sampler above s15");
                }

                Sampler& sampler = m_samplers[reg.number];
                sampler.declared = true;

                switch (declaration.textureType) {
                    case 2: sampler.dim = spv::Dim::Dim2D; break;
                    case 3: sampler.dim = spv::Dim::Cube; break;
                    case 4: sampler.dim = spv::Dim::Dim3D; break;
                    default: return Refuse("a sampler of texture type " + std::to_string(declaration.textureType));
                }
            } else if (reg.type == Dx9RegisterType::Input) {
                // In SM2 pixel shaders (ps_2_0), dcl v# omits semantic tokens and refers to diffuse/specular colour.
                if (m_pixel && m_program.major < 3) {
                    declared.usage = kUsageColor;
                    declared.usageIndex = static_cast<uint8_t>(reg.number);
                }

                if (!DeclareInput(m_inputs, reg.number, declared, m_pixel ? "a pixel input of usage" : "a vertex input of usage")) {
                    return false;
                }
            } else if (reg.type == Dx9RegisterType::Address && m_pixel && m_program.major < 3) {
                declared.usage = kUsageTexcoord;
                declared.usageIndex = static_cast<uint8_t>(reg.number);

                if (!DeclareInput(m_texInputs, reg.number, declared, "a pixel texcoord input")) {
                    return false;
                }
            } else if (reg.type == Dx9RegisterType::Output && !m_pixel) {
                if (m_outputs.count(reg.number)) {
                    return Refuse("an output register declared twice (packed)");
                }

                if (declared.usage != kUsagePosition && declared.usage != kUsagePointSize && VaryingLocation(declared.usage, declared.usageIndex) < 0) {
                    return Refuse(Describe("a vertex output of usage", declared.usage, declared.usageIndex));
                }

                if ((declared.usage == kUsagePosition || declared.usage == kUsagePointSize) && declared.usageIndex != 0) {
                    return Refuse(Describe("a vertex output of usage", declared.usage, declared.usageIndex));
                }

                declared.variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 1));
                m_outputs[reg.number] = declared;
            } else if (reg.type == Dx9RegisterType::MiscType && m_pixel) {
                if (reg.number > 1) {
                    return Refuse("a pixel misc register above vFace");
                }
            } else {
                return Refuse("a declaration of register type " + std::to_string(static_cast<int>(reg.type)));
            }
        }

        return true;
    }

    bool Dx9Emitter::DeclareLegacyPixel() {
        const bool texRegisters = m_program.minor < 4;  // ps_1_1 to ps_1_3: t# is the set and the stage of its number
        const uint32_t sets = texRegisters ? 4 : 6;     // the reference's register counts

        auto color = [&](uint32_t number) {
            if (number >= 2) {
                return Refuse("a colour register above v1");
            }

            if (m_inputs.count(number)) {
                return true;
            }

            Declared declared;
            declared.usage = kUsageColor;
            declared.usageIndex = static_cast<uint8_t>(number);
            return DeclareInput(m_inputs, number, declared, "a pixel input of usage");
        };

        auto texcoord = [&](uint32_t number) {
            if (number >= sets) {
                return Refuse("a texture register above t" + std::to_string(sets - 1));
            }

            if (m_texInputs.count(number)) {
                return true;
            }

            Declared declared;
            declared.usage = kUsageTexcoord;
            declared.usageIndex = static_cast<uint8_t>(number);
            return DeclareInput(m_texInputs, number, declared, "a pixel texcoord input");
        };

        for (const Dx9Instruction& instruction : m_program.instructions) {
            const Dx9Register& destination = instruction.destination.reg;
            const bool texture = instruction.opcode == kDx9Tex || instruction.opcode == kDx9TexCoord || instruction.opcode == kDx9TexKill;

            // ps_1_1 to ps_1_3: the texture instructions name the set by their destination t#; ps_1_4's texkill may too.
            if ((texRegisters || instruction.opcode == kDx9TexKill) && texture && instruction.hasDestination &&
                    destination.type == Dx9RegisterType::Address && !texcoord(destination.number)) {
                return false;
            }

            // tex and texld sample the stage of their destination's number.
            if (instruction.opcode == kDx9Tex && instruction.hasDestination) {
                if (destination.number >= sets) {
                    return Refuse("a texture stage above " + std::to_string(sets - 1));
                }

                m_samplers[destination.number].declared = true;
                m_samplers[destination.number].dim = spv::Dim::Dim2D;
            }

            for (uint32_t i = 0; i < instruction.sourceCount; i++) {
                const Dx9Register& reg = instruction.sources[i].reg;

                if (reg.type == Dx9RegisterType::Input && !color(reg.number)) {
                    return false;
                }

                if (!texRegisters && reg.type == Dx9RegisterType::Address && !texcoord(reg.number)) {
                    return false;
                }
            }
        }

        return true;
    }

    void Dx9Emitter::LegacyPixelOutput() {
        const Id value = m_w.Op(spv::Op::OpLoad, m_vec4, { TempVariable(0) });
        const Id colour = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
        m_w.OpVoid(spv::Op::OpStore, { colour, m_w.Glsl(GLSLstd450FClamp, m_vec4, { value, Float4(0, 0, 0, 0), Float4(1, 1, 1, 1) }) });
        m_outputs[0].variable = colour;
    }

    Dx9Emitter::Id Dx9Emitter::LegacyTexcoord(uint32_t number) {
        const auto input = m_texInputs.find(number);

        if (input == m_texInputs.end()) {
            Refuse("a texture coordinate set not collected");
            return Float4(0, 0, 0, 0);
        }

        return m_w.Op(spv::Op::OpLoad, m_vec4, { input->second.variable });
    }

    Dx9Emitter::Id Dx9Emitter::TexRegister(uint32_t number) {
        Id& variable = m_texRegisters[number];

        if (!variable) {
            variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
        }

        return variable;
    }

    Dx9Emitter::Id Dx9Emitter::LegacyVertexOutput(const Dx9Register& reg) {
        Declared declared;

        if (reg.type == Dx9RegisterType::RastOut && reg.number <= 2) {
            declared.usage = reg.number == 0 ? kUsagePosition : reg.number == 1 ? kUsageFog : kUsagePointSize;
        } else if (reg.type == Dx9RegisterType::AttrOut && reg.number < 2) {
            declared.usage = kUsageColor;
            declared.usageIndex = static_cast<uint8_t>(reg.number);
        } else if (reg.type == Dx9RegisterType::Output && reg.number < 8) {
            declared.usage = kUsageTexcoord;
            declared.usageIndex = static_cast<uint8_t>(reg.number);
        } else {
            Refuse("a vs_2_0 output of register type " + std::to_string(static_cast<int>(reg.type)) + " number " + std::to_string(reg.number));
            return 0;
        }

        Declared& output = m_outputs[kLegacyOutputKey | RegisterKey(reg)];

        if (!output.variable) {
            declared.variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 1));
            output = declared;
        }

        return output.variable;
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

    void Dx9Emitter::AlphaTest(Id colour) {
        // The pixel word of Dx9Fixed.h: bit 0 the test, bits 1-3 D3DCMPFUNC minus 1, bits 4-11 the
        // reference. D3DCMPFUNC minus 1 is a mask of the outcomes that pass (1 less, 2 equal, 4
        // greater), so the test passes when the outcome's bit is in it.
        const Id field = m_w.Op(spv::Op::OpAccessChain, m_ptrPushUint, { m_push, m_w.ConstInt(3), m_w.ConstInt(RENDER_DX9_FIXED_WORD_PIXEL) });
        const Id word = m_w.Op(spv::Op::OpLoad, m_uint, { field });
        const Id enabled = m_w.Op(spv::Op::OpINotEqual, m_bool, { m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { word, m_w.ConstUint(RENDER_DX9_FIXED_ALPHA_TEST) }), m_w.ConstUint(0) });
        const Id func = m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { m_w.Op(spv::Op::OpShiftRightLogical, m_uint, { word, m_w.ConstUint(RENDER_DX9_FIXED_ALPHA_FUNC_SHIFT) }), m_w.ConstUint(7) });
        const Id reference = m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { m_w.Op(spv::Op::OpShiftRightLogical, m_uint, { word, m_w.ConstUint(RENDER_DX9_FIXED_ALPHA_REF_SHIFT) }), m_w.ConstUint(0xFF) });

        // The alpha rounded to 8 bits. Inferred: the hardware compared in 8-bit fixed point.
        const Id alpha = Component(m_w.Op(spv::Op::OpLoad, m_vec4, { colour }), 3);
        const Id clamped = m_w.Glsl(GLSLstd450FClamp, m_float, { alpha, m_w.ConstFloat(0), m_w.ConstFloat(1) });
        const Id rounded = m_w.Glsl(GLSLstd450Round, m_float, { m_w.Op(spv::Op::OpFMul, m_float, { clamped, m_w.ConstFloat(255) }) });
        const Id value = m_w.Op(spv::Op::OpConvertFToU, m_uint, { rounded });

        const Id less = m_w.Op(spv::Op::OpULessThan, m_bool, { value, reference });
        const Id equal = m_w.Op(spv::Op::OpIEqual, m_bool, { value, reference });
        const Id outcome = m_w.Op(spv::Op::OpSelect, m_uint, { less, m_w.ConstUint(1), m_w.Op(spv::Op::OpSelect, m_uint, { equal, m_w.ConstUint(2), m_w.ConstUint(4) }) });
        const Id passes = m_w.Op(spv::Op::OpINotEqual, m_bool, { m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { func, outcome }), m_w.ConstUint(0) });
        const Id fails = m_w.Op(spv::Op::OpLogicalAnd, m_bool, { enabled, m_w.Op(spv::Op::OpLogicalNot, m_bool, { passes }) });

        m_w.Capability(spv::Capability::DemoteToHelperInvocation);
        const Id kill = m_w.NewId();
        const Id merge = m_w.NewId();
        m_w.OpVoid(spv::Op::OpSelectionMerge, { merge, static_cast<uint32_t>(spv::SelectionControlMask::MaskNone) });
        m_w.OpVoid(spv::Op::OpBranchConditional, { fails, kill, merge });
        m_w.Label(kill);
        m_w.OpVoid(spv::Op::OpDemoteToHelperInvocation, {});
        m_w.OpVoid(spv::Op::OpBranch, { merge });
        m_w.Label(merge);
    }

    bool Dx9Emitter::DeclareInterface() {
        if (!m_pixel) {
            // Position (y turned to Vulkan's), point size, then every varying.
            const Id ptrOutVec4 = m_w.TypePointer(spv::StorageClass::Output, m_vec4);
            Id position = 0;
            Id pointSize = 0;
            Id varyings[RENDER_DX9_VARYINGS] = {};

            for (const auto& [number, declared] : m_outputs) {
                if (declared.usage == kUsagePosition) {
                    position = declared.variable;
                } else if (declared.usage == kUsagePointSize) {
                    pointSize = declared.variable;
                } else {
                    varyings[VaryingLocation(declared.usage, declared.usageIndex)] = declared.variable;
                }
            }

            if (!position) {
                return Refuse("a vertex program without a position");
            }

            const Id positionOut = m_w.GlobalVariable(ptrOutVec4, spv::StorageClass::Output);
            m_w.Decorate(positionOut, spv::Decoration::BuiltIn, { static_cast<uint32_t>(spv::BuiltIn::Position) });
            m_interface.push_back(positionOut);
            const Id value = m_w.Op(spv::Op::OpLoad, m_vec4, { position });
            const Id flipped = m_w.Op(spv::Op::OpFNegate, m_float, { Component(value, 1) });
            m_w.OpVoid(spv::Op::OpStore, { positionOut, m_w.Op(spv::Op::OpCompositeInsert, m_vec4, { flipped, value, 1 }) });

            if (pointSize) {
                const Id pointSizeOut = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::Output, m_float), spv::StorageClass::Output);
                m_w.Decorate(pointSizeOut, spv::Decoration::BuiltIn, { static_cast<uint32_t>(spv::BuiltIn::PointSize) });
                m_interface.push_back(pointSizeOut);
                m_w.OpVoid(spv::Op::OpStore, { pointSizeOut, Component(m_w.Op(spv::Op::OpLoad, m_vec4, { pointSize }), 0) });
                m_out.writesPointSize = true;
            }

            for (uint32_t location = 0; location < RENDER_DX9_VARYINGS; location++) {
                const Id out = m_w.GlobalVariable(ptrOutVec4, spv::StorageClass::Output);
                m_w.Decorate(out, spv::Decoration::Location, { location });
                m_interface.push_back(out);
                const Id written = varyings[location] ? m_w.Op(spv::Op::OpLoad, m_vec4, { varyings[location] }) : Float4(0, 0, 0, 1);
                m_w.OpVoid(spv::Op::OpStore, { out, written });
            }

            return true;
        }

        // Direct3D 9 runs its alpha test after a pixel program too: the key's pixel word says how (unless the module is
        // the one for the draws whose test is off, Dx9TranslateOptions::alphaTest).
        if (const auto colour = m_outputs.find(0); colour != m_outputs.end() && m_options.alphaTest) {
            AlphaTest(colour->second.variable);
        }

        const Id ptrOutVec4 = m_w.TypePointer(spv::StorageClass::Output, m_vec4);

        for (const auto& [number, declared] : m_outputs) {
            const Id out = m_w.GlobalVariable(ptrOutVec4, spv::StorageClass::Output);
            m_w.Decorate(out, spv::Decoration::Location, { number });
            m_interface.push_back(out);
            m_w.OpVoid(spv::Op::OpStore, { out, m_w.Op(spv::Op::OpLoad, m_vec4, { declared.variable }) });
            m_out.colorTargets |= 1u << number;
        }

        if (m_depthShadow) {
            const Id out = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::Output, m_float), spv::StorageClass::Output);
            m_w.Decorate(out, spv::Decoration::BuiltIn, { static_cast<uint32_t>(spv::BuiltIn::FragDepth) });
            m_interface.push_back(out);
            m_w.OpVoid(spv::Op::OpStore, { out, Component(m_w.Op(spv::Op::OpLoad, m_vec4, { m_depthShadow }), 0) });
            m_out.writesDepth = true;
        }

        return true;
    }

    void Dx9Emitter::EndMain() {
        m_w.OpVoid(spv::Op::OpReturn, {});
        m_w.EndFunction();
        m_w.EntryPoint(m_pixel ? spv::ExecutionModel::Fragment : spv::ExecutionModel::Vertex, m_main, "main", m_interface);

        if (m_pixel) {
            m_w.ExecutionMode(m_main, spv::ExecutionMode::OriginUpperLeft);

            if (m_out.writesDepth) {
                m_w.ExecutionMode(m_main, spv::ExecutionMode::DepthReplacing);
            }
        }
    }

    bool Dx9Emitter::EmitInstruction(const Dx9Instruction& instruction) {
        switch (instruction.opcode) {
            case kDx9Nop:
            case kDx9Dcl:
            case kDx9Def:
            case kDx9DefI:
            case kDx9DefB:
                return true;
            default:
                break;
        }

        // ps_1_4's phase marker: the registers carry over (Dx9Translate.hpp).
        if (instruction.opcode == kDx9Phase) {
            return m_legacyPixel ? true : Refuse("a phase marker outside ps_1_4");
        }

        if (instruction.predicated) {
            return Refuse("a predicated instruction");
        }

        if (instruction.coissue && !m_legacyPixel) {
            return Refuse("a co-issued instruction");
        }

        bool handled = false;
        bool ok = EmitArithmetic(instruction, handled);

        if (!handled) {
            ok = EmitFlow(instruction, handled);
        }

        if (!handled) {
            ok = EmitTexture(instruction, handled);
        }

        return handled ? ok : Refuse("an opcode the translator does not write");
    }

    Dx9Emitter::Id Dx9Emitter::Vector(uint32_t count) const {
        switch (count) {
            case 1: return m_float;
            case 2: return m_vec2;
            case 3: return m_vec3;
            default: return m_vec4;
        }
    }

    Dx9Emitter::Id Dx9Emitter::Splat(Id scalar) {
        return m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { scalar, scalar, scalar, scalar });
    }

    Dx9Emitter::Id Dx9Emitter::Component(Id vector, uint32_t component) {
        return m_w.Op(spv::Op::OpCompositeExtract, m_float, { vector, component });
    }

    Dx9Emitter::Id Dx9Emitter::Float4(float x, float y, float z, float w) {
        const Id parts[] = { m_w.ConstFloat(x), m_w.ConstFloat(y), m_w.ConstFloat(z), m_w.ConstFloat(w) };
        return m_w.ConstComposite(m_vec4, parts);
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

    Dx9Emitter::Id Dx9Emitter::LoadRegister(const Dx9Register& reg, const Dx9Source* relative, uint32_t offset) {
        if (relative && reg.type != Dx9RegisterType::Const) {
            Refuse("a relative address on a register other than c#");
            return Float4(0, 0, 0, 0);
        }

        if (m_useSnapshot && offset == 0) {
            const auto before = m_snapshot.find(RegisterKey(reg));

            if (before != m_snapshot.end()) {
                return before->second;
            }
        }

        switch (reg.type) {
            case Dx9RegisterType::Temp:
                return m_w.Op(spv::Op::OpLoad, m_vec4, { TempVariable(reg.number + offset) });

            case Dx9RegisterType::Const: {
                const Id value = FloatRegister(reg.number + offset, relative);

                // ps_1_x: constants range from -1 to +1 (the reference's table of ranges).
                return m_legacyPixel ? m_w.Glsl(GLSLstd450FClamp, m_vec4, { value, Float4(-1, -1, -1, -1), Float4(1, 1, 1, 1) }) : value;
            }

            case Dx9RegisterType::Input: {
                const auto input = m_inputs.find(reg.number + offset);

                if (input == m_inputs.end()) {
                    Refuse("an input read without a declaration");
                    return Float4(0, 0, 0, 0);
                }

                const Id value = m_w.Op(spv::Op::OpLoad, m_vec4, { input->second.variable });

                // ps_1_x: colour registers range from 0 to 1, their input being saturated (the reference).
                return m_legacyPixel ? m_w.Glsl(GLSLstd450FClamp, m_vec4, { value, Float4(0, 0, 0, 0), Float4(1, 1, 1, 1) }) : value;
            }

            case Dx9RegisterType::Address: {
                if (!m_pixel || m_program.major >= 3) {
                    break;
                }

                // ps_1_1 to ps_1_3: t# is a register the texture instructions write.
                if (m_legacyPixel && m_program.minor < 4) {
                    return m_w.Op(spv::Op::OpLoad, m_vec4, { TexRegister(reg.number + offset) });
                }

                const auto input = m_texInputs.find(reg.number + offset);

                if (input == m_texInputs.end()) {
                    Refuse("a pixel texcoord read without a declaration");
                    return Float4(0, 0, 0, 0);
                }

                return m_w.Op(spv::Op::OpLoad, m_vec4, { input->second.variable });
            }

            case Dx9RegisterType::MiscType: {
                if (!m_pixel || reg.number > 1) {
                    break;
                }

                if (reg.number == 0) {
                    // vPos: the pixel's position, its centre on whole numbers as Direct3D 9 places it.
                    if (!m_fragCoord) {
                        m_fragCoord = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::Input, m_vec4), spv::StorageClass::Input);
                        m_w.Decorate(m_fragCoord, spv::Decoration::BuiltIn, { static_cast<uint32_t>(spv::BuiltIn::FragCoord) });
                        m_interface.push_back(m_fragCoord);
                    }

                    const Id coord = m_w.Op(spv::Op::OpLoad, m_vec4, { m_fragCoord });
                    const Id x = m_w.Op(spv::Op::OpFSub, m_float, { Component(coord, 0), m_w.ConstFloat(0.5f) });
                    const Id y = m_w.Op(spv::Op::OpFSub, m_float, { Component(coord, 1), m_w.ConstFloat(0.5f) });
                    return m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { x, y, m_w.ConstFloat(0), m_w.ConstFloat(1) });
                }

                // vFace: positive for a front face, negative for a back face.
                if (!m_frontFacing) {
                    m_frontFacing = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::Input, m_bool), spv::StorageClass::Input);
                    m_w.Decorate(m_frontFacing, spv::Decoration::BuiltIn, { static_cast<uint32_t>(spv::BuiltIn::FrontFacing) });
                    m_interface.push_back(m_frontFacing);
                }

                const Id front = m_w.Op(spv::Op::OpLoad, m_bool, { m_frontFacing });
                return Splat(m_w.Op(spv::Op::OpSelect, m_float, { front, m_w.ConstFloat(1), m_w.ConstFloat(-1) }));
            }

            default:
                break;
        }

        Refuse("a source of register type " + std::to_string(static_cast<int>(reg.type)));
        return Float4(0, 0, 0, 0);
    }

    Dx9Emitter::Id Dx9Emitter::Read(const Dx9Source& source, uint32_t offset) {
        Id value = LoadRegister(source.reg, source.relative ? &source : nullptr, offset);

        if (source.swizzle != 0xE4) {
            value = m_w.Op(spv::Op::OpVectorShuffle, m_vec4, { value, value, source.swizzle & 3u, (source.swizzle >> 2) & 3u,
                (source.swizzle >> 4) & 3u, (source.swizzle >> 6) & 3u });
        }

        const Id one = Float4(1, 1, 1, 1);

        switch (source.modifier) {
            case kModNone:
                return value;
            case kModNegate:
                return m_w.Op(spv::Op::OpFNegate, m_vec4, { value });
            case kModBias:
            case kModBiasNegate: {
                const Id biased = m_w.Op(spv::Op::OpFSub, m_vec4, { value, Float4(0.5f, 0.5f, 0.5f, 0.5f) });
                return source.modifier == kModBias ? biased : m_w.Op(spv::Op::OpFNegate, m_vec4, { biased });
            }
            case kModSign:
            case kModSignNegate: {
                const Id doubled = m_w.Op(spv::Op::OpVectorTimesScalar, m_vec4, { value, m_w.ConstFloat(2) });
                const Id signedValue = m_w.Op(spv::Op::OpFSub, m_vec4, { doubled, one });
                return source.modifier == kModSign ? signedValue : m_w.Op(spv::Op::OpFNegate, m_vec4, { signedValue });
            }
            case kModComplement:
                return m_w.Op(spv::Op::OpFSub, m_vec4, { one, value });
            case kModX2:
            case kModX2Negate: {
                const Id doubled = m_w.Op(spv::Op::OpVectorTimesScalar, m_vec4, { value, m_w.ConstFloat(2) });
                return source.modifier == kModX2 ? doubled : m_w.Op(spv::Op::OpFNegate, m_vec4, { doubled });
            }
            case kModAbs:
                return m_w.Glsl(GLSLstd450FAbs, m_vec4, { value });
            case kModAbsNegate:
                return m_w.Op(spv::Op::OpFNegate, m_vec4, { m_w.Glsl(GLSLstd450FAbs, m_vec4, { value }) });
            default:
                Refuse("source modifier " + std::to_string(source.modifier));
                return value;
        }
    }

    Dx9Emitter::Id Dx9Emitter::ReadScalar(const Dx9Source& source) {
        return Component(Read(source), 0);
    }

    Dx9Emitter::Id Dx9Emitter::DestinationVariable(const Dx9Register& reg) {
        if (m_legacyVertex && (reg.type == Dx9RegisterType::RastOut || reg.type == Dx9RegisterType::AttrOut || reg.type == Dx9RegisterType::Output)) {
            return LegacyVertexOutput(reg);
        }

        switch (reg.type) {
            case Dx9RegisterType::Temp:
                return TempVariable(reg.number);

            case Dx9RegisterType::Address:
                if (m_legacyPixel && m_program.minor < 4) {
                    return TexRegister(reg.number);
                }

                break;

            case Dx9RegisterType::Output: {
                const auto output = m_outputs.find(reg.number);

                if (m_pixel || output == m_outputs.end()) {
                    Refuse("an output written without a declaration");
                    return 0;
                }

                return output->second.variable;
            }

            case Dx9RegisterType::ColorOut: {
                if (!m_pixel || reg.number > 3) {
                    break;
                }

                Declared& target = m_outputs[reg.number];

                if (!target.variable) {
                    target.variable = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
                }

                return target.variable;
            }

            case Dx9RegisterType::DepthOut: {
                if (!m_pixel) {
                    break;
                }

                if (!m_depthShadow) {
                    m_depthShadow = m_w.LocalVariable(m_ptrFunctionVec4, Float4(0, 0, 0, 0));
                }

                return m_depthShadow;
            }

            default:
                break;
        }

        Refuse("a destination of register type " + std::to_string(static_cast<int>(reg.type)));
        return 0;
    }

    bool Dx9Emitter::Write(const Dx9Destination& destination, Id value) {
        if (destination.relative) {
            return Refuse("a destination with a relative address");
        }

        if (destination.shift) {
            const float scale = destination.shift > 0 ? static_cast<float>(1 << destination.shift) : 1.0f / static_cast<float>(1 << -destination.shift);
            value = m_w.Op(spv::Op::OpVectorTimesScalar, m_vec4, { value, m_w.ConstFloat(scale) });
        }

        if (destination.resultModifier & 1) {
            value = m_w.Glsl(GLSLstd450FClamp, m_vec4, { value, Float4(0, 0, 0, 0), Float4(1, 1, 1, 1) });
        }

        const Id variable = DestinationVariable(destination.reg);

        if (!variable) {
            return false;
        }

        uint32_t mask = destination.writeMask;

        // vs_2_0's oFog and oPts are scalars: their x.
        if (m_legacyVertex && destination.reg.type == Dx9RegisterType::RastOut && destination.reg.number != 0) {
            mask = 1;
        }

        if (mask != 0xF) {
            // The components outside the mask keep their value: 0-3 pick the old one, 4-7 the new.
            const Id old = m_w.Op(spv::Op::OpLoad, m_vec4, { variable });
            value = m_w.Op(spv::Op::OpVectorShuffle, m_vec4, { old, value, (mask & 1) ? 4u : 0u, (mask & 2) ? 5u : 1u, (mask & 4) ? 6u : 2u, (mask & 8) ? 7u : 3u });
        }

        m_w.OpVoid(spv::Op::OpStore, { variable, value });
        return m_error.empty();
    }

    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error) {
        return TranslateDx9(program, translation, error, Dx9TranslateOptions{});
    }

    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error, const Dx9TranslateOptions& options) {
        Dx9Emitter emitter(program, translation, options);
        return emitter.Run(error);
    }

} // namespace wxl::vulkan::render::legacy
