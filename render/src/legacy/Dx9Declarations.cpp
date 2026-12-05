// The translator's interface (Dx9Emitter.hpp): the declarations collected before the instructions, the inputs and
// outputs by their meaning, the alpha test and the module's interface variables.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"
#include "legacy/Dx9EmitterInternal.hpp"

namespace wxl::vulkan::render::legacy {

    using namespace detail;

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

        // vs_2_0's output registers without dcl (the "Registers" page for vs_2_0): their key among the declared outputs, above any o#.
        constexpr uint32_t kLegacyOutputKey = 0x1000000;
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

} // namespace wxl::vulkan::render::legacy
