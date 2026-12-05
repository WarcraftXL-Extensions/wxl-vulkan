// The translator's module (Dx9Emitter.hpp): the run over the instructions, the types, the entry point and the
// dispatch of each instruction to its emitter.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"

namespace wxl::vulkan::render::legacy {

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

    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error) {
        return TranslateDx9(program, translation, error, Dx9TranslateOptions{});
    }

    bool TranslateDx9(const Dx9Program& program, Dx9Translation& translation, std::string* error, const Dx9TranslateOptions& options) {
        Dx9Emitter emitter(program, translation, options);
        return emitter.Run(error);
    }

} // namespace wxl::vulkan::render::legacy
