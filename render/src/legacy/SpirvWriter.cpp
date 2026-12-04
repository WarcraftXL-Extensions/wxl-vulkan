// Writing a SPIR-V module (SpirvWriter.hpp).

#include "wxl/vulkan/render/legacy/SpirvWriter.hpp"

#include <bit>

namespace wxl::vulkan::render::legacy {

    SpirvWriter::SpirvWriter(uint32_t version) : m_version(version) {
    }

    void SpirvWriter::Put(Words& section, spv::Op opcode, std::span<const uint32_t> operands) {
        const uint32_t count = static_cast<uint32_t>(operands.size()) + 1;
        section.push_back((count << spv::WordCountShift) | static_cast<uint32_t>(opcode));
        section.insert(section.end(), operands.begin(), operands.end());
    }

    // A literal string: UTF-8, nul-terminated, padded with nuls to a whole number of words.
    void SpirvWriter::PutString(Words& words, std::string_view text) {
        const size_t count = text.size() / 4 + 1;
        const size_t first = words.size();
        words.resize(first + count, 0);

        for (size_t i = 0; i < text.size(); i++) {
            words[first + i / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(text[i])) << (8 * (i % 4));
        }
    }

    SpirvWriter::Id SpirvWriter::Shared(spv::Op opcode, std::initializer_list<uint32_t> operands, bool hasResultType) {
        return Shared(opcode, std::span<const uint32_t>(operands.begin(), operands.size()), hasResultType);
    }

    SpirvWriter::Id SpirvWriter::Shared(spv::Op opcode, std::span<const uint32_t> operands, bool hasResultType) {
        Words key;
        key.reserve(operands.size() + 1);
        key.push_back(static_cast<uint32_t>(opcode));
        key.insert(key.end(), operands.begin(), operands.end());
        const auto found = m_shared.find(key);

        if (found != m_shared.end()) {
            return found->second;
        }

        // The result id follows the result type when there is one.
        const Id id = NewId();
        Words words;
        words.reserve(operands.size() + 1);

        if (hasResultType) {
            words.push_back(operands[0]);
            words.push_back(id);
            words.insert(words.end(), operands.begin() + 1, operands.end());
        } else {
            words.push_back(id);
            words.insert(words.end(), operands.begin(), operands.end());
        }

        Put(m_globals, opcode, words);
        m_shared.emplace(std::move(key), id);
        return id;
    }

    void SpirvWriter::Capability(spv::Capability capability) {
        for (const spv::Capability known : m_capabilityList) {
            if (known == capability) {
                return;
            }
        }

        m_capabilityList.push_back(capability);
        const uint32_t operand = static_cast<uint32_t>(capability);
        Put(m_capabilities, spv::Op::OpCapability, { &operand, 1 });
    }

    SpirvWriter::Id SpirvWriter::Glsl450() {
        if (!m_glsl) {
            m_glsl = NewId();
            Words words = { m_glsl };
            PutString(words, "GLSL.std.450");
            Put(m_imports, spv::Op::OpExtInstImport, words);
        }

        return m_glsl;
    }

    void SpirvWriter::MemoryModel(spv::AddressingModel addressing, spv::MemoryModel memory) {
        m_memoryModel.clear();
        const uint32_t operands[] = { static_cast<uint32_t>(addressing), static_cast<uint32_t>(memory) };
        Put(m_memoryModel, spv::Op::OpMemoryModel, operands);
    }

    void SpirvWriter::EntryPoint(spv::ExecutionModel model, Id function, std::string_view name, std::span<const Id> interface) {
        Words words = { static_cast<uint32_t>(model), function };
        PutString(words, name);
        words.insert(words.end(), interface.begin(), interface.end());
        Put(m_entryPoints, spv::Op::OpEntryPoint, words);
    }

    void SpirvWriter::ExecutionMode(Id function, spv::ExecutionMode mode, std::initializer_list<uint32_t> literals) {
        Words words = { function, static_cast<uint32_t>(mode) };
        words.insert(words.end(), literals.begin(), literals.end());
        Put(m_executionModes, spv::Op::OpExecutionMode, words);
    }

    void SpirvWriter::Name(Id id, std::string_view name) {
        Words words = { id };
        PutString(words, name);
        Put(m_names, spv::Op::OpName, words);
    }

    void SpirvWriter::Decorate(Id id, spv::Decoration decoration, std::initializer_list<uint32_t> literals) {
        Words words = { id, static_cast<uint32_t>(decoration) };
        words.insert(words.end(), literals.begin(), literals.end());
        Put(m_decorations, spv::Op::OpDecorate, words);
    }

    void SpirvWriter::MemberDecorate(Id structure, uint32_t member, spv::Decoration decoration, std::initializer_list<uint32_t> literals) {
        Words words = { structure, member, static_cast<uint32_t>(decoration) };
        words.insert(words.end(), literals.begin(), literals.end());
        Put(m_decorations, spv::Op::OpMemberDecorate, words);
    }

    SpirvWriter::Id SpirvWriter::TypeVoid() {
        return Shared(spv::Op::OpTypeVoid, {}, false);
    }

    SpirvWriter::Id SpirvWriter::TypeBool() {
        return Shared(spv::Op::OpTypeBool, {}, false);
    }

    SpirvWriter::Id SpirvWriter::TypeFloat() {
        return Shared(spv::Op::OpTypeFloat, { 32 }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeInt(bool isSigned) {
        return Shared(spv::Op::OpTypeInt, { 32, isSigned ? 1u : 0u }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeVector(Id component, uint32_t count) {
        return Shared(spv::Op::OpTypeVector, { component, count }, false);
    }

    SpirvWriter::Id SpirvWriter::TypePointer(spv::StorageClass storage, Id pointee) {
        return Shared(spv::Op::OpTypePointer, { static_cast<uint32_t>(storage), pointee }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeFunction(Id result) {
        return Shared(spv::Op::OpTypeFunction, { result }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeImage(spv::Dim dim) {
        // Sampled type, dim, depth 0, arrayed 0, multisampled 0, sampled 1 (with a sampler), format unknown.
        return Shared(spv::Op::OpTypeImage, { TypeFloat(), static_cast<uint32_t>(dim), 0, 0, 0, 1, static_cast<uint32_t>(spv::ImageFormat::Unknown) }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeDepthImage(spv::Dim dim) {
        return Shared(spv::Op::OpTypeImage, { TypeFloat(), static_cast<uint32_t>(dim), 1, 0, 0, 1, static_cast<uint32_t>(spv::ImageFormat::Unknown) }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeSampler() {
        return Shared(spv::Op::OpTypeSampler, {}, false);
    }

    SpirvWriter::Id SpirvWriter::TypeSampledImage(Id image) {
        return Shared(spv::Op::OpTypeSampledImage, { image }, false);
    }

    SpirvWriter::Id SpirvWriter::TypeArray(Id element, uint32_t length) {
        const Id lengthId = ConstUint(length);
        const Id id = NewId();
        const uint32_t operands[] = { id, element, lengthId };
        Put(m_globals, spv::Op::OpTypeArray, operands);
        return id;
    }

    SpirvWriter::Id SpirvWriter::TypeRuntimeArray(Id element) {
        const Id id = NewId();
        const uint32_t operands[] = { id, element };
        Put(m_globals, spv::Op::OpTypeRuntimeArray, operands);
        return id;
    }

    SpirvWriter::Id SpirvWriter::TypeStruct(std::initializer_list<Id> members) {
        const Id id = NewId();
        Words words = { id };
        words.insert(words.end(), members.begin(), members.end());
        Put(m_globals, spv::Op::OpTypeStruct, words);
        return id;
    }

    SpirvWriter::Id SpirvWriter::ConstFloat(float value) {
        return Shared(spv::Op::OpConstant, { TypeFloat(), std::bit_cast<uint32_t>(value) }, true);
    }

    SpirvWriter::Id SpirvWriter::ConstInt(int32_t value) {
        return Shared(spv::Op::OpConstant, { TypeInt(true), static_cast<uint32_t>(value) }, true);
    }

    SpirvWriter::Id SpirvWriter::ConstUint(uint32_t value) {
        return Shared(spv::Op::OpConstant, { TypeInt(false), value }, true);
    }

    SpirvWriter::Id SpirvWriter::ConstBool(bool value) {
        return Shared(value ? spv::Op::OpConstantTrue : spv::Op::OpConstantFalse, { TypeBool() }, true);
    }

    SpirvWriter::Id SpirvWriter::ConstComposite(Id type, std::span<const Id> parts) {
        Words operands = { type };
        operands.insert(operands.end(), parts.begin(), parts.end());
        return Shared(spv::Op::OpConstantComposite, operands, true);
    }

    SpirvWriter::Id SpirvWriter::ConstNull(Id type) {
        return Shared(spv::Op::OpConstantNull, { type }, true);
    }

    SpirvWriter::Id SpirvWriter::GlobalVariable(Id pointerType, spv::StorageClass storage, Id initializer) {
        const Id id = NewId();
        Words words = { pointerType, id, static_cast<uint32_t>(storage) };

        if (initializer) {
            words.push_back(initializer);
        }

        Put(m_globals, spv::Op::OpVariable, words);
        return id;
    }

    SpirvWriter::Id SpirvWriter::BeginFunction(Id resultType, Id functionType) {
        const Id id = NewId();
        const uint32_t operands[] = { resultType, id, static_cast<uint32_t>(spv::FunctionControlMask::MaskNone), functionType };
        m_head.clear();
        m_locals.clear();
        m_body.clear();
        Put(m_head, spv::Op::OpFunction, operands);
        const uint32_t label = NewId();
        Put(m_head, spv::Op::OpLabel, { &label, 1 });
        return id;
    }

    SpirvWriter::Id SpirvWriter::LocalVariable(Id pointerType, Id initializer) {
        const Id id = NewId();
        Words words = { pointerType, id, static_cast<uint32_t>(spv::StorageClass::Function) };

        if (initializer) {
            words.push_back(initializer);
        }

        Put(m_locals, spv::Op::OpVariable, words);
        return id;
    }

    void SpirvWriter::Label(Id label) {
        Put(m_body, spv::Op::OpLabel, { &label, 1 });
    }

    void SpirvWriter::EndFunction() {
        m_functions.insert(m_functions.end(), m_head.begin(), m_head.end());
        m_functions.insert(m_functions.end(), m_locals.begin(), m_locals.end());
        m_functions.insert(m_functions.end(), m_body.begin(), m_body.end());
        Put(m_functions, spv::Op::OpFunctionEnd, {});
        m_head.clear();
        m_locals.clear();
        m_body.clear();
    }

    SpirvWriter::Id SpirvWriter::Op(spv::Op opcode, Id resultType, std::initializer_list<uint32_t> operands) {
        return Op(opcode, resultType, std::span<const uint32_t>(operands.begin(), operands.size()));
    }

    SpirvWriter::Id SpirvWriter::Op(spv::Op opcode, Id resultType, std::span<const uint32_t> operands) {
        const Id id = NewId();
        m_body.push_back(static_cast<uint32_t>((operands.size() + 3) << spv::WordCountShift) | static_cast<uint32_t>(opcode));
        m_body.push_back(resultType);
        m_body.push_back(id);
        m_body.insert(m_body.end(), operands.begin(), operands.end());
        return id;
    }

    void SpirvWriter::OpVoid(spv::Op opcode, std::initializer_list<uint32_t> operands) {
        Put(m_body, opcode, std::span<const uint32_t>(operands.begin(), operands.size()));
    }

    void SpirvWriter::OpVoid(spv::Op opcode, std::span<const uint32_t> operands) {
        Put(m_body, opcode, operands);
    }

    SpirvWriter::Id SpirvWriter::Glsl(GLSLstd450 instruction, Id resultType, std::initializer_list<Id> operands) {
        Words words = { Glsl450(), static_cast<uint32_t>(instruction) };
        words.insert(words.end(), operands.begin(), operands.end());
        return Op(spv::Op::OpExtInst, resultType, words);
    }

    std::vector<uint32_t> SpirvWriter::Finish() {
        // Header: magic, version, generator (0: none registered), bound, schema.
        Words module = { spv::MagicNumber, m_version, 0, m_bound, 0 };

        for (const Words* section : { &m_capabilities, &m_imports, &m_memoryModel, &m_entryPoints, &m_executionModes, &m_names, &m_decorations, &m_globals, &m_functions }) {
            module.insert(module.end(), section->begin(), section->end());
        }

        return module;
    }

} // namespace wxl::vulkan::render::legacy
