// A SPIR-V module writer: ids, the sections of a module in the order the specification lays them out
// (capabilities, extended instruction imports, memory model, entry points, execution modes, names,
// decorations, types, constants and global variables, functions), and the instructions of one
// function at a time.
//
// Types without a layout (scalars, vectors, pointers, function types, images, samplers) and constants
// are made once and shared, as the specification asks of non-aggregate types. Arrays and structures
// are made anew on each call, since they carry their own layout decorations.
//
// Written after the SPIR-V specification (version 1.6, "Logical Layout of a Module" and "Binary
// Form"). It checks nothing: the caller validates its modules (spirv-val, or the corpus tool).

#ifndef RENDER_LEGACY_SPIRVWRITER_HPP
#define RENDER_LEGACY_SPIRVWRITER_HPP

#include <cstdint>
#include <initializer_list>
#include <map>
#include <span>
#include <string_view>
#include <vector>
#include "spirv/unified1/GLSL.std.450.h"
#include "spirv/unified1/spirv.hpp11"

namespace wxl::vulkan::render::legacy {

    class SpirvWriter {
        public:
        using Id = uint32_t;

        /// @p version is the SPIR-V version word (0x00010600 for 1.6, what Vulkan 1.3 reads).
        explicit SpirvWriter(uint32_t version = 0x00010600);

        Id NewId() {
            return m_bound++;
        }

        // --- Module sections ------------------------------------------------------------------------------
        void Capability(spv::Capability capability);
        /// The GLSL.std.450 extended instructions, imported on first use.
        Id Glsl450();
        void MemoryModel(spv::AddressingModel addressing, spv::MemoryModel memory);
        void EntryPoint(spv::ExecutionModel model, Id function, std::string_view name, std::span<const Id> interface);
        void ExecutionMode(Id function, spv::ExecutionMode mode, std::initializer_list<uint32_t> literals = {});
        void Name(Id id, std::string_view name);
        void Decorate(Id id, spv::Decoration decoration, std::initializer_list<uint32_t> literals = {});
        void MemberDecorate(Id structure, uint32_t member, spv::Decoration decoration, std::initializer_list<uint32_t> literals = {});

        // --- Types ----------------------------------------------------------------------------------------
        Id TypeVoid();
        Id TypeBool();
        Id TypeFloat();
        Id TypeInt(bool isSigned);
        Id TypeVector(Id component, uint32_t count);
        Id TypePointer(spv::StorageClass storage, Id pointee);
        /// A function type with no parameters.
        Id TypeFunction(Id result);
        /// A sampled float image, neither arrayed, multisampled nor depth, of an unknown format.
        Id TypeImage(spv::Dim dim);
        Id TypeDepthImage(spv::Dim dim);  ///< depth 1: an image read with a depth comparison
        Id TypeSampler();
        Id TypeSampledImage(Id image);
        /// New on each call: the caller decorates its ArrayStride.
        Id TypeArray(Id element, uint32_t length);
        Id TypeRuntimeArray(Id element);
        /// New on each call: the caller decorates its members.
        Id TypeStruct(std::initializer_list<Id> members);

        // --- Constants --------------------------------------------------------------------------------------
        Id ConstFloat(float value);
        Id ConstInt(int32_t value);
        Id ConstUint(uint32_t value);
        Id ConstBool(bool value);
        Id ConstComposite(Id type, std::span<const Id> parts);
        Id ConstNull(Id type);

        /// A global variable (any storage class but Function), with an optional initializer.
        Id GlobalVariable(Id pointerType, spv::StorageClass storage, Id initializer = 0);

        // --- Functions ----------------------------------------------------------------------------------------
        /// Opens a function with no parameters and its first block. Returns the function's id.
        Id BeginFunction(Id resultType, Id functionType);
        /// A Function variable: it goes to the head of the first block, wherever it is asked for.
        Id LocalVariable(Id pointerType, Id initializer = 0);
        /// Opens the block @p label. The caller has ended the block before it with a branch, a return or
        /// an unreachable.
        void Label(Id label);
        void EndFunction();

        /// An instruction with a result: returns its id.
        Id Op(spv::Op opcode, Id resultType, std::initializer_list<uint32_t> operands);
        Id Op(spv::Op opcode, Id resultType, std::span<const uint32_t> operands);
        /// An instruction without a result.
        void OpVoid(spv::Op opcode, std::initializer_list<uint32_t> operands);
        void OpVoid(spv::Op opcode, std::span<const uint32_t> operands);
        /// A GLSL.std.450 extended instruction.
        Id Glsl(GLSLstd450 instruction, Id resultType, std::initializer_list<Id> operands);

        /// The module's words, header first. The writer can be used no more after.
        std::vector<uint32_t> Finish();

        private:
        using Words = std::vector<uint32_t>;

        static void Put(Words& section, spv::Op opcode, std::span<const uint32_t> operands);
        static void PutString(Words& words, std::string_view text);
        /// The type or constant for @p key (opcode then operands, result type first), made once.
        Id Shared(spv::Op opcode, std::initializer_list<uint32_t> operands, bool hasResultType);
        Id Shared(spv::Op opcode, std::span<const uint32_t> operands, bool hasResultType);

        uint32_t m_version;
        Id m_bound = 1;
        Id m_glsl = 0;
        Words m_capabilities;
        Words m_imports;
        Words m_memoryModel;
        Words m_entryPoints;
        Words m_executionModes;
        Words m_names;
        Words m_decorations;
        Words m_globals; ///< types, constants and global variables, in the order they were asked for
        Words m_functions;
        Words m_head;    ///< the open function's OpFunction and first label
        Words m_locals;  ///< its Function variables
        Words m_body;    ///< and the rest of it
        std::map<Words, Id> m_shared;
        std::vector<spv::Capability> m_capabilityList;
    };

} // namespace wxl::vulkan::render::legacy

#endif
