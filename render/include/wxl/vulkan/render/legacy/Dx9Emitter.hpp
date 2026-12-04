// Private to the translator (Dx9Translate.hpp): the state of one translation and the pieces that write
// it, split by subject over Dx9Emitter.cpp (interface, registers, operands), Dx9Arithmetic.cpp,
// Dx9Flow.cpp (if, loop, rep, break) and Dx9Texture.cpp (sampling and texkill).

#ifndef RENDER_LEGACY_DX9EMITTER_HPP
#define RENDER_LEGACY_DX9EMITTER_HPP

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "wxl/vulkan/render/legacy/Dx9Fixed.h"
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"
#include "wxl/vulkan/render/legacy/SpirvWriter.hpp"

namespace wxl::vulkan::render::legacy {

    class Dx9Emitter {
        public:
        using Id = SpirvWriter::Id;

        Dx9Emitter(const Dx9Program& program, Dx9Translation& translation, const Dx9TranslateOptions& options = {});

        bool Run(std::string* error);

        private:
        /// A register the program declares (dcl): its meaning and the variable that holds it.
        struct Declared {
            uint8_t usage = 0;
            uint8_t usageIndex = 0;
            uint8_t writeMask = 0xF;
            bool centroid = false;
            Id variable = 0; ///< an Input variable, or the Function shadow of an output
        };

        struct Sampler {
            spv::Dim dim = spv::Dim::Dim2D;
            bool declared = false;
        };

        /// An open if or loop.
        struct Construct {
            bool loop = false;
            bool hasElse = false;
            Id merge = 0;
            Id otherwise = 0;    ///< an if's else block
            Id header = 0;       ///< a loop's header
            Id continueBlock = 0;
            Id counter = 0;      ///< a loop's iteration count, a Function int
            Id count = 0;        ///< how many iterations it makes
            Id step = 0;         ///< loop: what aL adds each iteration
            Id loopRegister = 0; ///< loop: its aL, a Function int; 0 for rep
        };

        bool Refuse(const std::string& why);

        bool DeclareInput(std::map<uint32_t, Declared>& table, uint32_t number, Declared declared, const char* kind);
        /// ps_1_x declares nothing: its colour inputs, texture coordinates and stages, from what its instructions use.
        bool DeclareLegacyPixel();
        /// ps_1_x: r0 at the end, saturated, is the colour of target 0.
        void LegacyPixelOutput();
        /// ps_1_x: texture coordinate set @p number, as the varying holds it.
        Id LegacyTexcoord(uint32_t number);
        /// ps_1_1 to ps_1_3: the read-write texture register t@p number.
        Id TexRegister(uint32_t number);
        /// vs_2_0: the shadow of oPos, oFog, oPts, oD# or oT#, made at its first write.
        Id LegacyVertexOutput(const Dx9Register& reg);
        /// ps_1_x co-issue: the registers @p second reads that @p first writes, loaded before @p first runs.
        void SnapshotForPair(const Dx9Instruction& first, const Dx9Instruction& second);
        // Dx9Emitter.cpp: the module, the interface, the registers and the operands.
        void DeclareTypes();
        bool CollectDeclarations();
        void AlphaTest(Id colour);
        bool DeclareInterface();
        void BeginMain();
        void EndMain();
        bool EmitInstruction(const Dx9Instruction& instruction);

        Id Vector(uint32_t count) const;
        Id Splat(Id scalar);
        Id Component(Id vector, uint32_t component);
        Id Float4(float x, float y, float z, float w);
        /// The register file of this stage, loaded once at the head of the function.
        Id RegisterFile();
        Id FloatRegister(uint32_t number, const Dx9Source* relative);
        Id IntRegister(uint32_t number);
        Id BoolRegister(uint32_t number);
        Id TempVariable(uint32_t number);
        Id AddressVariable();
        /// The register's value as a float4, before swizzle and modifier.
        Id LoadRegister(const Dx9Register& reg, const Dx9Source* relative, uint32_t offset);
        /// A source: its register (plus @p offset rows, for the matrix instructions), swizzled, modified.
        Id Read(const Dx9Source& source, uint32_t offset = 0);
        /// The first component of a source, swizzled and modified.
        Id ReadScalar(const Dx9Source& source);
        /// Writes @p value (a float4) through the destination's shift, saturation and mask.
        bool Write(const Dx9Destination& destination, Id value);
        Id DestinationVariable(const Dx9Register& reg);
        /// The innermost loop's aL, or 0 outside a loop.
        Id LoopRegister() const;

        // Dx9Arithmetic.cpp
        bool EmitArithmetic(const Dx9Instruction& instruction, bool& handled);
        Id SafeReciprocal(Id x);
        Id SafeInverseSqrt(Id x);
        Id SafeLog2(Id x);
        Id Dot(const Dx9Source& a, const Dx9Source& b, uint32_t components, uint32_t offset = 0);

        // Dx9Flow.cpp
        bool EmitFlow(const Dx9Instruction& instruction, bool& handled);
        Id Compare(uint8_t control, Id a, Id b);
        void OpenIf(Id condition);
        void Break(Id condition);

        // Dx9Texture.cpp
        bool EmitTexture(const Dx9Instruction& instruction, bool& handled);
        Id Sample(uint32_t stage, Id coordinate, uint32_t kind, Id extraA, Id extraB);
        /// ps_1_x: tex and texcoord (ps_1_1 to ps_1_3), texld and texcrd (ps_1_4).
        bool EmitLegacyTexture(const Dx9Instruction& instruction);

        const Dx9Program& m_program;
        Dx9Translation& m_out;
        SpirvWriter m_w;
        std::string m_error;
        bool m_pixel = false;
        bool m_legacyPixel = false;  ///< ps_1_1 to ps_1_4
        bool m_legacyVertex = false; ///< vs_2_0
        Dx9TranslateOptions m_options;

        Id m_void = 0, m_bool = 0, m_float = 0, m_int = 0, m_uint = 0;
        Id m_vec2 = 0, m_vec3 = 0, m_vec4 = 0, m_ivec4 = 0, m_bvec4 = 0;
        Id m_ptrFunctionVec4 = 0, m_ptrFunctionInt = 0, m_ptrFunctionIVec4 = 0;
        Id m_main = 0;
        Id m_push = 0;
        Id m_pushRegisterType = 0;  ///< the PhysicalStorageBuffer pointer to a register file
        Id m_ptrPushPointer = 0;
        Id m_ptrPushUint = 0;
        Id m_ptrFileVec4 = 0, m_ptrFileIVec4 = 0, m_ptrFileUint = 0;
        Id m_registerFile = 0;
        Id m_address = 0;
        std::map<uint32_t, Id> m_temps;
        std::vector<Id> m_interface;

        std::map<uint32_t, std::array<uint32_t, 4>> m_floatDefs; ///< def c#
        std::map<uint32_t, std::array<int32_t, 4>> m_intDefs;    ///< defi i#
        std::map<uint32_t, bool> m_boolDefs;                     ///< defb b#
        std::map<uint32_t, Declared> m_inputs;     ///< v#
        std::map<uint32_t, Declared> m_texInputs;  ///< ps_2_0 t# (Dx9RegisterType::Address)
        std::map<uint32_t, Declared> m_outputs;    ///< vertex o#; pixel oC# (usage unused)
        Id m_depthShadow = 0;  ///< pixel oDepth
        Id m_misc[2] = {};     ///< pixel vPos, vFace as float4
        Id m_fragCoord = 0, m_frontFacing = 0;
        std::array<Sampler, RENDER_DX9_STAGES> m_samplers{};
        Id m_images[3] = {};   ///< the bindless array as 2D, cube and 3D images
        Id m_imageTypes[3] = {};
        Id m_samplerArray = 0;
        Id m_depthImages = 0;     ///< the bindless array as 2D depth images (binding 0 again), read with a comparison
        Id m_depthImageType = 0;
        std::vector<Construct> m_constructs;
        std::map<uint32_t, Id> m_texRegisters; ///< ps_1_1 to ps_1_3: t# as read-write registers
        std::map<uint32_t, Id> m_snapshot;     ///< co-issue: (type << 16 | number) -> its value before the pair
        bool m_useSnapshot = false;            ///< reading the second instruction of a pair
    };

} // namespace wxl::vulkan::render::legacy

#endif
