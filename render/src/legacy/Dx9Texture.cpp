// The translator's texture instructions (Dx9Emitter.hpp): texld (and its projected and biased
// forms), texldl, texldd and texkill.
//
// Stage s is the word Dx9Push::stages[s]: its image slot indexes the bindless images as the
// dimension the program declared (dcl_2d, dcl_cube, dcl_volume), its sampler slot the samplers.
// The result is swizzled by the sampler operand's swizzle, as shader model 3 allows.
//
// A 2D stage whose sampler slot carries RENDER_DX9_SAMPLER_COMPARE holds a depth texture: as D3D9
// reads a D24X8 texture (hardware shadow map), the read is a depth comparison of the coordinate's z
// (over its w for texldp) with the stored depth, through the slot's comparison sampler (filtered
// over 2x2 when linear: PCF), the result in the four components.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"

namespace wxl::vulkan::render::legacy {

    namespace {
        // How a texture is read.
        enum SampleKind : uint32_t {
            kImplicit = 0,  ///< texld
            kProjected = 1, ///< texldp: the coordinate over its w
            kBias = 2,      ///< texldb: w is a level of detail bias
            kLod = 3,       ///< texldl: w is the level of detail
            kGrad = 4,      ///< texldd: two more sources, the derivatives
        };

        uint32_t DimIndex(spv::Dim dim) {
            return dim == spv::Dim::Cube ? 1 : dim == spv::Dim::Dim3D ? 2 : 0;
        }

        // D3DSHADER_PARAM_SRCMOD_TYPE of ps_1_4's texld and texcrd sources.
        constexpr uint8_t kModNone = 0;
        constexpr uint8_t kModDivideZ = 9;
        constexpr uint8_t kModDivideW = 10;
    }

    bool Dx9Emitter::EmitLegacyTexture(const Dx9Instruction& instruction) {
        const Dx9Destination& d = instruction.destination;
        const uint32_t number = d.reg.number;
        const bool sample = instruction.opcode == kDx9Tex;

        if (m_program.minor < 4) {
            // tex tN: stage N at set N; texcoord tN: set N's (x, y, z) clamped to 0..1, w 1 (reference page: texcoord, ps).
            if (d.reg.type != Dx9RegisterType::Address || number >= 4 || instruction.sourceCount != 0) {
                return Refuse("a ps_1_x texture instruction that does not name t0-t3");
            }

            const Id coordinate = LegacyTexcoord(number);

            if (sample) {
                return Write(d, Sample(number, coordinate, kImplicit, 0, 0));
            }

            const Id clamped = m_w.Glsl(GLSLstd450FClamp, m_vec4, { coordinate, Float4(0, 0, 0, 0), Float4(1, 1, 1, 1) });
            return Write(d, m_w.Op(spv::Op::OpCompositeInsert, m_vec4, { m_w.ConstFloat(1), clamped, 3 }));
        }

        // texld rN, src: stage N at src (t# or r#); texcrd rN, src: src as data (reference pages: texld, ps_1_4; texcrd, ps).
        if (d.reg.type != Dx9RegisterType::Temp || number >= 6 || instruction.sourceCount != 1) {
            return Refuse("a ps_1_4 texld or texcrd that does not write r0-r5 from one source");
        }

        Dx9Source source = instruction.sources[0];
        const uint8_t modifier = source.modifier;

        if (modifier != kModNone && modifier != kModDivideZ && modifier != kModDivideW) {
            return Refuse("a texld or texcrd source modifier " + std::to_string(modifier));
        }

        source.modifier = kModNone;
        Id coordinate = Read(source);

        if (modifier != kModNone) {
            // x and y over z (_dz) or w (_dw) of the swizzled source; z and w kept (inferred: undefined by the reference).
            const Id divisor = Component(coordinate, modifier == kModDivideZ ? 2 : 3);
            const Id inverse = m_w.Op(spv::Op::OpFDiv, m_float, { m_w.ConstFloat(1), divisor });
            const Id x = m_w.Op(spv::Op::OpFMul, m_float, { Component(coordinate, 0), inverse });
            const Id y = m_w.Op(spv::Op::OpFMul, m_float, { Component(coordinate, 1), inverse });
            coordinate = m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { x, y, Component(coordinate, 2), Component(coordinate, 3) });
        }

        return Write(d, sample ? Sample(number, coordinate, kImplicit, 0, 0) : coordinate);
    }

    Dx9Emitter::Id Dx9Emitter::Sample(uint32_t stage, Id coordinate, uint32_t kind, Id extraA, Id extraB) {
        const spv::Dim dim = m_samplers[stage].dim;
        const uint32_t which = DimIndex(dim);
        m_out.samplers |= 1u << stage;
        m_out.cubeSamplers |= dim == spv::Dim::Cube ? 1u << stage : 0;
        m_out.volumeSamplers |= dim == spv::Dim::Dim3D ? 1u << stage : 0;

        // The bindless arrays, declared on first use: set 0, binding 0 the images, binding 1 the samplers.
        if (!m_images[which]) {
            m_w.Capability(spv::Capability::RuntimeDescriptorArray);
            m_imageTypes[which] = m_w.TypeImage(dim);
            const Id array = m_w.TypeRuntimeArray(m_imageTypes[which]);
            m_images[which] = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
            m_w.Decorate(m_images[which], spv::Decoration::DescriptorSet, { 0 });
            m_w.Decorate(m_images[which], spv::Decoration::Binding, { 0 });
            m_interface.push_back(m_images[which]);
        }

        if (!m_samplerArray) {
            const Id array = m_w.TypeRuntimeArray(m_w.TypeSampler());
            m_samplerArray = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
            m_w.Decorate(m_samplerArray, spv::Decoration::DescriptorSet, { 0 });
            m_w.Decorate(m_samplerArray, spv::Decoration::Binding, { 1 });
            m_interface.push_back(m_samplerArray);
        }

        const Id wordPointer = m_w.Op(spv::Op::OpAccessChain, m_ptrPushUint, { m_push, m_w.ConstInt(2), m_w.ConstInt(static_cast<int32_t>(stage)) });
        const Id word = m_w.Op(spv::Op::OpLoad, m_uint, { wordPointer });
        const Id imageSlot = m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { word, m_w.ConstUint(0xFFFF) });
        const Id samplerField = m_w.Op(spv::Op::OpShiftRightLogical, m_uint, { word, m_w.ConstUint(16) });
        const Id samplerSlot = m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { samplerField, m_w.ConstUint(RENDER_DX9_SAMPLER_COMPARE - 1) });
        const Id samplerPointer = m_w.Op(spv::Op::OpAccessChain, m_w.TypePointer(spv::StorageClass::UniformConstant, m_w.TypeSampler()), { m_samplerArray, samplerSlot });

        const uint32_t components = dim == spv::Dim::Dim2D ? 2 : 3;

        auto narrow = [&](Id value) {
            return components == 2 ? m_w.Op(spv::Op::OpVectorShuffle, m_vec2, { value, value, 0, 1 }) : m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { value, value, 0, 1, 2 });
        };

        if (kind == kProjected) {
            const Id w = Component(coordinate, 3);
            coordinate = m_w.Op(spv::Op::OpVectorTimesScalar, m_vec4, { coordinate, m_w.Op(spv::Op::OpFDiv, m_float, { m_w.ConstFloat(1), w }) });
        }

        const Id at = narrow(coordinate);

        // The read of a color texture: the stage's image as the declared dimension, its sampler.
        auto colorRead = [&]() {
            const Id imagePointer = m_w.Op(spv::Op::OpAccessChain, m_w.TypePointer(spv::StorageClass::UniformConstant, m_imageTypes[which]), { m_images[which], imageSlot });
            const Id image = m_w.Op(spv::Op::OpLoad, m_imageTypes[which], { imagePointer });
            const Id sampler = m_w.Op(spv::Op::OpLoad, m_w.TypeSampler(), { samplerPointer });
            const Id sampled = m_w.Op(spv::Op::OpSampledImage, m_w.TypeSampledImage(m_imageTypes[which]), { image, sampler });
            switch (kind) {
                case kBias:
                    return m_w.Op(spv::Op::OpImageSampleImplicitLod, m_vec4, { sampled, at, static_cast<uint32_t>(spv::ImageOperandsMask::Bias), Component(coordinate, 3) });
                case kLod:
                    return m_w.Op(spv::Op::OpImageSampleExplicitLod, m_vec4, { sampled, at, static_cast<uint32_t>(spv::ImageOperandsMask::Lod), Component(coordinate, 3) });
                case kGrad:
                    return m_w.Op(spv::Op::OpImageSampleExplicitLod, m_vec4, { sampled, at, static_cast<uint32_t>(spv::ImageOperandsMask::Grad), narrow(extraA), narrow(extraB) });
                default:
                    return m_w.Op(spv::Op::OpImageSampleImplicitLod, m_vec4, { sampled, at });
            }
        };

        if (dim != spv::Dim::Dim2D) {
            return colorRead();
        }

        // A 2D stage may hold a depth texture: the read chosen by the slot's comparison bit (uniform for the draw).
        if (!m_depthImages) {
            m_depthImageType = m_w.TypeDepthImage(spv::Dim::Dim2D);
            const Id array = m_w.TypeRuntimeArray(m_depthImageType);
            m_depthImages = m_w.GlobalVariable(m_w.TypePointer(spv::StorageClass::UniformConstant, array), spv::StorageClass::UniformConstant);
            m_w.Decorate(m_depthImages, spv::Decoration::DescriptorSet, { 0 });
            m_w.Decorate(m_depthImages, spv::Decoration::Binding, { 0 });
            m_interface.push_back(m_depthImages);
        }
        const Id compareBit = m_w.Op(spv::Op::OpBitwiseAnd, m_uint, { samplerField, m_w.ConstUint(RENDER_DX9_SAMPLER_COMPARE) });
        const Id compare = m_w.Op(spv::Op::OpINotEqual, m_bool, { compareBit, m_w.ConstUint(0) });
        const Id compareLabel = m_w.NewId();
        const Id colorLabel = m_w.NewId();
        const Id merge = m_w.NewId();
        m_w.OpVoid(spv::Op::OpSelectionMerge, { merge, static_cast<uint32_t>(spv::SelectionControlMask::MaskNone) });
        m_w.OpVoid(spv::Op::OpBranchConditional, { compare, compareLabel, colorLabel });

        m_w.Label(compareLabel);
        Id compared = 0;
        {
            const Id imagePointer = m_w.Op(spv::Op::OpAccessChain, m_w.TypePointer(spv::StorageClass::UniformConstant, m_depthImageType), { m_depthImages, imageSlot });
            const Id image = m_w.Op(spv::Op::OpLoad, m_depthImageType, { imagePointer });
            const Id sampler = m_w.Op(spv::Op::OpLoad, m_w.TypeSampler(), { samplerPointer });
            const Id sampled = m_w.Op(spv::Op::OpSampledImage, m_w.TypeSampledImage(m_depthImageType), { image, sampler });
            const Id reference = Component(coordinate, 2);
            Id value = 0;
            switch (kind) {
                case kBias:
                    value = m_w.Op(spv::Op::OpImageSampleDrefImplicitLod, m_float, { sampled, at, reference, static_cast<uint32_t>(spv::ImageOperandsMask::Bias), Component(coordinate, 3) });
                    break;
                case kLod:
                    value = m_w.Op(spv::Op::OpImageSampleDrefExplicitLod, m_float, { sampled, at, reference, static_cast<uint32_t>(spv::ImageOperandsMask::Lod), Component(coordinate, 3) });
                    break;
                case kGrad:
                    value = m_w.Op(spv::Op::OpImageSampleDrefExplicitLod, m_float, { sampled, at, reference, static_cast<uint32_t>(spv::ImageOperandsMask::Grad), narrow(extraA), narrow(extraB) });
                    break;
                default:
                    value = m_w.Op(spv::Op::OpImageSampleDrefImplicitLod, m_float, { sampled, at, reference });
                    break;
            }
            compared = m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { value, value, value, value });
        }
        m_w.OpVoid(spv::Op::OpBranch, { merge });

        m_w.Label(colorLabel);
        const Id color = colorRead();
        m_w.OpVoid(spv::Op::OpBranch, { merge });

        m_w.Label(merge);
        return m_w.Op(spv::Op::OpPhi, m_vec4, { compared, compareLabel, color, colorLabel });
    }

    bool Dx9Emitter::EmitTexture(const Dx9Instruction& instruction, bool& handled) {
        handled = true;
        const Dx9Source* s = instruction.sources;

        if (m_legacyPixel && (instruction.opcode == kDx9Tex || instruction.opcode == kDx9TexCoord)) {
            return EmitLegacyTexture(instruction);
        }

        switch (instruction.opcode) {
            case kDx9Tex:
            case kDx9TexLdl:
            case kDx9TexLdd: {
                const uint32_t needed = instruction.opcode == kDx9TexLdd ? 4u : 2u;

                if (instruction.sourceCount != needed || s[1].reg.type != Dx9RegisterType::Sampler || s[1].reg.number >= RENDER_DX9_STAGES) {
                    return Refuse("a texture read without its sampler");
                }

                if (!m_samplers[s[1].reg.number].declared) {
                    return Refuse("a texture read from an undeclared sampler");
                }

                uint32_t kind = kImplicit;

                if (instruction.opcode == kDx9TexLdl) {
                    kind = kLod;
                } else if (instruction.opcode == kDx9TexLdd) {
                    kind = kGrad;
                } else if (instruction.control == 1) {
                    kind = kProjected;
                } else if (instruction.control == 2) {
                    kind = kBias;
                } else if (instruction.control != 0) {
                    return Refuse("a texld of control " + std::to_string(instruction.control));
                }

                if (!m_pixel && kind != kLod && kind != kGrad) {
                    return Refuse("an implicit level of detail in a vertex program");
                }

                const Id coordinate = Read(s[0]);
                const Id ddx = kind == kGrad ? Read(s[2]) : 0;
                const Id ddy = kind == kGrad ? Read(s[3]) : 0;
                Id result = Sample(s[1].reg.number, coordinate, kind, ddx, ddy);
                const uint8_t swizzle = s[1].swizzle;

                if (swizzle != 0xE4) {
                    result = m_w.Op(spv::Op::OpVectorShuffle, m_vec4, { result, result, swizzle & 3u, (swizzle >> 2) & 3u, (swizzle >> 4) & 3u, (swizzle >> 6) & 3u });
                }

                return Write(instruction.destination, result);
            }

            case kDx9TexKill: {
                // The pixel is dropped when any component of the register's mask is below zero.
                if (!m_pixel) {
                    return Refuse("texkill in a vertex program");
                }

                const Dx9Destination& d = instruction.destination;
                // ps_1_x tests x, y and z; ps_1_1 to ps_1_3 name a texture coordinate set by tN (reference page: texkill, ps).
                const bool setRegister = m_legacyPixel && m_program.minor < 4 && d.reg.type == Dx9RegisterType::Address;
                const Id value = setRegister ? LegacyTexcoord(d.reg.number) : LoadRegister(d.reg, nullptr, 0);
                const uint32_t mask = m_legacyPixel ? 0x7u : d.writeMask;
                const Id below = m_w.Op(spv::Op::OpFOrdLessThan, m_bvec4, { value, Float4(0, 0, 0, 0) });
                Id any = 0;

                for (uint32_t component = 0; component < 4; component++) {
                    if (!(mask & (1u << component))) {
                        continue;
                    }

                    const Id one = m_w.Op(spv::Op::OpCompositeExtract, m_bool, { below, component });
                    any = any ? m_w.Op(spv::Op::OpLogicalOr, m_bool, { any, one }) : one;
                }

                if (!any) {
                    return true;
                }

                m_w.Capability(spv::Capability::DemoteToHelperInvocation);
                const Id kill = m_w.NewId();
                const Id merge = m_w.NewId();
                m_w.OpVoid(spv::Op::OpSelectionMerge, { merge, static_cast<uint32_t>(spv::SelectionControlMask::MaskNone) });
                m_w.OpVoid(spv::Op::OpBranchConditional, { any, kill, merge });
                m_w.Label(kill);
                m_w.OpVoid(spv::Op::OpDemoteToHelperInvocation, {});
                m_w.OpVoid(spv::Op::OpBranch, { merge });
                m_w.Label(merge);
                m_out.kills = true;
                return m_error.empty();
            }

            default:
                handled = false;
                return false;
        }
    }

} // namespace wxl::vulkan::render::legacy
