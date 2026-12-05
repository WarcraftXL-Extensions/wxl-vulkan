// The translator's operands (Dx9Emitter.hpp): a source read with its relative address, swizzle and modifier, a
// destination written with its shift, saturation and mask.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"
#include "legacy/Dx9EmitterInternal.hpp"

namespace wxl::vulkan::render::legacy {

    using namespace detail;

    namespace {
        // D3DSHADER_PARAM_SRCMOD_TYPE.
        enum SourceModifier : uint8_t {
            kModNone = 0, kModNegate, kModBias, kModBiasNegate, kModSign, kModSignNegate, kModComplement, kModX2, kModX2Negate,
            kModDivideZ, kModDivideW, kModAbs, kModAbsNegate, kModNot,
        };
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

} // namespace wxl::vulkan::render::legacy
