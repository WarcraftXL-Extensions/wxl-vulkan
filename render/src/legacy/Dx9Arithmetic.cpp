// The translator's arithmetic instructions (Dx9Emitter.hpp), after the shader model 3 reference of
// each: componentwise ones work on the four components and the destination's mask keeps what it
// writes; scalar ones read the first component their source's swizzle selects (the reference asks
// for a replicate swizzle) and write their result to every masked component.

#include <cfloat>
#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"

namespace wxl::vulkan::render::legacy {

    // 1 / x, with 1 / 0 the largest finite float (Dx9Translate.hpp), and its sign for -0.
    Dx9Emitter::Id Dx9Emitter::SafeReciprocal(Id x) {
        const Id quotient = m_w.Op(spv::Op::OpFDiv, m_float, { m_w.ConstFloat(1), x });
        const Id clamped = m_w.Glsl(GLSLstd450FClamp, m_float, { quotient, m_w.ConstFloat(-FLT_MAX), m_w.ConstFloat(FLT_MAX) });
        const Id zero = m_w.Op(spv::Op::OpFOrdEqual, m_bool, { x, m_w.ConstFloat(0) });
        return m_w.Op(spv::Op::OpSelect, m_float, { zero, m_w.ConstFloat(FLT_MAX), clamped });
    }

    // 1 / sqrt(x) for x >= 0, with 0 giving the largest finite float.
    Dx9Emitter::Id Dx9Emitter::SafeInverseSqrt(Id x) {
        const Id positive = m_w.Op(spv::Op::OpFOrdGreaterThan, m_bool, { x, m_w.ConstFloat(0) });
        const Id root = m_w.Glsl(GLSLstd450InverseSqrt, m_float, { m_w.Op(spv::Op::OpSelect, m_float, { positive, x, m_w.ConstFloat(1) }) });
        return m_w.Op(spv::Op::OpSelect, m_float, { positive, root, m_w.ConstFloat(FLT_MAX) });
    }

    // log2(x) for x >= 0, with 0 giving the most negative finite float.
    Dx9Emitter::Id Dx9Emitter::SafeLog2(Id x) {
        const Id positive = m_w.Op(spv::Op::OpFOrdGreaterThan, m_bool, { x, m_w.ConstFloat(0) });
        const Id log = m_w.Glsl(GLSLstd450Log2, m_float, { m_w.Op(spv::Op::OpSelect, m_float, { positive, x, m_w.ConstFloat(1) }) });
        return m_w.Op(spv::Op::OpSelect, m_float, { positive, log, m_w.ConstFloat(-FLT_MAX) });
    }

    Dx9Emitter::Id Dx9Emitter::Dot(const Dx9Source& a, const Dx9Source& b, uint32_t components, uint32_t offset) {
        Id va = Read(a);
        Id vb = Read(b, offset);

        if (components == 3) {
            va = m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { va, va, 0, 1, 2 });
            vb = m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { vb, vb, 0, 1, 2 });
        } else if (components == 2) {
            va = m_w.Op(spv::Op::OpVectorShuffle, m_vec2, { va, va, 0, 1 });
            vb = m_w.Op(spv::Op::OpVectorShuffle, m_vec2, { vb, vb, 0, 1 });
        }

        return m_w.Op(spv::Op::OpDot, m_float, { va, vb });
    }

    bool Dx9Emitter::EmitArithmetic(const Dx9Instruction& instruction, bool& handled) {
        handled = true;
        const Dx9Source* s = instruction.sources;
        const Dx9Destination& d = instruction.destination;
        const Id zero4 = Float4(0, 0, 0, 0);
        const Id one4 = Float4(1, 1, 1, 1);

        auto binary = [&](spv::Op op) {
            return Write(d, m_w.Op(op, m_vec4, { Read(s[0]), Read(s[1]) }));
        };

        auto ext = [&](GLSLstd450 op, uint32_t operands) {
            return operands == 1 ? Write(d, m_w.Glsl(op, m_vec4, { Read(s[0]) })) : Write(d, m_w.Glsl(op, m_vec4, { Read(s[0]), Read(s[1]) }));
        };

        auto select = [&](spv::Op compare, Id against) {
            const Id condition = m_w.Op(compare, m_bvec4, { Read(s[0]), against });
            return Write(d, m_w.Op(spv::Op::OpSelect, m_vec4, { condition, Read(s[1]), Read(s[2]) }));
        };

        // The matrix instructions: one dot product per row, from consecutive registers.
        auto matrix = [&](uint32_t components, uint32_t rows) {
            Id parts[4] = { m_w.ConstFloat(0), m_w.ConstFloat(0), m_w.ConstFloat(0), m_w.ConstFloat(0) };

            for (uint32_t row = 0; row < rows; row++) {
                parts[row] = Dot(s[0], s[1], components, row);
            }

            return Write(d, m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { parts[0], parts[1], parts[2], parts[3] }));
        };

        switch (instruction.opcode) {
            case kDx9Mov:
                return Write(d, Read(s[0]));
            case kDx9Add:
                return binary(spv::Op::OpFAdd);
            case kDx9Sub:
                return binary(spv::Op::OpFSub);
            case kDx9Mul:
                return binary(spv::Op::OpFMul);
            case kDx9Mad: {
                const Id product = m_w.Op(spv::Op::OpFMul, m_vec4, { Read(s[0]), Read(s[1]) });
                return Write(d, m_w.Op(spv::Op::OpFAdd, m_vec4, { product, Read(s[2]) }));
            }
            case kDx9Min:
                return ext(GLSLstd450FMin, 2);
            case kDx9Max:
                return ext(GLSLstd450FMax, 2);
            case kDx9Abs:
                return ext(GLSLstd450FAbs, 1);
            case kDx9Frc:
                return ext(GLSLstd450Fract, 1);
            case kDx9Sgn:
                // sgn's second and third sources are scratch registers of shader model 2.
                return ext(GLSLstd450FSign, 1);
            case kDx9Slt: {
                const Id condition = m_w.Op(spv::Op::OpFOrdLessThan, m_bvec4, { Read(s[0]), Read(s[1]) });
                return Write(d, m_w.Op(spv::Op::OpSelect, m_vec4, { condition, one4, zero4 }));
            }
            case kDx9Sge: {
                const Id condition = m_w.Op(spv::Op::OpFOrdGreaterThanEqual, m_bvec4, { Read(s[0]), Read(s[1]) });
                return Write(d, m_w.Op(spv::Op::OpSelect, m_vec4, { condition, one4, zero4 }));
            }
            case kDx9Cmp:
                // src0 >= 0 ? src1 : src2, per component.
                return select(spv::Op::OpFOrdGreaterThanEqual, zero4);
            case kDx9Cnd:
                // src0 > 0.5 ? src1 : src2, per component.
                return select(spv::Op::OpFOrdGreaterThan, Float4(0.5f, 0.5f, 0.5f, 0.5f));
            case kDx9Lrp: {
                // src0 * (src1 - src2) + src2.
                const Id difference = m_w.Op(spv::Op::OpFSub, m_vec4, { Read(s[1]), Read(s[2]) });
                const Id product = m_w.Op(spv::Op::OpFMul, m_vec4, { Read(s[0]), difference });
                return Write(d, m_w.Op(spv::Op::OpFAdd, m_vec4, { product, Read(s[2]) }));
            }
            case kDx9Dp3:
                return Write(d, Splat(Dot(s[0], s[1], 3)));
            case kDx9Dp4:
                return Write(d, Splat(Dot(s[0], s[1], 4)));
            case kDx9Dp2Add:
                // src0.x * src1.x + src0.y * src1.y + src2 (a replicated component).
                return Write(d, Splat(m_w.Op(spv::Op::OpFAdd, m_float, { Dot(s[0], s[1], 2), ReadScalar(s[2]) })));
            case kDx9Rcp:
                return Write(d, Splat(SafeReciprocal(ReadScalar(s[0]))));
            case kDx9Rsq:
                return Write(d, Splat(SafeInverseSqrt(m_w.Glsl(GLSLstd450FAbs, m_float, { ReadScalar(s[0]) }))));
            case kDx9Exp:
            case kDx9ExpP:
                return Write(d, Splat(m_w.Glsl(GLSLstd450Exp2, m_float, { ReadScalar(s[0]) })));
            case kDx9Log:
            case kDx9LogP:
                return Write(d, Splat(SafeLog2(m_w.Glsl(GLSLstd450FAbs, m_float, { ReadScalar(s[0]) }))));
            case kDx9Pow: {
                // pow(|src0|, src1) as exp2(src1 * log2(|src0|)).
                const Id log = SafeLog2(m_w.Glsl(GLSLstd450FAbs, m_float, { ReadScalar(s[0]) }));
                return Write(d, Splat(m_w.Glsl(GLSLstd450Exp2, m_float, { m_w.Op(spv::Op::OpFMul, m_float, { ReadScalar(s[1]), log }) })));
            }
            case kDx9Nrm: {
                // All four components over the length of x, y, z.
                const Id value = Read(s[0]);
                const Id xyz = m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { value, value, 0, 1, 2 });
                const Id scale = SafeInverseSqrt(m_w.Op(spv::Op::OpDot, m_float, { xyz, xyz }));
                return Write(d, m_w.Op(spv::Op::OpVectorTimesScalar, m_vec4, { value, scale }));
            }
            case kDx9Crs: {
                const Id a = Read(s[0]);
                const Id b = Read(s[1]);
                const Id cross = m_w.Glsl(GLSLstd450Cross, m_vec3, { m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { a, a, 0, 1, 2 }),
                    m_w.Op(spv::Op::OpVectorShuffle, m_vec3, { b, b, 0, 1, 2 }) });
                return Write(d, m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { cross, m_w.ConstFloat(0) }));
            }
            case kDx9SinCos: {
                // x the cosine, y the sine; shader model 2's two constant sources are not read.
                const Id angle = ReadScalar(s[0]);
                return Write(d, m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { m_w.Glsl(GLSLstd450Cos, m_float, { angle }),
                    m_w.Glsl(GLSLstd450Sin, m_float, { angle }), m_w.ConstFloat(0), m_w.ConstFloat(0) }));
            }
            case kDx9Lit: {
                // (1, max(x, 0), x > 0 && y > 0 ? pow(y, w) : 0, 1), w clamped to +-127.9961.
                const Id value = Read(s[0]);
                const Id x = Component(value, 0);
                const Id y = Component(value, 1);
                const Id power = m_w.Glsl(GLSLstd450FClamp, m_float, { Component(value, 3), m_w.ConstFloat(-127.9961f), m_w.ConstFloat(127.9961f) });
                const Id lit = m_w.Op(spv::Op::OpFOrdGreaterThan, m_bool, { x, m_w.ConstFloat(0) });
                const Id shiny = m_w.Op(spv::Op::OpLogicalAnd, m_bool, { lit, m_w.Op(spv::Op::OpFOrdGreaterThan, m_bool, { y, m_w.ConstFloat(0) }) });
                const Id specular = m_w.Glsl(GLSLstd450Exp2, m_float, { m_w.Op(spv::Op::OpFMul, m_float, { power, SafeLog2(y) }) });
                const Id outY = m_w.Op(spv::Op::OpSelect, m_float, { lit, x, m_w.ConstFloat(0) });
                const Id outZ = m_w.Op(spv::Op::OpSelect, m_float, { shiny, specular, m_w.ConstFloat(0) });
                return Write(d, m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { m_w.ConstFloat(1), outY, outZ, m_w.ConstFloat(1) }));
            }
            case kDx9Dst: {
                // (1, src0.y * src1.y, src0.z, src1.w).
                const Id a = Read(s[0]);
                const Id b = Read(s[1]);
                const Id y = m_w.Op(spv::Op::OpFMul, m_float, { Component(a, 1), Component(b, 1) });
                return Write(d, m_w.Op(spv::Op::OpCompositeConstruct, m_vec4, { m_w.ConstFloat(1), y, Component(a, 2), Component(b, 3) }));
            }
            case kDx9M4x4:
                return matrix(4, 4);
            case kDx9M4x3:
                return matrix(4, 3);
            case kDx9M3x4:
                return matrix(3, 4);
            case kDx9M3x3:
                return matrix(3, 3);
            case kDx9M3x2:
                return matrix(3, 2);
            case kDx9Dsx:
            case kDx9Dsy:
                if (!m_pixel) {
                    return Refuse("a derivative in a vertex program");
                }

                return Write(d, m_w.Op(instruction.opcode == kDx9Dsx ? spv::Op::OpDPdx : spv::Op::OpDPdy, m_vec4, { Read(s[0]) }));
            case kDx9MovA: {
                if (d.reg.type != Dx9RegisterType::Address || d.reg.number != 0) {
                    return Refuse("mova to a register other than a0");
                }

                // Rounded half away from zero: sign(x) * floor(|x| + 0.5).
                const Id value = Read(s[0]);
                const Id magnitude = m_w.Op(spv::Op::OpFAdd, m_vec4, { m_w.Glsl(GLSLstd450FAbs, m_vec4, { value }), Float4(0.5f, 0.5f, 0.5f, 0.5f) });
                const Id rounded = m_w.Op(spv::Op::OpFMul, m_vec4, { m_w.Glsl(GLSLstd450FSign, m_vec4, { value }), m_w.Glsl(GLSLstd450Floor, m_vec4, { magnitude }) });
                Id integer = m_w.Op(spv::Op::OpConvertFToS, m_ivec4, { rounded });
                const uint32_t mask = d.writeMask;

                if (mask != 0xF) {
                    const Id old = m_w.Op(spv::Op::OpLoad, m_ivec4, { AddressVariable() });
                    integer = m_w.Op(spv::Op::OpVectorShuffle, m_ivec4, { old, integer, (mask & 1) ? 4u : 0u, (mask & 2) ? 5u : 1u, (mask & 4) ? 6u : 2u, (mask & 8) ? 7u : 3u });
                }

                m_w.OpVoid(spv::Op::OpStore, { AddressVariable(), integer });
                return m_error.empty();
            }
            default:
                handled = false;
                return false;
        }
    }

} // namespace wxl::vulkan::render::legacy
