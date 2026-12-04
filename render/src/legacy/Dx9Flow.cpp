// The translator's flow control (Dx9Emitter.hpp): if, ifc, else, endif, loop, rep, endloop, endrep,
// break and breakc, as SPIR-V's structured selections and loops.
//
//   if:    OpSelectionMerge, then a block for each branch; an if without else gets an empty one.
//   loop:  a header that tests the iteration count (OpLoopMerge, then the test), the body, and a
//          continue block that counts the iteration, steps aL and goes back to the header.
//   break: a branch to the loop's merge block; the instructions after it open a block no branch
//          reaches, as the specification allows.

#include "wxl/vulkan/render/legacy/Dx9Emitter.hpp"

namespace wxl::vulkan::render::legacy {

    // D3DSHADER_COMPARISON in an instruction's control bits.
    Dx9Emitter::Id Dx9Emitter::Compare(uint8_t control, Id a, Id b) {
        spv::Op op;

        switch (control) {
            case 1: op = spv::Op::OpFOrdGreaterThan; break;
            case 2: op = spv::Op::OpFOrdEqual; break;
            case 3: op = spv::Op::OpFOrdGreaterThanEqual; break;
            case 4: op = spv::Op::OpFOrdLessThan; break;
            case 5: op = spv::Op::OpFUnordNotEqual; break;
            case 6: op = spv::Op::OpFOrdLessThanEqual; break;
            default:
                Refuse("comparison " + std::to_string(control));
                return m_w.ConstBool(false);
        }

        return m_w.Op(op, m_bool, { a, b });
    }

    void Dx9Emitter::OpenIf(Id condition) {
        Construct construct;
        construct.merge = m_w.NewId();
        construct.otherwise = m_w.NewId();
        const Id then = m_w.NewId();
        m_w.OpVoid(spv::Op::OpSelectionMerge, { construct.merge, static_cast<uint32_t>(spv::SelectionControlMask::MaskNone) });
        m_w.OpVoid(spv::Op::OpBranchConditional, { condition, then, construct.otherwise });
        m_w.Label(then);
        m_constructs.push_back(construct);
    }

    void Dx9Emitter::Break(Id condition) {
        const Construct* loop = nullptr;

        for (auto it = m_constructs.rbegin(); it != m_constructs.rend(); ++it) {
            if (it->loop) {
                loop = &*it;
                break;
            }
        }

        if (!loop) {
            Refuse("a break outside a loop");
            return;
        }

        const Id next = m_w.NewId();

        if (condition) {
            m_w.OpVoid(spv::Op::OpSelectionMerge, { next, static_cast<uint32_t>(spv::SelectionControlMask::MaskNone) });
            m_w.OpVoid(spv::Op::OpBranchConditional, { condition, loop->merge, next });
        } else {
            m_w.OpVoid(spv::Op::OpBranch, { loop->merge });
        }

        m_w.Label(next);
    }

    bool Dx9Emitter::EmitFlow(const Dx9Instruction& instruction, bool& handled) {
        handled = true;
        const Dx9Source* s = instruction.sources;

        switch (instruction.opcode) {
            case kDx9If:
                if (instruction.sourceCount != 1 || s[0].reg.type != Dx9RegisterType::ConstBool) {
                    return Refuse("an if on something other than b#");
                }

                OpenIf(BoolRegister(s[0].reg.number));
                return m_error.empty();

            case kDx9IfC:
                OpenIf(Compare(instruction.control, ReadScalar(s[0]), ReadScalar(s[1])));
                return m_error.empty();

            case kDx9Else: {
                if (m_constructs.empty() || m_constructs.back().loop || m_constructs.back().hasElse) {
                    return Refuse("an else without its if");
                }

                Construct& construct = m_constructs.back();
                m_w.OpVoid(spv::Op::OpBranch, { construct.merge });
                m_w.Label(construct.otherwise);
                construct.hasElse = true;
                return true;
            }

            case kDx9EndIf: {
                if (m_constructs.empty() || m_constructs.back().loop) {
                    return Refuse("an endif without its if");
                }

                const Construct construct = m_constructs.back();
                m_constructs.pop_back();
                m_w.OpVoid(spv::Op::OpBranch, { construct.merge });

                if (!construct.hasElse) {
                    m_w.Label(construct.otherwise);
                    m_w.OpVoid(spv::Op::OpBranch, { construct.merge });
                }

                m_w.Label(construct.merge);
                return true;
            }

            case kDx9Loop:
            case kDx9Rep: {
                // loop aL, i#: i#.x iterations, aL from i#.y by i#.z. rep i#: i#.x iterations.
                const Dx9Source& counter = instruction.opcode == kDx9Loop ? s[1] : s[0];
                const uint32_t needed = instruction.opcode == kDx9Loop ? 2u : 1u;

                if (instruction.sourceCount != needed || counter.reg.type != Dx9RegisterType::ConstInt) {
                    return Refuse("a loop that does not count with i#");
                }

                const Id integers = IntRegister(counter.reg.number);
                Construct construct;
                construct.loop = true;
                construct.count = m_w.Op(spv::Op::OpCompositeExtract, m_int, { integers, 0 });
                construct.counter = m_w.LocalVariable(m_ptrFunctionInt);
                m_w.OpVoid(spv::Op::OpStore, { construct.counter, m_w.ConstInt(0) });

                if (instruction.opcode == kDx9Loop) {
                    construct.step = m_w.Op(spv::Op::OpCompositeExtract, m_int, { integers, 2 });
                    construct.loopRegister = m_w.LocalVariable(m_ptrFunctionInt);
                    m_w.OpVoid(spv::Op::OpStore, { construct.loopRegister, m_w.Op(spv::Op::OpCompositeExtract, m_int, { integers, 1 }) });
                }

                construct.header = m_w.NewId();
                construct.merge = m_w.NewId();
                construct.continueBlock = m_w.NewId();
                const Id body = m_w.NewId();
                m_w.OpVoid(spv::Op::OpBranch, { construct.header });
                m_w.Label(construct.header);
                const Id done = m_w.Op(spv::Op::OpLoad, m_int, { construct.counter });
                const Id more = m_w.Op(spv::Op::OpSLessThan, m_bool, { done, construct.count });
                m_w.OpVoid(spv::Op::OpLoopMerge, { construct.merge, construct.continueBlock, static_cast<uint32_t>(spv::LoopControlMask::MaskNone) });
                m_w.OpVoid(spv::Op::OpBranchConditional, { more, body, construct.merge });
                m_w.Label(body);
                m_constructs.push_back(construct);
                return m_error.empty();
            }

            case kDx9EndLoop:
            case kDx9EndRep: {
                if (m_constructs.empty() || !m_constructs.back().loop || (m_constructs.back().loopRegister != 0) != (instruction.opcode == kDx9EndLoop)) {
                    return Refuse("an endloop or endrep without its loop");
                }

                const Construct construct = m_constructs.back();
                m_constructs.pop_back();
                m_w.OpVoid(spv::Op::OpBranch, { construct.continueBlock });
                m_w.Label(construct.continueBlock);
                const Id done = m_w.Op(spv::Op::OpLoad, m_int, { construct.counter });
                m_w.OpVoid(spv::Op::OpStore, { construct.counter, m_w.Op(spv::Op::OpIAdd, m_int, { done, m_w.ConstInt(1) }) });

                if (construct.loopRegister) {
                    const Id value = m_w.Op(spv::Op::OpLoad, m_int, { construct.loopRegister });
                    m_w.OpVoid(spv::Op::OpStore, { construct.loopRegister, m_w.Op(spv::Op::OpIAdd, m_int, { value, construct.step }) });
                }

                m_w.OpVoid(spv::Op::OpBranch, { construct.header });
                m_w.Label(construct.merge);
                return true;
            }

            case kDx9Break:
                Break(0);
                return m_error.empty();

            case kDx9BreakC:
                Break(Compare(instruction.control, ReadScalar(s[0]), ReadScalar(s[1])));
                return m_error.empty();

            default:
                handled = false;
                return false;
        }
    }

} // namespace wxl::vulkan::render::legacy
