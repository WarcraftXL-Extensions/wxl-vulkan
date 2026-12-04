// The client's device state and render states into the stream (StateDeltas.hpp): BuildState and BuildRenderStates read
// the client's CGxDevice into cap::DeviceState and cap::RenderState, and Sync writes only what changed since the host's
// copy (FieldRuns, in the delta format of Writer::Delta). It writes no draw and keeps no cache of its own besides the
// last raw render states.

#include "gx/capture/StateDeltas.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    void BuildState(const void* device, cap::DeviceState& state)
    {
        std::memset(&state, 0, sizeof(state));
        std::memcpy(state.viewport, PtrAt(device, off::kViewport), sizeof(state.viewport));
        std::memcpy(state.scissor, PtrAt(device, off::kScissorRect), sizeof(state.scissor));
        std::memcpy(state.window, PtrAt(device, off::kCurWindowRect), sizeof(state.window));
        std::memcpy(state.projection.m, PtrAt(device, off::kProjection), sizeof(state.projection.m));
        std::memcpy(state.projNative.m, PtrAt(device, off::kProjNative), sizeof(state.projNative.m));

        auto copyStack = [&](uint32_t baseOff, uint32_t count, cap::Matrix* out) {
            for (uint32_t i = 0; i < count; i++)
            {
                const uint8_t* stack = PtrAt(device, baseOff + i * off::kMatrixStackStride);
                const uint32_t lvl = At<uint32_t>(stack, 0);
                const uint32_t clamped = lvl < 4 ? lvl : 3;
                std::memcpy(out[i].m, stack + 8 + clamped * sizeof(cap::Matrix), sizeof(cap::Matrix));
            }
        };

        copyStack(off::kXforms, cap::kXforms, state.xforms);
        copyStack(off::kTexGen, cap::kTexGens, state.texGen);

        state.clipPlaneMask = At<uint32_t>(device, off::kClipPlaneMask);
        std::memcpy(state.clipPlanes, PtrAt(device, off::kClipPlane), sizeof(state.clipPlanes));

        for (uint32_t i = 0; i < cap::kLights; i++)
        {
            const uint8_t* src = PtrAt(device, off::kLights + i * off::kLightStride);
            cap::Light&    to  = state.lights[i];
            std::memcpy(to.dir, src + 0x00, 16);
            std::memcpy(to.ambient, src + 0x10, 12);
            std::memcpy(to.diffuse, src + 0x1C, 12);
            std::memcpy(to.specular, src + 0x28, 12);
            std::memcpy(to.attenuation, src + 0x34, 12);
            to.enable = At<uint32_t>(src, 0x40);
            to.flags  = At<uint32_t>(src, 0x44);
        }

        state.appMasterEnables = At<uint32_t>(device, off::kAppMasterEnables);
        state.hwMasterEnables  = At<uint32_t>(device, off::kHwMasterEnables);

        for (uint32_t i = 0; i < cap::kVertexAttribs; i++)
        {
            const uint8_t* a = PtrAt(device, off::kPrimAttrib + i * 0x10);
            state.attribs[i].attrib  = At<uint32_t>(a, 0x0);
            state.attribs[i].type    = At<uint32_t>(a, 0x4);
            state.attribs[i].offset  = At<uint32_t>(a, 0x8);
            state.attribs[i].bufSize = At<uint32_t>(a, 0xC);
            state.attribs[i].buffer  = Id(At<const void*>(device, off::kPrimAttribBuf + i * 4));
        }

        state.primVertexMask   = At<uint32_t>(device, off::kPrimVertexMask);
        state.primVertexFormat = At<uint32_t>(device, off::kPrimVertexFormat);
        state.primVertexSize   = At<uint32_t>(device, off::kPrimVertexSize);
        state.multisample      = At<uint32_t>(device, off::kMultisampleCount);
        state.primVertexBuf    = Id(At<const void*>(device, off::kPrimVertexBuf));
        state.primIndexBuf     = Id(At<const void*>(device, off::kPrimIndexBuf));

        for (uint32_t i = 0; i < 2; i++)
        {
            const uint8_t* tgt = PtrAt(device, off::kTextureTarget + i * 0xC);
            state.targetTexture[i] = Id(At<const void*>(tgt, 0x0));
            state.targetPlane[i]   = At<uint32_t>(tgt, 0x4);
        }
    }

    void BuildRenderStates(const void* device, cap::RenderState (&states)[cap::kRenderStates])
    {
        std::memset(states, 0, sizeof(states));
        const uint32_t count = (std::min)(At<uint32_t>(device, off::kAppRsCount), cap::kRenderStates);
        const uint8_t* data  = At<const uint8_t*>(device, off::kAppRsData);
        if (!data) return;

        for (uint32_t i = 0; i < count; i++)
        {
            const uint8_t*    from = data + i * off::kAppRsStride;
            cap::RenderState& to   = states[i];
            to.stackDepth = At<uint32_t>(from, 0x10);
            if (cap::IsObjectState(i))
            {
                to.object = Id(At<const void*>(from, 0x0));
            }
            else
            {
                to.words[0] = At<uint32_t>(from, 0x0);
                to.words[1] = At<uint32_t>(from, 0x4);
                to.words[2] = At<uint32_t>(from, 0x8);
            }
        }
    }

    /// The runs of a structure the host holds a copy of (@p cur, the capture's copy), field by field in increasing
    /// offsets: a field that differs is copied into @p cur and its bytes join a run; two runs closer than a run's
    /// header (8 bytes) are one. Written as a Writer::Delta chunk.
    struct FieldRuns
    {
        static constexpr uint32_t kMaxRuns = 128;
        struct Run
        {
            uint32_t offset, length;
        };
        uint8_t* cur;
        bool     whole;  ///< the host holds nothing yet: every field copied, one run of everything
        uint32_t count    = 0;
        bool     overflow = false;
        Run      runs[kMaxRuns];

        FieldRuns(uint8_t* c, bool w) : cur(c), whole(w) {}

        void Mark(uint32_t offset, uint32_t length)
        {
            if (whole) return;
            if (count)
            {
                Run& last = runs[count - 1];
                if (offset <= last.offset + last.length + 8)
                {
                    last.length = (std::max)(last.length, offset + length - last.offset);
                    return;
                }
            }
            if (count == kMaxRuns)
            {
                overflow = true;
                return;
            }
            runs[count++] = { offset, length };
        }
        void Field(uint32_t offset, const void* src, uint32_t length)
        {
            if (!whole && Same(cur + offset, static_cast<const uint8_t*>(src), length)) return;
            std::memcpy(cur + offset, src, length);
            Mark(offset, length);
        }
        void Write(cap::Writer& out, uint32_t id, uint32_t size)
        {
            if (whole || overflow)
            {
                count   = 1;
                runs[0] = { 0, size };
            }
            if (!count) return;
            const size_t start = out.Begin(id);
            out.Put32(size);
            out.Put32(count);
            for (uint32_t i = 0; i < count; ++i)
            {
                out.Put32(runs[i].offset);
                out.Put32(runs[i].length);
                out.Put(cur + runs[i].offset, runs[i].length);
            }
            out.End(start);
        }
    };

    /// BuildState's fields, in the order of cap::DeviceState, against the host's copy in s_lastState.
    void SyncStateFields(const void* device)
    {
        constexpr uint32_t kSize = sizeof(cap::DeviceState);
        const bool         whole = s_lastState.size() != kSize;
        if (whole) s_lastState.assign(kSize, 0);
        FieldRuns r(s_lastState.data(), whole);
        using S = cap::DeviceState;
        r.Field(offsetof(S, viewport), PtrAt(device, off::kViewport), sizeof(S::viewport));
        r.Field(offsetof(S, scissor), PtrAt(device, off::kScissorRect), sizeof(S::scissor));
        r.Field(offsetof(S, window), PtrAt(device, off::kCurWindowRect), sizeof(S::window));
        r.Field(offsetof(S, projection), PtrAt(device, off::kProjection), sizeof(cap::Matrix));
        r.Field(offsetof(S, projNative), PtrAt(device, off::kProjNative), sizeof(cap::Matrix));
        auto stacks = [&](uint32_t to, uint32_t from, uint32_t count) {
            for (uint32_t i = 0; i < count; i++)
            {
                const uint8_t* stack = PtrAt(device, from + i * off::kMatrixStackStride);
                const uint32_t lvl   = At<uint32_t>(stack, 0);
                r.Field(to + i * static_cast<uint32_t>(sizeof(cap::Matrix)), stack + 8 + (lvl < 4 ? lvl : 3) * sizeof(cap::Matrix),
                        sizeof(cap::Matrix));
            }
        };
        stacks(offsetof(S, xforms), off::kXforms, cap::kXforms);
        stacks(offsetof(S, texGen), off::kTexGen, cap::kTexGens);
        r.Field(offsetof(S, clipPlaneMask), PtrAt(device, off::kClipPlaneMask), 4);
        r.Field(offsetof(S, clipPlanes), PtrAt(device, off::kClipPlane), sizeof(S::clipPlanes));
        // Two groups the client mostly leaves alone between draws, compared raw first and built only if they moved:
        // the lights (4 x 0x48), the vertex attributes with their buffers and the draw's buffers (0x2790 to 0x28C0).
        static uint8_t rawLights[cap::kLights * off::kLightStride];
        static uint8_t rawPrim[off::kPrimIndexBuf + 4 - off::kPrimAttrib];
        const bool     lights = whole || !Same(rawLights, PtrAt(device, off::kLights), sizeof rawLights);
        const bool     prim   = whole || !Same(rawPrim, PtrAt(device, off::kPrimAttrib), sizeof rawPrim);
        if (lights) std::memcpy(rawLights, PtrAt(device, off::kLights), sizeof rawLights);
        if (prim) std::memcpy(rawPrim, PtrAt(device, off::kPrimAttrib), sizeof rawPrim);
        for (uint32_t i = 0; lights && i < cap::kLights; i++)
        {
            const uint8_t* src = PtrAt(device, off::kLights + i * off::kLightStride);
            cap::Light     to;
            std::memcpy(to.dir, src + 0x00, 16);
            std::memcpy(to.ambient, src + 0x10, 12);
            std::memcpy(to.diffuse, src + 0x1C, 12);
            std::memcpy(to.specular, src + 0x28, 12);
            std::memcpy(to.attenuation, src + 0x34, 12);
            to.enable = At<uint32_t>(src, 0x40);
            to.flags  = At<uint32_t>(src, 0x44);
            r.Field(static_cast<uint32_t>(offsetof(S, lights) + i * sizeof(cap::Light)), &to, sizeof to);
        }
        r.Field(offsetof(S, appMasterEnables), PtrAt(device, off::kAppMasterEnables), 4);
        r.Field(offsetof(S, hwMasterEnables), PtrAt(device, off::kHwMasterEnables), 4);
        for (uint32_t i = 0; prim && i < cap::kVertexAttribs; i++)
        {
            const uint8_t*    a = PtrAt(device, off::kPrimAttrib + i * 0x10);
            cap::VertexAttrib to;
            std::memcpy(&to, a, 16);  // attrib, type, offset, bufSize
            to.buffer = Id(At<const void*>(device, off::kPrimAttribBuf + i * 4));
            r.Field(static_cast<uint32_t>(offsetof(S, attribs) + i * sizeof(cap::VertexAttrib)), &to, sizeof to);
        }
        if (prim)
        {
            r.Field(offsetof(S, primVertexMask), PtrAt(device, off::kPrimVertexMask), 4);
            r.Field(offsetof(S, primVertexFormat), PtrAt(device, off::kPrimVertexFormat), 4);
            r.Field(offsetof(S, primVertexSize), PtrAt(device, off::kPrimVertexSize), 4);
        }
        r.Field(offsetof(S, multisample), PtrAt(device, off::kMultisampleCount), 4);
        if (prim)
        {
            const uint64_t bufs[2] = { Id(At<const void*>(device, off::kPrimVertexBuf)), Id(At<const void*>(device, off::kPrimIndexBuf)) };
            r.Field(offsetof(S, primVertexBuf), bufs, sizeof bufs);
        }
        uint64_t targets[2];
        uint32_t planes[2];
        for (uint32_t i = 0; i < 2; i++)
        {
            const uint8_t* tgt = PtrAt(device, off::kTextureTarget + i * 0xC);
            targets[i]         = Id(At<const void*>(tgt, 0x0));
            planes[i]          = At<uint32_t>(tgt, 0x4);
        }
        r.Field(offsetof(S, targetTexture), targets, sizeof targets);
        r.Field(offsetof(S, targetPlane), planes, sizeof planes);
        r.Write(s_out, cap::kChunkState, kSize);
    }

    /// The client's render states as they were at the last sync (CGxDevice::m_appRenderStates, 0x18 a state): only
    /// the states in blocks of 16 bytes that changed are built again (BuildRenderStates' fields) and compared.
    std::vector<uint8_t> s_rawStates;

    void SyncRenderStateFields(const void* device)
    {
        constexpr uint32_t kSize = sizeof(cap::RenderState) * cap::kRenderStates;
        const uint8_t*     data  = At<const uint8_t*>(device, off::kAppRsData);
        const uint32_t     count = data ? (std::min)(At<uint32_t>(device, off::kAppRsCount), cap::kRenderStates) : 0u;
        const uint32_t     raw   = count * off::kAppRsStride;
        const bool         whole = s_lastStates.size() != kSize || s_rawStates.size() != raw;
        if (whole)
        {
            s_lastStates.assign(kSize, 0);
            s_rawStates.assign(data, data + raw);
        }
        FieldRuns r(s_lastStates.data(), whole);
        auto      build = [&](uint32_t i) {
            const uint8_t*   from = data + i * off::kAppRsStride;
            cap::RenderState to   = {};
            to.stackDepth         = At<uint32_t>(from, 0x10);
            if (cap::IsObjectState(i))
                to.object = Id(At<const void*>(from, 0x0));
            else
                std::memcpy(to.words, from, 12);
            r.Field(i * static_cast<uint32_t>(sizeof(cap::RenderState)), &to, sizeof to);
        };
        if (whole)
        {
            for (uint32_t i = 0; i < count; i++) build(i);
        }
        else
        {
            uint32_t done = 0;  // the states below it are built
            for (uint32_t at = 0; at < raw; at += 16)
            {
                if ((at & 63) == 0 && raw - at >= 64 && Same(s_rawStates.data() + at, data + at, 64))
                {
                    at += 48;  // a block of 64 unchanged (the loop adds 16)
                    continue;
                }
                const uint32_t n = (std::min)(16u, raw - at);
                if (Same(s_rawStates.data() + at, data + at, n)) continue;
                const uint32_t first = (std::max)(done, at / off::kAppRsStride);
                const uint32_t last  = (at + n - 1) / off::kAppRsStride;
                if (first > last) continue;
                for (uint32_t i = first; i <= last; ++i) build(i);
                done = last + 1;
                std::memcpy(s_rawStates.data() + first * off::kAppRsStride, data + first * off::kAppRsStride, (done - first) * off::kAppRsStride);
            }
        }
        r.Write(s_out, cap::kChunkRenderStates, kSize);
    }


    void Sync(const void* device, uint64_t* step)
    {
        if (s_fineDeltas)
        {
            SyncStateFields(device);
            if (step) StepEnd(kStepState, *step);
            SyncRenderStateFields(device);
            if (step) StepEnd(kStepRenderStates, *step);
            return;
        }
        static cap::DeviceState state;
        static cap::RenderState states[cap::kRenderStates];
        BuildState(device, state);
        s_out.Delta(cap::kChunkState, &state, sizeof(state), s_lastState);
        if (step) StepEnd(kStepState, *step);
        BuildRenderStates(device, states);
        s_out.Delta(cap::kChunkRenderStates, states, sizeof(states), s_lastStates);
        if (step) StepEnd(kStepRenderStates, *step);
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
