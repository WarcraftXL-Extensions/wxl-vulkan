// The capture's public API, what the client draws: the shader constants (Registers), the deferred draw, Draw (its shaders,
// textures, buffers, state and render states sent first), render target changes (Target) and the copies and stretches
// between surfaces. It does not begin or end a frame (CaptureFrame.cpp).

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/FrameStream.hpp"
#include "gx/capture/StateDeltas.hpp"
#include "gx/capture/Resources.hpp"
#include "gx/capture/Textures.hpp"

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    namespace
    {
        PreDrawHookFn s_preDrawHook = nullptr;
    }

    void SetPreDrawHook(PreDrawHookFn fn)
    {
        s_preDrawHook = fn;
    }

    void Registers(uint32_t target, uint32_t first, uint32_t rows, const float* data)
    {
        const uint32_t stage = target == 0 ? 0u : 1u;
        if (!data || !rows || first >= cap::kRegisterRows || rows > cap::kRegisterRows - first) return;
        CpuTimer cpuTimer(kCostConstants);

        bool unchanged = true;
        for (uint32_t r = 0; r < rows; r++)
        {
            if (!s_registersKnown[stage][first + r] ||
                std::memcmp(&s_registers[stage][first + r][0], data + r * 4, 16) != 0)
            {
                unchanged = false;
                break;
            }
        }
        if (unchanged) return;

        std::memcpy(&s_registers[stage][first][0], data, static_cast<size_t>(rows) * 16);
        std::memset(&s_registersKnown[stage][first], 1, rows);
        if (s_inFrame)
        {
            const size_t start = s_out.Begin(cap::kChunkConstants);
            s_out.Put32(stage);
            s_out.Put32(first);
            s_out.Put32(rows);
            s_out.Put(data, static_cast<size_t>(rows) * 16);
            s_out.End(start);
        }
    }

    void DeferDraw(void* device, const void* batch, int32_t count)
    {
        if (!s_inFrame || !device || !batch) return;
        s_deferredDraw = { device, batch, count, true };
    }

    void FlushDeferredDraw()
    {
        if (!s_deferredDraw.active) return;
        const DeferredDraw pending = s_deferredDraw;
        s_deferredDraw             = {};
        Draw(pending.device, pending.batch, pending.count);
    }

    void RegistersLost()
    {
        std::memset(s_registersKnown, 0, sizeof(s_registersKnown));
    }


    void Draw(void* device, const void* batch, int32_t count)
    {
        if (!s_inFrame || !device || !batch) return;
        if (s_preDrawHook) s_preDrawHook();
        CpuTimer cpuTimer(kCostDraw);
        uint64_t step = StepNow();

        const uint32_t rsCount = At<uint32_t>(device, off::kAppRsCount);
        const uint8_t* rsData  = At<const uint8_t*>(device, off::kAppRsData);
        if (rsData)
        {
            for (uint32_t which : { cap::kVertexShaderState, cap::kPixelShaderState })
            {
                if (which >= rsCount) continue;
                const void* shader = At<const void*>(rsData + which * off::kAppRsStride, 0);
                KnownAtDraw& known = s_shaderAtDraw[which == cap::kPixelShaderState];
                if (known.Holds(shader)) continue;
                Shader(shader);
                known.Set(shader);
            }
            StepEnd(kStepShaders, step);
            for (uint32_t which = cap::kFirstTextureState; which <= cap::kLastTextureState && which < rsCount; which++)
            {
                void* texture = At<void*>(rsData + which * off::kAppRsStride, 0);
                KnownAtDraw& known = s_textureAtDraw[which - cap::kFirstTextureState];
                // The switch: a texture marked for update without an immediate upload (GxTexUpdate's last argument 0)
                // is uploaded at its bind, as CGxDeviceD3d::ISetTexture 0x006A4900 calls ITexMarkAsUpdated (slot 0).
                if (g_directMode && texture && At<uint8_t>(texture, off::kTexNeedsUpdate))
                {
                    using MarkFn = void(__fastcall*)(void* self, void* edx, void* texture);
                    const auto* vtable = *reinterpret_cast<MarkFn const* const*>(device);
                    vtable[0](device, nullptr, texture);
                }
                if (known.Holds(texture)) continue;
                Texture(device, texture);
                known.Set(texture);
            }
        }
        StepEnd(kStepTextures, step);

        const uint32_t primMask = At<uint32_t>(device, off::kPrimVertexMask);
        // The buffers of the draw, each once (on the stack: a std::set was allocated per draw).
        const void* bufs[cap::kVertexAttribs + 2];
        uint32_t    bufCount = 0;
        auto        addBuf   = [&](const void* buf) {
            if (!buf) return;
            for (uint32_t k = 0; k < bufCount; ++k)
                if (bufs[k] == buf) return;
            bufs[bufCount++] = buf;
        };
        for (uint32_t i = 0; i < cap::kVertexAttribs; i++)
        {
            if (primMask & (1u << i)) addBuf(At<const void*>(device, off::kPrimAttribBuf + i * 4));
        }
        addBuf(At<const void*>(device, off::kPrimVertexBuf));
        if (count) addBuf(At<const void*>(device, off::kPrimIndexBuf));

        for (uint32_t k = 0; k < bufCount; ++k) Buffer(bufs[k]);
        StepEnd(kStepBuffers, step);

        Sync(device, &step);
        cap::DrawRecord record = {};
        record.primType = At<uint32_t>(batch, 0x0);
        record.start    = At<uint32_t>(batch, 0x4);
        record.count    = At<uint32_t>(batch, 0x8);
        record.minIndex = At<uint16_t>(batch, 0xC);
        record.maxIndex = At<uint16_t>(batch, 0xE);
        record.batches  = count;
        const size_t start = s_out.Begin(cap::kChunkDraw);
        s_out.PutRecord(record);
        s_out.End(start);
        s_stats.draws++;
        StepEnd(kStepRecord, step);
        cpuTimer.Stop();
        FlushLivePartial();
    }

    void Target(void* device, uint32_t buffer, void* texture, uint32_t plane)
    {
        if (!s_inFrame || !device) return;
        if (g_directMode)
        {
            if (texture) Texture(device, texture);
        }
        else
        {
            if (texture) Unknown(s_texturesKnown, texture);
            for (uint32_t i = 0; i < 2; i++)
            {
                const void* t = At<const void*>(device, off::kTextureTarget + i * 0xC);
                if (t) Unknown(s_texturesKnown, t);
            }
        }
        Sync(device);
        const size_t start = s_out.Begin(cap::kChunkTarget);
        s_out.Put32(buffer);
        s_out.Put32(plane);
        s_out.Put64(Id(texture));
        s_out.End(start);
    }

    void Copy(void* device, void* dest, const int32_t* destPos, const int32_t* srcPos, const int32_t* size, uint32_t level, uint32_t plane)
    {
        if (!s_inFrame || !device) return;
        if (g_directMode)
        {
            if (dest) Texture(device, dest);
        }
        else if (dest)
        {
            Unknown(s_texturesKnown, dest);
        }
        Sync(device);
        const size_t start = s_out.Begin(cap::kChunkCopy);
        s_out.Put64(Id(dest));
        const int32_t vals[8] = {
            destPos ? destPos[0] : 0, destPos ? destPos[1] : 0,
            srcPos ? srcPos[0] : 0,   srcPos ? srcPos[1] : 0,
            size ? size[0] : 0,       size ? size[1] : 0,
            static_cast<int32_t>(level), static_cast<int32_t>(plane)
        };
        s_out.Put(vals, sizeof(vals));
        s_out.End(start);
    }

    void Stretch(void* device, void* dest, const int32_t* destRect, const int32_t* srcRect, uint32_t level, uint32_t face)
    {
        if (!s_inFrame || !device) return;
        if (g_directMode)
        {
            if (dest) Texture(device, dest);
        }
        else if (dest)
        {
            Unknown(s_texturesKnown, dest);
        }
        Sync(device);
        const size_t start = s_out.Begin(cap::kChunkStretch);
        s_out.Put64(Id(dest));
        for (const int32_t* r : { destRect, srcRect })
        {
            const int32_t vals[4] = { r ? r[0] : -1, r ? r[1] : -1, r ? r[2] : -1, r ? r[3] : -1 };
            s_out.Put(vals, sizeof(vals));
        }
        s_out.Put32(level);
        s_out.Put32(face);
        s_out.End(start);
    }
} // namespace wxl::vulkan::extension::gx::capture
