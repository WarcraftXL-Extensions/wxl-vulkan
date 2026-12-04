// A shader the client bound, sent to the host once (Resources.hpp): the bytecode as the client holds it, or, in the
// switch's direct mode, what the client's own shader object gives. It sends nothing for a shader the host already has
// (s_shaders) and does not decide when a draw binds one.

#include "gx/capture/Resources.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    void Shader(const void* shader)
    {
        if (!shader || !s_shaders.insert(shader).second) return;

        const char*    name       = At<const char*>(shader, off::kShaderKeyStr);
        const char*    safeName   = name ? name : "";
        const uint32_t codeCount  = At<uint32_t>(shader, off::kShaderCodeCount);
        const uint8_t* codePtr    = At<const uint8_t*>(shader, off::kShaderCodeData);
        const int32_t  target     = At<int32_t>(shader, off::kShaderTarget);

        std::vector<uint8_t> d3dFallback;
        if (!g_directMode && (!codePtr || !codeCount) && At<const void*>(shader, off::kShaderApiSpecific))
        {
            void* apiObj = At<void*>(shader, off::kShaderApiSpecific);
            UINT  bytes  = 0;
            if (target == 0)
            {
                auto* vs = static_cast<IDirect3DVertexShader9*>(apiObj);
                if (SUCCEEDED(vs->GetFunction(nullptr, &bytes)) && bytes > 0)
                {
                    d3dFallback.resize(bytes);
                    if (FAILED(vs->GetFunction(d3dFallback.data(), &bytes))) d3dFallback.clear();
                }
            }
            else
            {
                auto* ps = static_cast<IDirect3DPixelShader9*>(apiObj);
                if (SUCCEEDED(ps->GetFunction(nullptr, &bytes)) && bytes > 0)
                {
                    d3dFallback.resize(bytes);
                    if (FAILED(ps->GetFunction(d3dFallback.data(), &bytes))) d3dFallback.clear();
                }
            }
            if (!d3dFallback.empty())
            {
                codePtr = d3dFallback.data();
            }
        }

        const uint32_t finalCodeSize = !d3dFallback.empty() ? static_cast<uint32_t>(d3dFallback.size())
                                                            : (codePtr ? codeCount : 0u);

        cap::ShaderRecord record = {};
        record.id         = Id(shader);
        record.target     = target;
        record.header[0]  = At<uint32_t>(shader, off::kShaderUnk3C);
        record.header[1]  = At<uint32_t>(shader, off::kShaderUnk40);
        record.header[2]  = static_cast<uint16_t>(At<int16_t>(shader, off::kShaderUnk44)) |
                            (static_cast<uint32_t>(static_cast<uint16_t>(At<int16_t>(shader, off::kShaderUnk46))) << 16);
        record.nameLength = static_cast<uint32_t>(std::strlen(safeName));
        record.codeSize   = finalCodeSize;

        const size_t start = s_out.Begin(cap::kChunkShader);
        s_out.PutRecord(record);
        s_out.Put(safeName, record.nameLength);
        s_out.Put(codePtr, finalCodeSize);
        s_out.End(start);
        s_stats.shaders++;
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
