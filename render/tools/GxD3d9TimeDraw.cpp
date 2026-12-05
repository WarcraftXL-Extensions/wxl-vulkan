// The draws of wxl-vulkan-gx-d3d9-time: targets, viewport, vertex streams, programs, samplers and states set as the
// client sets them, then the draw, bracketed by timestamps on the profiled frame.

#include "GxD3d9Time.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace {

    // EGxRenderState (GxReplay.cpp gxconst).
    constexpr uint32_t kRsPolygonOffset = 0, kRsBlendingMode = 6, kRsAlphaRef = 7, kRsDepthTest = 13, kRsDepthFunc = 14,
                       kRsDepthWrite = 15, kRsColorWrite = 16, kRsCulling = 17, kRsScissorTest = 20, kRsTexture0 = 21,
                       kRsVertexShader = 77, kRsPixelShader = 78, kRsBlendFactor = 84;

    // s_srcBlend / s_dstBlend (CGxDeviceD3d.cpp:52-55), as GxReplay.cpp MapBlend.
    constexpr D3DBLEND kSrc[15] = { D3DBLEND_ONE, D3DBLEND_ONE, D3DBLEND_SRCALPHA, D3DBLEND_SRCALPHA, D3DBLEND_DESTCOLOR,
                                    D3DBLEND_DESTCOLOR, D3DBLEND_DESTCOLOR, D3DBLEND_INVSRCALPHA, D3DBLEND_INVSRCALPHA,
                                    D3DBLEND_SRCALPHA, D3DBLEND_ONE, D3DBLEND_BLENDFACTOR, D3DBLEND_INVDESTCOLOR, D3DBLEND_ONE,
                                    D3DBLEND_BLENDFACTOR };
    constexpr D3DBLEND kDst[15] = { D3DBLEND_ZERO, D3DBLEND_ZERO, D3DBLEND_INVSRCALPHA, D3DBLEND_ONE, D3DBLEND_ZERO,
                                    D3DBLEND_SRCCOLOR, D3DBLEND_ONE, D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLEND_ZERO, D3DBLEND_ONE,
                                    D3DBLEND_INVBLENDFACTOR, D3DBLEND_ONE, D3DBLEND_INVSRCALPHA, D3DBLEND_INVSRCALPHA };

    // s_filterModes 0x00AD8F40, anisotropic as ISetCaps 0x0068EE20 makes it on a device with MINFANISOTROPIC.
    constexpr D3DTEXTUREFILTERTYPE kFilters[6][3] = {
        { D3DTEXF_POINT, D3DTEXF_POINT, D3DTEXF_NONE },   { D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTEXF_NONE },
        { D3DTEXF_POINT, D3DTEXF_POINT, D3DTEXF_POINT },  { D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTEXF_POINT },
        { D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTEXF_LINEAR }, { D3DTEXF_ANISOTROPIC, D3DTEXF_LINEAR, D3DTEXF_LINEAR },
    };

} // namespace

namespace wxl::vulkan::tools::d3d9time {

    void D3d9Replay::TargetSize(uint32_t& w, uint32_t& h) const {
        w = m_width, h = m_height;
        if (m_colorId) {
            auto it = m_textures.find(m_colorId);
            if (it != m_textures.end()) w = (std::max)(it->second.rec.width, 1u), h = (std::max)(it->second.rec.height, 1u);
        }
    }

    IDirect3DSurface9* D3d9Replay::Surface(uint64_t id) {
        auto it = m_textures.find(id);
        if (it == m_textures.end() || !it->second.tex) return nullptr;
        IDirect3DSurface9* s = nullptr;
        if (it->second.rec.target == 1) static_cast<IDirect3DCubeTexture9*>(it->second.tex)->GetCubeMapSurface(D3DCUBEMAP_FACE_POSITIVE_X, 0, &s);
        else static_cast<IDirect3DTexture9*>(it->second.tex)->GetSurfaceLevel(0, &s);
        return s;
    }

    void D3d9Replay::ApplyTargets() {
        if (!m_targetsDirty) return;
        m_targetsDirty = false;
        IDirect3DSurface9* color = m_colorId ? Surface(m_colorId) : nullptr;
        m_dev->SetRenderTarget(0, color ? color : m_backbuffer);
        IDirect3DSurface9* depth = m_depthId ? Surface(m_depthId) : nullptr;
        if (!depth && color) {
            // CGxDeviceD3d::DeviceSetRenderTarget 0x0068F770: a colour target without depth gets a surface at least as large.
            uint32_t w = 0, h = 0;
            TargetSize(w, h);
            if (!m_rtDepth || m_rtDepthW < w || m_rtDepthH < h) {
                Release(m_rtDepth);
                m_rtDepthW = (std::max)(m_rtDepthW, w), m_rtDepthH = (std::max)(m_rtDepthH, h);
                m_dev->CreateDepthStencilSurface(m_rtDepthW, m_rtDepthH, D3DFMT_D24S8, D3DMULTISAMPLE_NONE, 0, FALSE, &m_rtDepth, nullptr);
            }
            m_dev->SetDepthStencilSurface(m_rtDepth);
        } else {
            m_dev->SetDepthStencilSurface(depth ? depth : m_backDepth);
        }
        if (color) color->Release();
        if (depth) depth->Release();
    }

    void D3d9Replay::ApplyViewport() {
        uint32_t w = 0, h = 0;
        TargetSize(w, h);
        const float  fw = static_cast<float>(w), fh = static_cast<float>(h);
        const float* v  = m_state.viewport;
        // As GxReplay.cpp CurrentViewport, without the half pixel (D3D9's own).
        const float  vx = std::floor(v[0] * fw + 0.5f);
        const float  vy = m_colorId == 0 ? std::floor((1.0f - v[3]) * fh + 0.5f) : std::floor(v[2] * fh);
        D3DVIEWPORT9 vp = {};
        vp.X            = static_cast<DWORD>((std::max)(vx, 0.0f));
        vp.Y            = static_cast<DWORD>((std::max)(vy, 0.0f));
        vp.Width        = static_cast<DWORD>((std::max)(1.0f, std::floor(v[1] * fw - vx + 0.5f)));
        vp.Height       = static_cast<DWORD>((std::max)(1.0f, std::floor((1.0f - v[2]) * fh - vy + 0.5f)));
        if (vp.X > w) vp.X = w;
        if (vp.Y > h) vp.Y = h;
        if (vp.Width > w - vp.X) vp.Width = w - vp.X;
        if (vp.Height > h - vp.Y) vp.Height = h - vp.Y;
        vp.MinZ         = v[4];
        vp.MaxZ         = v[5];
        m_dev->SetViewport(&vp);
    }

    IDirect3DVertexDeclaration9* D3d9Replay::Declaration(const std::vector<D3DVERTEXELEMENT9>& elements) {
        std::string key(reinterpret_cast<const char*>(elements.data()), elements.size() * sizeof(D3DVERTEXELEMENT9));
        auto it = m_decls.find(key);
        if (it != m_decls.end()) return it->second;
        IDirect3DVertexDeclaration9* d = nullptr;
        m_dev->CreateVertexDeclaration(elements.data(), &d);
        m_decls[key] = d;
        return d;
    }

    bool D3d9Replay::OnDraw(const cap::DrawRecord& draw) {
        if (draw.count == 0) return true;
        const uint64_t vsId = m_rs[kRsVertexShader].object, psId = m_rs[kRsPixelShader].object;
        if (!vsId || !psId) {
            ++m_skippedFixed;
            return true;
        }
        auto vs = m_shaders.find(vsId), ps = m_shaders.find(psId);
        if (vs == m_shaders.end() || ps == m_shaders.end() || !vs->second.object || !ps->second.object) {
            ++m_skippedShader;
            return true;
        }
        ApplyTargets();
        ApplyViewport();

        // Vertex streams and declaration, as GxReplay.cpp DrawOne binds them.
        static constexpr BYTE kUsage[14] = { D3DDECLUSAGE_POSITION, D3DDECLUSAGE_BLENDWEIGHT, D3DDECLUSAGE_BLENDINDICES, D3DDECLUSAGE_NORMAL,
                                             D3DDECLUSAGE_COLOR, D3DDECLUSAGE_COLOR, D3DDECLUSAGE_TEXCOORD, D3DDECLUSAGE_TEXCOORD,
                                             D3DDECLUSAGE_TEXCOORD, D3DDECLUSAGE_TEXCOORD, D3DDECLUSAGE_TEXCOORD, D3DDECLUSAGE_TEXCOORD,
                                             D3DDECLUSAGE_TEXCOORD, D3DDECLUSAGE_TEXCOORD };
        static constexpr BYTE kIndex[14] = { 0, 0, 0, 0, 0, 1, 0, 1, 2, 3, 4, 5, 6, 7 };
        static constexpr BYTE kType[7]   = { D3DDECLTYPE_D3DCOLOR, D3DDECLTYPE_UBYTE4, D3DDECLTYPE_UBYTE4N, D3DDECLTYPE_FLOAT2,
                                             D3DDECLTYPE_FLOAT3, D3DDECLTYPE_SHORT2, D3DDECLTYPE_FLOAT1 };
        std::vector<D3DVERTEXELEMENT9> elements;
        uint64_t streamIds[8] = {};
        uint32_t strides[8] = {}, streams = 0;
        for (uint32_t a = 0; a < cap::kVertexAttribs; ++a) {
            const cap::VertexAttrib& at = m_state.attribs[a];
            if (!at.buffer || !(m_state.primVertexMask & (1u << a)) || at.attrib >= 14 || at.type >= 7) continue;
            auto b = m_buffers.find(at.buffer);
            if (b == m_buffers.end()) continue;
            auto p = m_pools.find(b->second.pool);
            if (p == m_pools.end() || !p->second.vb) continue;
            const uint32_t stride = b->second.itemSize ? b->second.itemSize : m_state.primVertexSize;
            uint32_t s = 0;
            while (s < streams && !(streamIds[s] == at.buffer && strides[s] == stride)) ++s;
            if (s == streams) {
                if (streams == 8) continue;
                streamIds[s] = at.buffer, strides[s] = stride, ++streams;
                m_dev->SetStreamSource(s, p->second.vb, b->second.index, stride);
            }
            elements.push_back({ static_cast<WORD>(s), static_cast<WORD>(at.offset), kType[at.type], D3DDECLMETHOD_DEFAULT, kUsage[at.attrib], kIndex[at.attrib] });
        }
        if (!streams) return true;
        elements.push_back(D3DDECL_END());
        m_dev->SetVertexDeclaration(Declaration(elements));
        m_dev->SetVertexShader(static_cast<IDirect3DVertexShader9*>(vs->second.object));
        m_dev->SetPixelShader(static_cast<IDirect3DPixelShader9*>(ps->second.object));
        if (m_dirty[0]) m_dev->SetVertexShaderConstantF(0, &m_regs[0][0][0], 256);
        if (m_dirty[1]) m_dev->SetPixelShaderConstantF(0, &m_regs[1][0][0], ps->second.major >= 3 ? 224 : 32);
        m_dirty[0] = m_dirty[1] = false;

        for (uint32_t s = 0; s < 16; ++s) {
            const uint64_t id = m_rs[kRsTexture0 + s].object;
            auto           it = id ? m_textures.find(id) : m_textures.end();
            if (it == m_textures.end() || !it->second.tex) {
                m_dev->SetTexture(s, nullptr);
                continue;
            }
            // CGxDeviceD3d::ISetTexture 0x006A4900.
            const uint32_t f = it->second.rec.flags;
            m_dev->SetTexture(s, it->second.tex);
            const auto& filter = kFilters[(std::min)(f & 7u, 5u)];
            m_dev->SetSamplerState(s, D3DSAMP_MINFILTER, filter[0]);
            m_dev->SetSamplerState(s, D3DSAMP_MAGFILTER, filter[1]);
            m_dev->SetSamplerState(s, D3DSAMP_MIPFILTER, filter[2]);
            m_dev->SetSamplerState(s, D3DSAMP_ADDRESSU, (f & 8u) ? D3DTADDRESS_WRAP : D3DTADDRESS_CLAMP);
            m_dev->SetSamplerState(s, D3DSAMP_ADDRESSV, (f & 16u) ? D3DTADDRESS_WRAP : D3DTADDRESS_CLAMP);
            m_dev->SetSamplerState(s, D3DSAMP_MAXANISOTROPY, (std::max)((f >> 9) & 0x1Fu, 1u));
        }

        const bool zTest  = (m_state.appMasterEnables & (1u << 2)) && m_rs[kRsDepthTest].words[0];
        const bool zWrite = (m_state.appMasterEnables & (1u << 3)) && m_rs[kRsDepthWrite].words[0];
        static constexpr D3DCMPFUNC kZ[4] = { D3DCMP_LESSEQUAL, D3DCMP_EQUAL, D3DCMP_GREATEREQUAL, D3DCMP_LESS };
        m_dev->SetRenderState(D3DRS_ZENABLE, zTest ? D3DZB_TRUE : D3DZB_FALSE);
        m_dev->SetRenderState(D3DRS_ZWRITEENABLE, zWrite);
        m_dev->SetRenderState(D3DRS_ZFUNC, kZ[m_rs[kRsDepthFunc].words[0] < 4 ? m_rs[kRsDepthFunc].words[0] : 0]);
        const uint32_t cull = (m_state.appMasterEnables & (1u << 5)) ? m_rs[kRsCulling].words[0] : 0u;
        m_dev->SetRenderState(D3DRS_CULLMODE, cull == 0 ? D3DCULL_NONE : cull == 1 ? D3DCULL_CW : D3DCULL_CCW);
        const uint32_t colorWrite = (m_state.appMasterEnables & (1u << 4)) ? m_rs[kRsColorWrite].words[0] & 0xFu : 0u;
        m_dev->SetRenderState(D3DRS_COLORWRITEENABLE, colorWrite);
        const uint32_t mode = m_rs[kRsBlendingMode].words[0];
        m_dev->SetRenderState(D3DRS_ALPHABLENDENABLE, mode >= 2 && mode < 15);
        if (mode >= 2 && mode < 15) {
            m_dev->SetRenderState(D3DRS_SRCBLEND, kSrc[mode]);
            m_dev->SetRenderState(D3DRS_DESTBLEND, kDst[mode]);
        }
        const int32_t alphaRef = static_cast<int32_t>(m_rs[kRsAlphaRef].words[0]);
        m_dev->SetRenderState(D3DRS_ALPHATESTENABLE, alphaRef > 0);
        m_dev->SetRenderState(D3DRS_ALPHAFUNC, D3DCMP_GREATEREQUAL);
        m_dev->SetRenderState(D3DRS_ALPHAREF, static_cast<DWORD>(std::clamp(alphaRef, 0, 255)));
        m_dev->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);

        static constexpr D3DPRIMITIVETYPE kPrim[6] = { D3DPT_POINTLIST, D3DPT_LINELIST, D3DPT_LINESTRIP, D3DPT_TRIANGLELIST, D3DPT_TRIANGLESTRIP, D3DPT_TRIANGLEFAN };
        const uint32_t prim = (std::min)(draw.primType, 5u);
        const uint32_t n    = draw.count;
        const UINT primitives = prim == 0 ? n : prim == 1 ? n / 2 : prim == 2 ? n - 1 : prim == 3 ? n / 3 : n - 2;
        if (!primitives) return true;

        const bool timed = m_profiling && m_draws.size() < kMaxDraws;
        if (timed) m_stamps[2 + 2 * m_draws.size()]->Issue(D3DISSUE_END);
        if (draw.batches != 0) {
            auto b = m_buffers.find(m_state.primIndexBuf);
            if (b == m_buffers.end()) return Abandon(timed);
            auto p = m_pools.find(b->second.pool);
            if (p == m_pools.end() || !p->second.ib) return Abandon(timed);
            const uint32_t idxBytes = p->second.rec.target == 2 ? 4u : 2u;
            m_dev->SetIndices(p->second.ib);
            const UINT minIndex = draw.minIndex, vertices = draw.maxIndex >= draw.minIndex ? draw.maxIndex - draw.minIndex + 1 : 1;
            m_dev->DrawIndexedPrimitive(kPrim[prim], 0, minIndex, vertices, b->second.index / idxBytes + draw.start, primitives);
        } else {
            m_dev->DrawPrimitive(kPrim[prim], draw.start, primitives);
        }
        ++m_drawn;
        if (timed) {
            m_stamps[3 + 2 * m_draws.size()]->Issue(D3DISSUE_END);
            uint32_t w = 0, h = 0;
            TargetSize(w, h);
            Timed t;
            t.count = n;
            t.vs    = vs->second.name;
            t.ps    = ps->second.name;
            t.pass  = std::format("{}x{} {}{}", w, h, m_colorId ? "color texture" : "backbuffer", m_depthId ? " + depth texture" : "");
            m_draws.push_back(std::move(t));
        }
        return true;
    }

    bool D3d9Replay::Abandon(bool timed) {
        // The begin stamp issued is reissued by the next draw (a D3D9 query may be issued again).
        (void)timed;
        return true;
    }

} // namespace wxl::vulkan::tools::d3d9time
