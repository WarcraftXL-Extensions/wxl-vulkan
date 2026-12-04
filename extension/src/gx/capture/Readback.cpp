// D3D9 readbacks of the capture's own mode (Readback.hpp): ReadSurface copies a surface's texels to system memory, and
// ResolvePendingDefaultTextures draws the default-pool textures of the frame into an atlas to read them (D3dReadbackGuard
// restores the device's state after). It writes into the frame's texture writer and never into the client's state.

#include "gx/capture/Readback.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/Textures.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    bool ReadSurface(IDirect3DDevice9* d3d, IDirect3DSurface9* surface, uint32_t format,
                     std::vector<uint8_t>& out, uint32_t& width, uint32_t& height)
    {
        D3DSURFACE_DESC desc;
        if (FAILED(surface->GetDesc(&desc))) return false;
        width  = desc.Width;
        height = desc.Height;

        IDirect3DSurface9* readable = surface;
        IDirect3DSurface9* copy     = nullptr;

        if (desc.Pool == D3DPOOL_DEFAULT)
        {
            if (!(desc.Usage & D3DUSAGE_RENDERTARGET) ||
                FAILED(d3d->CreateOffscreenPlainSurface(desc.Width, desc.Height, desc.Format, D3DPOOL_SYSTEMMEM, &copy, nullptr)))
            {
                return false;
            }
            if (FAILED(d3d->GetRenderTargetData(surface, copy)))
            {
                copy->Release();
                return false;
            }
            readable = copy;
        }

        D3DLOCKED_RECT locked;
        const bool ok = SUCCEEDED(readable->LockRect(&locked, nullptr, D3DLOCK_READONLY));
        if (ok)
        {
            const uint32_t pitch = Pitch(format, desc.Width);
            const uint32_t rows  = Rows(format, desc.Height);
            out.resize(static_cast<size_t>(pitch) * rows);
            for (uint32_t r = 0; r < rows; r++)
            {
                std::memcpy(out.data() + static_cast<size_t>(r) * pitch,
                            static_cast<const uint8_t*>(locked.pBits) + static_cast<size_t>(r) * locked.Pitch, pitch);
            }
            readable->UnlockRect();
        }
        if (copy) copy->Release();
        return ok;
    }

    struct D3dReadbackGuard
    {
        IDirect3DDevice9*            d3d = nullptr;
        IDirect3DSurface9*           rt0 = nullptr;
        IDirect3DSurface9*           ds  = nullptr;
        D3DVIEWPORT9                 vp{};
        DWORD                        fvf = 0;
        IDirect3DVertexDeclaration9* vdecl = nullptr;
        IDirect3DVertexShader9*      vs  = nullptr;
        IDirect3DPixelShader9*       ps  = nullptr;
        IDirect3DBaseTexture9*       tex0 = nullptr;
        IDirect3DVertexBuffer9*      vb0 = nullptr;
        UINT                         vbOffset = 0;
        UINT                         vbStride = 0;
        static constexpr D3DRENDERSTATETYPE kRsIds[11] = {
            D3DRS_ZENABLE, D3DRS_ALPHABLENDENABLE, D3DRS_ALPHATESTENABLE, D3DRS_CULLMODE,
            D3DRS_SCISSORTESTENABLE, D3DRS_FOGENABLE, D3DRS_LIGHTING, D3DRS_CLIPPLANEENABLE,
            D3DRS_FILLMODE, D3DRS_COLORWRITEENABLE, D3DRS_SRGBWRITEENABLE
        };
        DWORD rsVals[11]{};
        DWORD tss0[6]{};
        DWORD tss1ColorOp = 0, tss1AlphaOp = 0;
        DWORD smp0[8]{};

        explicit D3dReadbackGuard(IDirect3DDevice9* dev) : d3d(dev)
        {
            if (!d3d) return;
            d3d->GetRenderTarget(0, &rt0);
            d3d->GetDepthStencilSurface(&ds);
            d3d->GetViewport(&vp);
            d3d->GetFVF(&fvf);
            d3d->GetVertexDeclaration(&vdecl);
            d3d->GetVertexShader(&vs);
            d3d->GetPixelShader(&ps);
            d3d->GetTexture(0, &tex0);
            d3d->GetStreamSource(0, &vb0, &vbOffset, &vbStride);
            for (size_t i = 0; i < 11; i++) d3d->GetRenderState(kRsIds[i], &rsVals[i]);
            d3d->GetTextureStageState(0, D3DTSS_COLOROP, &tss0[0]);
            d3d->GetTextureStageState(0, D3DTSS_COLORARG1, &tss0[1]);
            d3d->GetTextureStageState(0, D3DTSS_ALPHAOP, &tss0[2]);
            d3d->GetTextureStageState(0, D3DTSS_ALPHAARG1, &tss0[3]);
            d3d->GetTextureStageState(0, D3DTSS_TEXCOORDINDEX, &tss0[4]);
            d3d->GetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, &tss0[5]);
            d3d->GetTextureStageState(1, D3DTSS_COLOROP, &tss1ColorOp);
            d3d->GetTextureStageState(1, D3DTSS_ALPHAOP, &tss1AlphaOp);
            d3d->GetSamplerState(0, D3DSAMP_MINFILTER, &smp0[0]);
            d3d->GetSamplerState(0, D3DSAMP_MAGFILTER, &smp0[1]);
            d3d->GetSamplerState(0, D3DSAMP_MIPFILTER, &smp0[2]);
            d3d->GetSamplerState(0, D3DSAMP_ADDRESSU, &smp0[3]);
            d3d->GetSamplerState(0, D3DSAMP_ADDRESSV, &smp0[4]);
            d3d->GetSamplerState(0, D3DSAMP_ADDRESSW, &smp0[5]);
            d3d->GetSamplerState(0, D3DSAMP_SRGBTEXTURE, &smp0[6]);
            d3d->GetSamplerState(0, D3DSAMP_MAXMIPLEVEL, &smp0[7]);
        }

        ~D3dReadbackGuard()
        {
            if (!d3d) return;
            d3d->SetTexture(0, tex0);
            if (tex0) tex0->Release();
            d3d->SetStreamSource(0, vb0, vbOffset, vbStride);
            if (vb0) vb0->Release();
            d3d->SetRenderTarget(0, rt0);
            if (rt0) rt0->Release();
            d3d->SetDepthStencilSurface(ds);
            if (ds) ds->Release();
            d3d->SetViewport(&vp);
            d3d->SetVertexShader(vs);
            if (vs) vs->Release();
            d3d->SetPixelShader(ps);
            if (ps) ps->Release();
            if (vdecl)
            {
                d3d->SetVertexDeclaration(vdecl);
                vdecl->Release();
            }
            else if (fvf)
            {
                d3d->SetFVF(fvf);
            }
            for (size_t i = 0; i < 11; i++) d3d->SetRenderState(kRsIds[i], rsVals[i]);
            d3d->SetTextureStageState(0, D3DTSS_COLOROP, tss0[0]);
            d3d->SetTextureStageState(0, D3DTSS_COLORARG1, tss0[1]);
            d3d->SetTextureStageState(0, D3DTSS_ALPHAOP, tss0[2]);
            d3d->SetTextureStageState(0, D3DTSS_ALPHAARG1, tss0[3]);
            d3d->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, tss0[4]);
            d3d->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, tss0[5]);
            d3d->SetTextureStageState(1, D3DTSS_COLOROP, tss1ColorOp);
            d3d->SetTextureStageState(1, D3DTSS_ALPHAOP, tss1AlphaOp);
            d3d->SetSamplerState(0, D3DSAMP_MINFILTER, smp0[0]);
            d3d->SetSamplerState(0, D3DSAMP_MAGFILTER, smp0[1]);
            d3d->SetSamplerState(0, D3DSAMP_MIPFILTER, smp0[2]);
            d3d->SetSamplerState(0, D3DSAMP_ADDRESSU, smp0[3]);
            d3d->SetSamplerState(0, D3DSAMP_ADDRESSV, smp0[4]);
            d3d->SetSamplerState(0, D3DSAMP_ADDRESSW, smp0[5]);
            d3d->SetSamplerState(0, D3DSAMP_SRGBTEXTURE, smp0[6]);
            d3d->SetSamplerState(0, D3DSAMP_MAXMIPLEVEL, smp0[7]);
        }
    };

    void ResolvePendingDefaultTextures(IDirect3DDevice9* d3d, FILE* outFile, uint64_t& writtenBytes, bool& writeOk,
                                       wxl::vulkan::extension::gx::capture::LiveWriteFn liveWrite, void* liveUser)
    {
        if (!d3d || s_pendingDefaultTex.empty()) return;

        auto flushTexChunk = [&]() {
            const auto& bytes = s_texOut.Bytes();
            if (!bytes.empty())
            {
                if (liveWrite && writeOk)
                {
                    if (!liveWrite(liveUser, bytes.data(), static_cast<uint32_t>(bytes.size()))) writeOk = false;
                }
                else if (outFile && writeOk)
                {
                    if (std::fwrite(bytes.data(), 1, bytes.size(), outFile) != bytes.size()) writeOk = false;
                }
                writtenBytes += bytes.size();
                s_texOut.Clear();
            }
        };

        D3dReadbackGuard guard(d3d);
        d3d->SetDepthStencilSurface(nullptr);
        d3d->SetVertexShader(nullptr);
        d3d->SetPixelShader(nullptr);
        d3d->SetRenderState(D3DRS_ZENABLE, FALSE);
        d3d->SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE);
        d3d->SetRenderState(D3DRS_ALPHATESTENABLE, FALSE);
        d3d->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        d3d->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
        d3d->SetRenderState(D3DRS_FOGENABLE, FALSE);
        d3d->SetRenderState(D3DRS_LIGHTING, FALSE);
        d3d->SetRenderState(D3DRS_CLIPPLANEENABLE, 0);
        d3d->SetRenderState(D3DRS_FILLMODE, D3DFILL_SOLID);
        d3d->SetRenderState(D3DRS_COLORWRITEENABLE, 0xFu);
        d3d->SetRenderState(D3DRS_SRGBWRITEENABLE, FALSE);
        d3d->SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1);
        d3d->SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
        d3d->SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1);
        d3d->SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
        d3d->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0);
        d3d->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
        d3d->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_DISABLE);
        d3d->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_DISABLE);
        d3d->SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT);
        d3d->SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT);
        d3d->SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
        d3d->SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
        d3d->SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
        d3d->SetSamplerState(0, D3DSAMP_ADDRESSW, D3DTADDRESS_CLAMP);
        d3d->SetSamplerState(0, D3DSAMP_SRGBTEXTURE, 0);
        d3d->SetSamplerState(0, D3DSAMP_MAXMIPLEVEL, 0);

        IDirect3DSurface9* rtSurf  = nullptr;
        IDirect3DSurface9* sysSurf = nullptr;
        uint32_t           capW = 0, capH = 0;

        auto ensureScratch = [&](uint32_t w, uint32_t h) -> bool {
            if (w <= capW && h <= capH && rtSurf && sysSurf) return true;
            if (rtSurf) { rtSurf->Release(); rtSurf = nullptr; }
            if (sysSurf) { sysSurf->Release(); sysSurf = nullptr; }
            capW = (std::max)(capW, w);
            capH = (std::max)(capH, h);
            if (FAILED(d3d->CreateRenderTarget(capW, capH, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &rtSurf, nullptr)) ||
                FAILED(d3d->CreateOffscreenPlainSurface(capW, capH, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &sysSurf, nullptr)))
            {
                if (rtSurf) { rtSurf->Release(); rtSurf = nullptr; }
                if (sysSurf) { sysSurf->Release(); sysSurf = nullptr; }
                capW = capH = 0;
                return false;
            }
            d3d->SetRenderTarget(0, rtSurf);
            return true;
        };

        auto emitTex = [&](cap::TextureRecord rec, const std::vector<uint8_t>* faces, uint32_t faceCount, uint32_t w, uint32_t h) {
            const size_t st = s_texOut.Begin(cap::kChunkTexture);
            s_texOut.PutRecord(rec);
            for (uint32_t face = 0; face < faceCount; face++)
            {
                if (faces[face].empty()) continue;
                cap::TextureLevel lvl = { face, 0, w, h, w * 4, 2, static_cast<uint32_t>(faces[face].size()), 0 };
                s_texOut.PutRecord(lvl);
                s_texOut.Put(faces[face].data(), faces[face].size());
            }
            s_texOut.End(st);
            flushTexChunk();
            s_stats.textures++;
        };

        auto emitUnreadable = [&](cap::TextureRecord rec) {
            rec.levels     = 0;
            rec.unreadable = 1;
            emitTex(rec, nullptr, 0, 0, 0);
        };

        // Pixel shader ps_3_0 to sample the cubemaps: texld r0, v0, s0; mov oC0, r0
        static const DWORD kCubePsTokens[] = {
            0xFFFF0300u,
            0x0200001Fu, 0x80000005u, 0x900F0000u,
            0x0200001Fu, 0x98000000u, 0xA00F0800u,
            0x03000042u, 0x800F0000u, 0x90E40000u, 0xA0E40800u,
            0x02000001u, 0x800F0800u, 0x80E40000u,
            0x0000FFFFu
        };
        IDirect3DPixelShader9* cubePs = nullptr;
        std::vector<uint8_t>   pixels;

        // 2D packing into a scratch atlas (2048x2048 -> 16 MiB of address space) to group the GPU syncs of
        // GetRenderTargetData.
        constexpr uint32_t kAtlasSize = 2048;
        struct Placed2D
        {
            cap::TextureRecord rec;
            uint32_t           x, y, w, h;
        };
        std::vector<Placed2D> placed;
        uint32_t curX = 0, curY = 0, rowH = 0;
        bool     inAtlas2D = false;

        auto flushAtlas = [&]() {
            if (placed.empty()) return;
            D3DLOCKED_RECT locked{};
            const bool lockedOk = SUCCEEDED(d3d->GetRenderTargetData(rtSurf, sysSurf)) &&
                                  SUCCEEDED(sysSurf->LockRect(&locked, nullptr, D3DLOCK_READONLY));
            for (Placed2D& p : placed)
            {
                if (!lockedOk)
                {
                    emitUnreadable(p.rec);
                    continue;
                }
                pixels.resize(static_cast<size_t>(p.w) * p.h * 4);
                const size_t rowBytes = static_cast<size_t>(p.w) * 4;
                for (uint32_t y = 0; y < p.h; y++)
                {
                    std::memcpy(pixels.data() + static_cast<size_t>(y) * rowBytes,
                                static_cast<const uint8_t*>(locked.pBits) + static_cast<size_t>(p.y + y) * locked.Pitch + static_cast<size_t>(p.x) * 4,
                                rowBytes);
                }
                p.rec.format     = 2; // GxTex_Argb8888
                p.rec.levels     = 1u;
                p.rec.unreadable = 0u;
                emitTex(p.rec, &pixels, 1u, p.w, p.h);
            }
            if (lockedOk) sysSurf->UnlockRect();
            placed.clear();
            curX = curY = rowH = 0;
        };

        for (PendingDefaultTex& item : s_pendingDefaultTex)
        {
            if (!item.base) continue;
            cap::TextureRecord rec = item.record;
            const uint32_t       w = rec.width ? rec.width : 1u;
            const uint32_t       h = rec.height ? rec.height : 1u;

            if (w > 4096 || h > 4096)
            {
                emitUnreadable(rec);
                item.base->Release();
                item.base = nullptr;
                continue;
            }

            if (rec.target == off::kGxTexCubeMap)
            {
                flushAtlas();
                inAtlas2D = false;

                if (!ensureScratch(w, h))
                {
                    emitUnreadable(rec);
                    item.base->Release();
                    item.base = nullptr;
                    continue;
                }

                if (!cubePs) d3d->CreatePixelShader(kCubePsTokens, &cubePs);
                if (!cubePs)
                {
                    emitUnreadable(rec);
                    item.base->Release();
                    item.base = nullptr;
                    continue;
                }

                d3d->SetTexture(0, item.base);
                const D3DVIEWPORT9 vp = { 0, 0, w, h, 0.0f, 1.0f };
                d3d->SetViewport(&vp);
                d3d->SetPixelShader(cubePs);
                d3d->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1 | D3DFVF_TEXCOORDSIZE3(0));

                const float lw = static_cast<float>(w), lh = static_cast<float>(h);
                struct CubeV { float x, y, z, rhw, tx, ty, tz; };
                auto dirFor = [](uint32_t face, float u, float v, float& dx, float& dy, float& dz) {
                    switch (face)
                    {
                    case 0: dx =  1.0f; dy = -v;    dz = -u;    break;
                    case 1: dx = -1.0f; dy = -v;    dz =  u;    break;
                    case 2: dx =  u;    dy =  1.0f; dz =  v;    break;
                    case 3: dx =  u;    dy = -1.0f; dz = -v;    break;
                    case 4: dx =  u;    dy = -v;    dz =  1.0f; break;
                    default:dx = -u;    dy = -v;    dz = -1.0f; break;
                    }
                };

                std::vector<uint8_t> faceBytes[6];
                uint32_t             okFaces = 0;
                for (uint32_t face = 0; face < 6; face++)
                {
                    CubeV q[4] = {
                        { -0.5f,      -0.5f,      0.0f, 1.0f, 0, 0, 0 },
                        { lw - 0.5f,  -0.5f,      0.0f, 1.0f, 0, 0, 0 },
                        { -0.5f,      lh - 0.5f,  0.0f, 1.0f, 0, 0, 0 },
                        { lw - 0.5f,  lh - 0.5f,  0.0f, 1.0f, 0, 0, 0 },
                    };
                    const float uv[4][2] = { { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, 1 } };
                    for (int k = 0; k < 4; k++) dirFor(face, uv[k][0], uv[k][1], q[k].tx, q[k].ty, q[k].tz);
                    d3d->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, q, sizeof(CubeV));

                    const RECT rc = { 0, 0, static_cast<LONG>(w), static_cast<LONG>(h) };
                    D3DLOCKED_RECT locked;
                    if (SUCCEEDED(d3d->GetRenderTargetData(rtSurf, sysSurf)) &&
                        SUCCEEDED(sysSurf->LockRect(&locked, &rc, D3DLOCK_READONLY)))
                    {
                        faceBytes[face].resize(static_cast<size_t>(w) * h * 4);
                        for (uint32_t y = 0; y < h; y++)
                        {
                            std::memcpy(faceBytes[face].data() + static_cast<size_t>(y) * w * 4,
                                        static_cast<const uint8_t*>(locked.pBits) + static_cast<size_t>(y) * locked.Pitch,
                                        static_cast<size_t>(w) * 4);
                        }
                        sysSurf->UnlockRect();
                        okFaces++;
                    }
                }

                rec.format     = 2; // GxTex_Argb8888
                rec.levels     = okFaces;
                rec.unreadable = okFaces == 0 ? 1u : 0u;
                emitTex(rec, faceBytes, 6u, w, h);
            }
            else
            {
                const uint32_t needW = (std::max)(kAtlasSize, w);
                const uint32_t needH = (std::max)(kAtlasSize, h);
                if (needW > capW || needH > capH)
                {
                    flushAtlas();
                    inAtlas2D = false;
                }
                if (!ensureScratch(needW, needH))
                {
                    emitUnreadable(rec);
                    item.base->Release();
                    item.base = nullptr;
                    continue;
                }

                if (curX + w > capW)
                {
                    curX = 0;
                    curY += rowH;
                    rowH = 0;
                }
                if (curY + h > capH)
                {
                    flushAtlas();
                }

                if (!inAtlas2D)
                {
                    const D3DVIEWPORT9 vp = { 0, 0, capW, capH, 0.0f, 1.0f };
                    d3d->SetViewport(&vp);
                    d3d->SetPixelShader(nullptr);
                    d3d->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1);
                    inAtlas2D = true;
                }

                d3d->SetTexture(0, item.base);
                const float x0 = static_cast<float>(curX) - 0.5f;
                const float y0 = static_cast<float>(curY) - 0.5f;
                const float x1 = static_cast<float>(curX + w) - 0.5f;
                const float y1 = static_cast<float>(curY + h) - 0.5f;
                struct QuadV { float x, y, z, rhw, u, v; };
                const QuadV q[4] = {
                    { x0, y0, 0.0f, 1.0f, 0.0f, 0.0f },
                    { x1, y0, 0.0f, 1.0f, 1.0f, 0.0f },
                    { x0, y1, 0.0f, 1.0f, 0.0f, 1.0f },
                    { x1, y1, 0.0f, 1.0f, 1.0f, 1.0f },
                };
                d3d->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, q, sizeof(QuadV));

                placed.push_back({ rec, curX, curY, w, h });
                curX += w;
                rowH = (std::max)(rowH, h);
            }

            item.base->Release();
            item.base = nullptr;
        }

        flushAtlas();
        d3d->SetTexture(0, nullptr);
        s_pendingDefaultTex.clear();
        if (cubePs) cubePs->Release();
        if (sysSurf) sysSurf->Release();
        if (rtSurf) rtSurf->Release();
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
