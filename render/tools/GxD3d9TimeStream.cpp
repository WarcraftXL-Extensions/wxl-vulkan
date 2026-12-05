// The capture stream of wxl-vulkan-gx-d3d9-time: states, registers, programs, textures and buffers made on the
// D3D9 device as the stream gives them, clears, and what is skipped.

#include "GxD3d9Time.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

    D3DFORMAT MapFormat(uint32_t gx) {
        switch (gx) {
            case 1: return D3DFMT_A8B8G8R8;
            case 2: return D3DFMT_A8R8G8B8;
            case 3: return D3DFMT_A4R4G4B4;
            case 4: return D3DFMT_A1R5G5B5;
            case 5: return D3DFMT_R5G6B5;
            case 6: return D3DFMT_DXT1;
            case 7: return D3DFMT_DXT3;
            case 8: return D3DFMT_DXT5;
            case 9: return D3DFMT_V8U8;
            case 10: return D3DFMT_G16R16F;
            case 11: return D3DFMT_R32F;
            case 12: return D3DFMT_D24X8;
            default: return D3DFMT_UNKNOWN;
        }
    }

    bool Compressed(uint32_t gx) { return gx >= 6 && gx <= 8; }

} // namespace

namespace wxl::vulkan::tools::d3d9time {

    bool D3d9Replay::OnHeader(const cap::FileHeader& h) {
        if (m_dev) return true;
        return Init(h.width, h.height);
    }

    bool D3d9Replay::OnState(const cap::DeviceState& s) {
        if (s.targetTexture[0] != m_state.targetTexture[0] || s.targetTexture[1] != m_state.targetTexture[1]) m_targetsDirty = true;
        m_state = s;
        return true;
    }

    bool D3d9Replay::OnRenderStates(const cap::RenderState (&rs)[cap::kRenderStates]) {
        std::memcpy(m_rs, rs, sizeof(m_rs));
        return true;
    }

    bool D3d9Replay::OnRegisters(const cap::RegisterFile (&files)[2]) {
        for (int s = 0; s < 2; ++s) std::memcpy(m_regs[s], files[s].rows, sizeof(m_regs[s]));
        m_dirty[0] = m_dirty[1] = true;
        return true;
    }

    bool D3d9Replay::OnConstants(uint32_t target, uint32_t first, uint32_t rows, const float* data) {
        if (target <= 1 && first <= 256 && rows <= 256 - first) {
            std::memcpy(&m_regs[target][first][0], data, rows * 16);
            m_dirty[target] = true;
        }
        return true;
    }

    bool D3d9Replay::OnShader(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code) {
        if (m_shaders.contains(rec.id) || !rec.codeSize || !code) return true;
        Shader sh;
        sh.target = rec.target;
        sh.name   = std::string(name);
        const DWORD* tokens = reinterpret_cast<const DWORD*>(code);
        sh.major = (tokens[0] >> 8) & 0xFF;
        HRESULT hr = rec.target == 0 ? m_dev->CreateVertexShader(tokens, reinterpret_cast<IDirect3DVertexShader9**>(&sh.object))
                                     : m_dev->CreatePixelShader(tokens, reinterpret_cast<IDirect3DPixelShader9**>(&sh.object));
        if (FAILED(hr)) sh.object = nullptr;
        m_shaders[rec.id] = std::move(sh);
        return true;
    }

    bool D3d9Replay::OnTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) {
        if (rec.unreadable) return true;
        if (m_steady && m_textures.contains(rec.id)) return true;
        const D3DFORMAT fmt = MapFormat(rec.format);
        if (fmt == D3DFMT_UNKNOWN) return true;
        uint32_t mips = 1;
        for (const auto& l : levels) mips = (std::max)(mips, l.header.mip + 1);
        Texture& t = m_textures[rec.id];
        const bool rt = (rec.flags & 0x80u) != 0;
        const bool depth = rec.format == 12;
        if (!t.tex || t.rec.width != rec.width || t.rec.height != rec.height || t.rec.format != rec.format || t.mips != mips) {
            Release(t.tex);
            const DWORD usage = depth ? D3DUSAGE_DEPTHSTENCIL : rt ? D3DUSAGE_RENDERTARGET : 0;
            const D3DPOOL pool = (depth || rt) ? D3DPOOL_DEFAULT : D3DPOOL_MANAGED;
            const UINT    lv   = (depth || rt) ? 1 : mips;
            HRESULT hr = rec.target == 1
                             ? m_dev->CreateCubeTexture((std::max)(rec.width, 1u), lv, usage, fmt, pool, reinterpret_cast<IDirect3DCubeTexture9**>(&t.tex), nullptr)
                             : m_dev->CreateTexture((std::max)(rec.width, 1u), (std::max)(rec.height, 1u), lv, usage, fmt, pool,
                                                    reinterpret_cast<IDirect3DTexture9**>(&t.tex), nullptr);
            if (FAILED(hr)) {
                t.tex = nullptr;
                return true;
            }
        }
        t.rec  = rec;
        t.mips = mips;
        if (depth || rt) return true;
        for (const auto& l : levels) {
            if (!l.bytes || l.header.mip >= mips) continue;
            D3DLOCKED_RECT lr = {};
            HRESULT        hr = rec.target == 1 ? static_cast<IDirect3DCubeTexture9*>(t.tex)->LockRect(static_cast<D3DCUBEMAP_FACES>(l.header.face), l.header.mip, &lr, nullptr, 0)
                                                : static_cast<IDirect3DTexture9*>(t.tex)->LockRect(l.header.mip, &lr, nullptr, 0);
            if (FAILED(hr)) continue;
            const uint32_t rows     = Compressed(rec.format) ? (l.header.height + 3) / 4 : l.header.height;
            const uint32_t rowBytes = (std::min)(l.header.pitch, static_cast<uint32_t>(lr.Pitch));
            for (uint32_t y = 0; y < rows && static_cast<size_t>(y + 1) * l.header.pitch <= l.header.size + l.header.pitch; ++y) {
                if (static_cast<size_t>(y) * l.header.pitch + rowBytes > l.header.size) break;
                std::memcpy(static_cast<uint8_t*>(lr.pBits) + static_cast<size_t>(y) * lr.Pitch, l.bytes + static_cast<size_t>(y) * l.header.pitch, rowBytes);
            }
            rec.target == 1 ? static_cast<IDirect3DCubeTexture9*>(t.tex)->UnlockRect(static_cast<D3DCUBEMAP_FACES>(l.header.face), l.header.mip)
                            : static_cast<IDirect3DTexture9*>(t.tex)->UnlockRect(l.header.mip);
        }
        return true;
    }

    bool D3d9Replay::OnPool(const cap::PoolRecord& rec) {
        Pool& p = m_pools[rec.id];
        if ((p.vb || p.ib) && p.rec.size == rec.size && p.rec.target == rec.target) return true;
        Release(p.vb);
        Release(p.ib);
        p.rec = rec;
        const UINT size = (std::max)(rec.size, 64u);
        // As the client's pools: static ones managed, dynamic and stream ones in video memory, written without waiting
        // for the GPU (CGxDeviceD3d::IBufLock 0x0068FB10 writes them as a ring).
        const DWORD   usage = D3DUSAGE_WRITEONLY | (rec.usage ? D3DUSAGE_DYNAMIC : 0);
        const D3DPOOL pool  = rec.usage ? D3DPOOL_DEFAULT : D3DPOOL_MANAGED;
        if (rec.target == 0) m_dev->CreateVertexBuffer(size, usage, 0, pool, &p.vb, nullptr);
        else m_dev->CreateIndexBuffer(size, usage, rec.target == 2 ? D3DFMT_INDEX32 : D3DFMT_INDEX16, pool, &p.ib, nullptr);
        return true;
    }

    bool D3d9Replay::OnBuffer(const cap::BufferRecord& rec) {
        m_buffers[rec.id] = rec;
        return true;
    }

    bool D3d9Replay::OnData(const cap::DataRecord& rec, const uint8_t* bytes) {
        if (!rec.known || !bytes || !rec.size) return true;
        auto it = m_pools.find(rec.pool);
        if (it == m_pools.end() || rec.offset + rec.size > (std::max)(it->second.rec.size, 64u)) return true;
        if (m_steady && it->second.rec.usage == 0) return true;  // a steady frame: a static pool holds these bytes already
        const DWORD flags = it->second.rec.usage ? D3DLOCK_NOOVERWRITE : 0;
        void* p = nullptr;
        if (it->second.vb && SUCCEEDED(it->second.vb->Lock(rec.offset, rec.size, &p, flags))) {
            std::memcpy(p, bytes, rec.size);
            it->second.vb->Unlock();
        } else if (it->second.ib && SUCCEEDED(it->second.ib->Lock(rec.offset, rec.size, &p, flags))) {
            std::memcpy(p, bytes, rec.size);
            it->second.ib->Unlock();
        }
        return true;
    }

    bool D3d9Replay::OnTarget(uint32_t buffer, uint32_t, uint64_t textureId) {
        (buffer == 0 ? m_colorId : m_depthId) = textureId;
        m_targetsDirty = true;
        return true;
    }

    bool D3d9Replay::OnClear(uint32_t mask, uint32_t argb) {
        ApplyTargets();
        ApplyViewport();
        DWORD flags = 0;
        if (mask & 1) flags |= D3DCLEAR_TARGET;
        if (mask & 2) flags |= D3DCLEAR_ZBUFFER;
        if (flags) m_dev->Clear(0, nullptr, flags, argb, 1.0f, 0);
        return true;
    }

    bool D3d9Replay::OnDestroyPool(uint64_t id) {
        auto it = m_pools.find(id);
        if (it != m_pools.end()) {
            Release(it->second.vb);
            Release(it->second.ib);
            m_pools.erase(it);
        }
        return true;
    }

    bool D3d9Replay::OnDestroyTexture(uint64_t id) {
        auto it = m_textures.find(id);
        if (it != m_textures.end()) {
            Release(it->second.tex);
            m_textures.erase(it);
        }
        return true;
    }

} // namespace wxl::vulkan::tools::d3d9time
