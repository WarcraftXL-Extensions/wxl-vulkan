// Tool wxl-vulkan-gx-d3d9-time: replays the programmable draws of a .gxcap capture on Direct3D 9 itself, with the
// capture's own D3D9 programs, textures, buffers, registers and states, on the same GPU, and times them with D3D9
// timestamp queries. It is the reference the Vulkan replay (wxl-vulkan-gx-replay --repeat --draw-timings) is weighed against:
// the same work, the GPU cost D3D9 gives it.
//
// What it does not replay (cost-neutral for what it measures; inferred, not confirmed against the client, for the last
// two): the fixed-function draws (skipped and counted), copies and stretches, the depth bias. The image is not
// compared; it is written for a look.
//
//   wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]

#include <windows.h>
#include <d3d9.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Png.hpp"
#include "wxl/host/capture/Stream.hpp"

namespace cap = wxl::host::capture;

namespace {

    // EGxRenderState (GxReplay.cpp gxconst).
    constexpr uint32_t kRsPolygonOffset = 0, kRsBlendingMode = 6, kRsAlphaRef = 7, kRsDepthTest = 13, kRsDepthFunc = 14,
                       kRsDepthWrite = 15, kRsColorWrite = 16, kRsCulling = 17, kRsScissorTest = 20, kRsTexture0 = 21,
                       kRsVertexShader = 77, kRsPixelShader = 78, kRsBlendFactor = 84;

    template <class T>
    void Release(T*& p) {
        if (p) p->Release();
        p = nullptr;
    }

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

    struct Options {
        std::string capture, out;
        uint32_t    repeat = 20, drawTimings = 0, preload = 300;
        int         adapter = -1;
    };

    class D3d9Replay final : public cap::StreamSink {
        public:
        explicit D3d9Replay(const Options& opt) : m_opt(opt) {}
        ~D3d9Replay() override { Shutdown(); }

        bool Init(uint32_t w, uint32_t h) {
            WNDCLASSW wc = {};
            wc.lpfnWndProc   = DefWindowProcW;
            wc.hInstance     = GetModuleHandleW(nullptr);
            wc.lpszClassName = L"wxl-vulkan-gx-d3d9-time";
            RegisterClassW(&wc);
            m_window = CreateWindowW(wc.lpszClassName, L"wxl-vulkan-gx-d3d9-time", WS_POPUP, 0, 0, w, h, nullptr, nullptr, wc.hInstance, nullptr);
            m_d3d    = Direct3DCreate9(D3D_SDK_VERSION);
            if (!m_window || !m_d3d) return Fail("Direct3DCreate9");
            UINT adapter = D3DADAPTER_DEFAULT;
            if (m_opt.adapter >= 0) adapter = static_cast<UINT>(m_opt.adapter);
            D3DADAPTER_IDENTIFIER9 id = {};
            m_d3d->GetAdapterIdentifier(adapter, 0, &id);
            m_adapterName = id.Description;
            D3DPRESENT_PARAMETERS pp = {};
            pp.BackBufferWidth        = w;
            pp.BackBufferHeight       = h;
            pp.BackBufferFormat       = D3DFMT_X8R8G8B8;
            pp.BackBufferCount        = 1;
            pp.SwapEffect             = D3DSWAPEFFECT_DISCARD;
            pp.hDeviceWindow          = m_window;
            pp.Windowed               = TRUE;
            pp.EnableAutoDepthStencil = TRUE;
            pp.AutoDepthStencilFormat = D3DFMT_D24S8;
            pp.PresentationInterval   = D3DPRESENT_INTERVAL_IMMEDIATE;
            // As CGxDeviceD3d::ICreateD3dDevice 0x0068F3D0 (hardware vertex processing, pure device, FPU kept).
            if (FAILED(m_d3d->CreateDevice(adapter, D3DDEVTYPE_HAL, m_window,
                                           D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_PUREDEVICE | D3DCREATE_FPU_PRESERVE, &pp, &m_dev)))
                return Fail("CreateDevice");
            m_dev->GetRenderTarget(0, &m_backbuffer);
            m_dev->GetDepthStencilSurface(&m_backDepth);
            m_width  = w;
            m_height = h;
            m_dev->CreateQuery(D3DQUERYTYPE_TIMESTAMPFREQ, &m_freq);
            m_dev->CreateQuery(D3DQUERYTYPE_TIMESTAMPDISJOINT, &m_disjoint);
            m_stamps.resize(2 + 2 * kMaxDraws, nullptr);
            for (auto& q : m_stamps)
                if (FAILED(m_dev->CreateQuery(D3DQUERYTYPE_TIMESTAMP, &q))) return Fail("CreateQuery timestamp");
            return true;
        }

        bool Run(const std::vector<uint8_t>& bytes) {
            cap::FileHeader header{};
            if (bytes.size() < sizeof(header)) return Fail("capture too short");
            std::memcpy(&header, bytes.data(), sizeof(header));
            if (header.magic != cap::kMagic || !Init(header.width, header.height)) return Fail(m_error.empty() ? "not a capture" : m_error);
            std::vector<double> frames;
            for (uint32_t k = 0; k <= m_opt.repeat; ++k) {
                m_steady    = k > 0;
                m_profiling = m_opt.drawTimings && k == m_opt.repeat;
                m_draws.clear();
                m_colorId = m_depthId = 0;
                m_targetsDirty        = true;
                m_dirty[0] = m_dirty[1] = true;
                m_dev->BeginScene();
                m_disjoint->Issue(D3DISSUE_BEGIN);
                m_freq->Issue(D3DISSUE_END);
                // The GPU kept busy while the frame is submitted (its timestamps would otherwise hold the time the GPU waited
                // for this CPU): copies between two large surfaces queued ahead of it.
                if (!m_busyA) {
                    m_dev->CreateRenderTarget(4096, 4096, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &m_busyA, nullptr);
                    m_dev->CreateRenderTarget(4096, 4096, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &m_busyB, nullptr);
                }
                for (uint32_t i = 0; m_busyA && m_busyB && i < m_opt.preload; ++i)
                    m_dev->StretchRect(i & 1 ? m_busyB : m_busyA, nullptr, i & 1 ? m_busyA : m_busyB, nullptr, D3DTEXF_LINEAR);
                const ULONGLONG cpu0 = GetTickCount64();
                m_stamps[0]->Issue(D3DISSUE_END);
                std::string err;
                if (!cap::ReadStream(bytes.data(), bytes.size(), *this, &err)) return Fail(m_error.empty() ? "stream: " + err : m_error);
                m_stamps[1]->Issue(D3DISSUE_END);
                m_cpuMs = static_cast<double>(GetTickCount64() - cpu0);
                m_disjoint->Issue(D3DISSUE_END);
                m_dev->EndScene();
                BOOL disjoint = TRUE;
                UINT64 freq = 0, t0 = 0, t1 = 0;
                while (m_disjoint->GetData(&disjoint, sizeof(disjoint), D3DGETDATA_FLUSH) == S_FALSE) {}
                while (m_freq->GetData(&freq, sizeof(freq), D3DGETDATA_FLUSH) == S_FALSE) {}
                while (m_stamps[0]->GetData(&t0, sizeof(t0), D3DGETDATA_FLUSH) == S_FALSE) {}
                while (m_stamps[1]->GetData(&t1, sizeof(t1), D3DGETDATA_FLUSH) == S_FALSE) {}
                const double ms = freq && t1 > t0 ? 1000.0 * static_cast<double>(t1 - t0) / static_cast<double>(freq) : 0.0;
                if (k > 0) frames.push_back(disjoint ? -ms : ms);
                if (m_profiling) Report(freq);
            }
            std::vector<double> sorted = frames;
            std::sort(sorted.begin(), sorted.end());
            std::printf("wxl-vulkan-gx-d3d9-time: %s (%ux%u) on %s\n", m_opt.capture.c_str(), m_width, m_height, m_adapterName.c_str());
            std::printf("  draws: %u drawn, %u fixed-function skipped, %u without a program, %u copies and stretches skipped\n",
                        m_drawn, m_skippedFixed, m_skippedShader, m_skippedCopies);
            if (!sorted.empty())
                std::printf("  steady frames: %zu, GPU min %.3f ms, p50 %.3f ms, max %.3f ms (negative: disjoint)\n", sorted.size(), sorted.front(),
                            sorted[sorted.size() / 2], sorted.back());
            std::printf("  the last frame's submission took %.0f ms of CPU (%u surface copies queued ahead to keep the GPU busy)\n", m_cpuMs, m_opt.preload);
            for (const auto& n : m_notes) std::printf("  %s\n", n.c_str());
            if (!m_opt.out.empty()) SavePng();
            return true;
        }

        std::string m_error;

        private:
        static constexpr uint32_t kMaxDraws = 8192;
        struct Texture {
            cap::TextureRecord rec{};
            IDirect3DBaseTexture9* tex = nullptr;
            uint32_t               mips = 1;
        };
        struct Pool {
            cap::PoolRecord          rec{};
            IDirect3DVertexBuffer9*  vb = nullptr;
            IDirect3DIndexBuffer9*   ib = nullptr;
        };
        struct Shader {
            int32_t     target = 0;
            std::string name;
            void*       object = nullptr;
            uint32_t    major = 0;
        };
        struct Timed {
            double      us = 0;
            uint32_t    count = 0;
            std::string vs, ps, pass;
        };

        bool Fail(const std::string& why) {
            if (m_error.empty()) m_error = why;
            return false;
        }

        // --- stream ---
        bool OnHeader(const cap::FileHeader& h) override {
            if (m_dev) return true;
            return Init(h.width, h.height);
        }
        bool OnState(const cap::DeviceState& s) override {
            if (s.targetTexture[0] != m_state.targetTexture[0] || s.targetTexture[1] != m_state.targetTexture[1]) m_targetsDirty = true;
            m_state = s;
            return true;
        }
        bool OnRenderStates(const cap::RenderState (&rs)[cap::kRenderStates]) override {
            std::memcpy(m_rs, rs, sizeof(m_rs));
            return true;
        }
        bool OnRegisters(const cap::RegisterFile (&files)[2]) override {
            for (int s = 0; s < 2; ++s) std::memcpy(m_regs[s], files[s].rows, sizeof(m_regs[s]));
            m_dirty[0] = m_dirty[1] = true;
            return true;
        }
        bool OnConstants(uint32_t target, uint32_t first, uint32_t rows, const float* data) override {
            if (target <= 1 && first <= 256 && rows <= 256 - first) {
                std::memcpy(&m_regs[target][first][0], data, rows * 16);
                m_dirty[target] = true;
            }
            return true;
        }
        bool OnShader(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code) override {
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
        bool OnTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) override {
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
        bool OnPool(const cap::PoolRecord& rec) override {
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
        bool OnBuffer(const cap::BufferRecord& rec) override {
            m_buffers[rec.id] = rec;
            return true;
        }
        bool OnData(const cap::DataRecord& rec, const uint8_t* bytes) override {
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
        bool OnTarget(uint32_t buffer, uint32_t, uint64_t textureId) override {
            (buffer == 0 ? m_colorId : m_depthId) = textureId;
            m_targetsDirty = true;
            return true;
        }
        bool OnClear(uint32_t mask, uint32_t argb) override {
            ApplyTargets();
            ApplyViewport();
            DWORD flags = 0;
            if (mask & 1) flags |= D3DCLEAR_TARGET;
            if (mask & 2) flags |= D3DCLEAR_ZBUFFER;
            if (flags) m_dev->Clear(0, nullptr, flags, argb, 1.0f, 0);
            return true;
        }
        bool OnCopy(uint64_t, const int32_t (&)[8]) override { ++m_skippedCopies; return true; }
        bool OnStretch(uint64_t, const int32_t (&)[4], const int32_t (&)[4], uint32_t, uint32_t) override { ++m_skippedCopies; return true; }
        bool OnDestroyPool(uint64_t id) override {
            auto it = m_pools.find(id);
            if (it != m_pools.end()) {
                Release(it->second.vb);
                Release(it->second.ib);
                m_pools.erase(it);
            }
            return true;
        }
        bool OnDestroyTexture(uint64_t id) override {
            auto it = m_textures.find(id);
            if (it != m_textures.end()) {
                Release(it->second.tex);
                m_textures.erase(it);
            }
            return true;
        }

        void TargetSize(uint32_t& w, uint32_t& h) const {
            w = m_width, h = m_height;
            if (m_colorId) {
                auto it = m_textures.find(m_colorId);
                if (it != m_textures.end()) w = (std::max)(it->second.rec.width, 1u), h = (std::max)(it->second.rec.height, 1u);
            }
        }

        IDirect3DSurface9* Surface(uint64_t id) {
            auto it = m_textures.find(id);
            if (it == m_textures.end() || !it->second.tex) return nullptr;
            IDirect3DSurface9* s = nullptr;
            if (it->second.rec.target == 1) static_cast<IDirect3DCubeTexture9*>(it->second.tex)->GetCubeMapSurface(D3DCUBEMAP_FACE_POSITIVE_X, 0, &s);
            else static_cast<IDirect3DTexture9*>(it->second.tex)->GetSurfaceLevel(0, &s);
            return s;
        }

        void ApplyTargets() {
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

        void ApplyViewport() {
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

        IDirect3DVertexDeclaration9* Declaration(const std::vector<D3DVERTEXELEMENT9>& elements) {
            std::string key(reinterpret_cast<const char*>(elements.data()), elements.size() * sizeof(D3DVERTEXELEMENT9));
            auto it = m_decls.find(key);
            if (it != m_decls.end()) return it->second;
            IDirect3DVertexDeclaration9* d = nullptr;
            m_dev->CreateVertexDeclaration(elements.data(), &d);
            m_decls[key] = d;
            return d;
        }

        bool OnDraw(const cap::DrawRecord& draw) override {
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

        bool Abandon(bool timed) {
            // The begin stamp issued is reissued by the next draw (a D3D9 query may be issued again).
            (void)timed;
            return true;
        }

        void Report(UINT64 freq) {
            double sum = 0;
            for (size_t i = 0; i < m_draws.size(); ++i) {
                UINT64 a = 0, b = 0;
                while (m_stamps[2 + 2 * i]->GetData(&a, sizeof(a), D3DGETDATA_FLUSH) == S_FALSE) {}
                while (m_stamps[3 + 2 * i]->GetData(&b, sizeof(b), D3DGETDATA_FLUSH) == S_FALSE) {}
                m_draws[i].us = freq && b > a ? 1e6 * static_cast<double>(b - a) / static_cast<double>(freq) : 0.0;
                sum += m_draws[i].us;
            }
            m_notes.push_back(std::format("{} draws timed, {:.3f} ms in all", m_draws.size(), sum / 1000.0));
            struct Sum { double us = 0; uint32_t draws = 0; uint64_t indices = 0; };
            std::map<std::string, Sum> byPass, byPair;
            for (const Timed& d : m_draws) {
                Sum& p = byPass[d.pass];
                p.us += d.us, ++p.draws, p.indices += d.count;
                Sum& q = byPair[d.vs + " + " + d.ps + (d.pass.starts_with("2048") ? " [shadow]" : "")];
                q.us += d.us, ++q.draws, q.indices += d.count;
            }
            auto list = [&](const char* title, const std::map<std::string, Sum>& sums) {
                std::vector<std::pair<std::string, Sum>> v(sums.begin(), sums.end());
                std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
                m_notes.push_back(title);
                for (size_t i = 0; i < v.size() && i < 16; ++i)
                    m_notes.push_back(std::format("  {:8.3f} ms {:5} draws {:9} indices  {}", v[i].second.us / 1000.0, v[i].second.draws, v[i].second.indices, v[i].first));
            };
            list("by render pass:", byPass);
            list("by program pair:", byPair);
        }

        void SavePng() {
            IDirect3DSurface9* sys = nullptr;
            if (FAILED(m_dev->CreateOffscreenPlainSurface(m_width, m_height, D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM, &sys, nullptr))) return;
            if (SUCCEEDED(m_dev->GetRenderTargetData(m_backbuffer, sys))) {
                D3DLOCKED_RECT lr = {};
                if (SUCCEEDED(sys->LockRect(&lr, nullptr, D3DLOCK_READONLY))) {
                    std::vector<uint32_t> px(static_cast<size_t>(m_width) * m_height);
                    for (uint32_t y = 0; y < m_height; ++y)
                        std::memcpy(&px[static_cast<size_t>(y) * m_width], static_cast<uint8_t*>(lr.pBits) + static_cast<size_t>(y) * lr.Pitch, m_width * 4);
                    sys->UnlockRect();
                    for (uint32_t& p : px) p |= 0xFF000000u;
                    cap::WritePngBgra(m_opt.out, m_width, m_height, px.data());
                }
            }
            sys->Release();
        }

        void Shutdown() {
            for (auto& [id, t] : m_textures) Release(t.tex);
            for (auto& [id, p] : m_pools) Release(p.vb), Release(p.ib);
            for (auto& [id, s] : m_shaders)
                if (s.object) static_cast<IUnknown*>(s.object)->Release();
            for (auto& [k, d] : m_decls) Release(d);
            for (auto& q : m_stamps) Release(q);
            m_textures.clear(), m_pools.clear(), m_shaders.clear(), m_decls.clear();
            Release(m_busyA), Release(m_busyB), Release(m_freq), Release(m_disjoint), Release(m_rtDepth), Release(m_backbuffer), Release(m_backDepth), Release(m_dev), Release(m_d3d);
            if (m_window) DestroyWindow(m_window);
            m_window = nullptr;
        }

        const Options&     m_opt;
        HWND               m_window = nullptr;
        IDirect3D9*        m_d3d = nullptr;
        IDirect3DDevice9*  m_dev = nullptr;
        IDirect3DSurface9* m_backbuffer = nullptr, *m_backDepth = nullptr, *m_rtDepth = nullptr;
        uint32_t           m_rtDepthW = 0, m_rtDepthH = 0, m_width = 0, m_height = 0;
        IDirect3DSurface9* m_busyA = nullptr, *m_busyB = nullptr;
        double             m_cpuMs = 0;
        std::string        m_adapterName;
        IDirect3DQuery9*   m_freq = nullptr, *m_disjoint = nullptr;
        std::vector<IDirect3DQuery9*> m_stamps;

        cap::DeviceState   m_state{};
        cap::RenderState   m_rs[cap::kRenderStates]{};
        float              m_regs[2][256][4]{};
        bool               m_dirty[2] = { true, true };
        uint64_t           m_colorId = 0, m_depthId = 0;
        bool               m_targetsDirty = true, m_steady = false, m_profiling = false;
        uint32_t           m_drawn = 0, m_skippedFixed = 0, m_skippedShader = 0, m_skippedCopies = 0;

        std::unordered_map<uint64_t, Shader>            m_shaders;
        std::unordered_map<uint64_t, Texture>           m_textures;
        std::unordered_map<uint64_t, Pool>              m_pools;
        std::unordered_map<uint64_t, cap::BufferRecord> m_buffers;
        std::unordered_map<std::string, IDirect3DVertexDeclaration9*> m_decls;
        std::vector<Timed>       m_draws;
        std::vector<std::string> m_notes;
    };

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repeat" && i + 1 < argc) opt.repeat = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--draw-timings" && i + 1 < argc) opt.drawTimings = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--out" && i + 1 < argc) opt.out = argv[++i];
        else if (a == "--adapter" && i + 1 < argc) opt.adapter = std::atoi(argv[++i]);
        else if (a == "--preload" && i + 1 < argc) opt.preload = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (opt.capture.empty() && a[0] != '-') opt.capture = a;
        else {
            std::printf("usage: wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]\n");
            return 2;
        }
    }
    if (opt.capture.empty()) {
        std::printf("usage: wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]\n");
        return 2;
    }
    FILE* f = std::fopen(opt.capture.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "wxl-vulkan-gx-d3d9-time: cannot open %s\n", opt.capture.c_str());
        return 1;
    }
    std::vector<uint8_t> bytes;
    std::fseek(f, 0, SEEK_END);
    bytes.resize(static_cast<size_t>(_ftelli64(f)));
    std::fseek(f, 0, SEEK_SET);
    const size_t got = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (got != bytes.size()) return 1;
    D3d9Replay replay(opt);
    if (!replay.Run(bytes)) {
        std::fprintf(stderr, "wxl-vulkan-gx-d3d9-time: FAILED: %s\n", replay.m_error.c_str());
        return 1;
    }
    return 0;
}
