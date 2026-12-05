// The D3D9 device of wxl-vulkan-gx-d3d9-time: its creation, the timed frames, the timing report, the image and the release.

#include "GxD3d9Time.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "wxl/host/capture/Png.hpp"

namespace wxl::vulkan::tools::d3d9time {

    bool D3d9Replay::Init(uint32_t w, uint32_t h) {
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

    bool D3d9Replay::Run(const std::vector<uint8_t>& bytes) {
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

    void D3d9Replay::Report(UINT64 freq) {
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

    void D3d9Replay::SavePng() {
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

    void D3d9Replay::Shutdown() {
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

} // namespace wxl::vulkan::tools::d3d9time
