// The extension's side of the Vulkan switch (SwitchDisplay.hpp): the D3D11 device, the swap chain, the shared images, the
// stream section, and showing a frame. The session with the engine is SwitchDisplayEngine.cpp, the diagnostics are
// SwitchDiagnostics.cpp.

#include "gx/switch/SwitchDisplay.hpp"

#include "gx/switch/SwitchDisplayInternal.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/transport/Atomic.hpp"

#include <d3d11_1.h>
#include <d3d11_4.h>
#include <dxgi1_5.h>

#include <algorithm>
#include <cstring>
#include <cwchar>
#include <format>

namespace gm = wxl::host::protocol::gxsession;

namespace wxl::vulkan::extension::gx::sw
{
    using namespace internal;

    bool SwitchDisplay::MakeDevice(std::string& error)
    {
        HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory2), reinterpret_cast<void**>(&m_factory));
        if (FAILED(hr)) return error = Hr("CreateDXGIFactory1", hr), false;
        IDXGIFactory5* factory5 = nullptr;
        if (SUCCEEDED(m_factory->QueryInterface(__uuidof(IDXGIFactory5), reinterpret_cast<void**>(&factory5))))
        {
            BOOL allowed = FALSE;
            m_tearing = SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowed, sizeof(allowed))) && allowed;
            factory5->Release();
        }
        for (UINT i = 0;; ++i)
        {
            IDXGIAdapter1* adapter = nullptr;
            if (m_factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (!m_adapter && desc.AdapterLuid.LowPart == m_gpu.luidLow && desc.AdapterLuid.HighPart == m_gpu.luidHigh)
                m_adapter = adapter;
            else
                adapter->Release();
        }
        if (!m_adapter)
            return error = std::format("no DXGI adapter with the engine's LUID {:08x}:{:08x}", static_cast<uint32_t>(m_gpu.luidHigh),
                                       m_gpu.luidLow),
                   false;

        ID3D11Device* base = nullptr;
        hr = D3D11CreateDevice(m_adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &base, nullptr, &m_context);
        if (FAILED(hr)) return error = Hr("D3D11CreateDevice", hr), false;
        hr = base->QueryInterface(__uuidof(ID3D11Device1), reinterpret_cast<void**>(&m_device));
        base->Release();
        if (FAILED(hr)) return error = Hr("ID3D11Device1", hr), false;
        StartFence();
        return true;
    }

    void SwitchDisplay::StartFence()
    {
        // An instrument only; without ID3D11Device5 (before Windows 10 1703) the line says so.
        ID3D11Device5* device5 = nullptr;
        HRESULT        hr      = m_device->QueryInterface(__uuidof(ID3D11Device5), reinterpret_cast<void**>(&device5));
        if (FAILED(hr)) return void(m_fenceNote = Hr("no fence: ID3D11Device5", hr));
        hr = device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence), reinterpret_cast<void**>(&m_fence));
        device5->Release();
        if (FAILED(hr)) return void(m_fenceNote = Hr("no fence: CreateFence", hr));
        hr = m_context->QueryInterface(__uuidof(ID3D11DeviceContext4), reinterpret_cast<void**>(&m_context4));
        if (FAILED(hr))
        {
            Release(m_fence);
            return void(m_fenceNote = Hr("no fence: ID3D11DeviceContext4", hr));
        }
        m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        m_fenceStop  = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!m_fenceEvent || !m_fenceStop)
        {
            const DWORD err = GetLastError();
            StopFence();
            return void(m_fenceNote = std::format("no fence: CreateEvent error {}", err));
        }
        m_fenceValue = 0;
        m_fenceSignalled.store(0);
        for (uint32_t i = 0; i < kFenceHistory; ++i) m_fenceDone[i].store(0);
        m_fenceThread = std::thread([this] { FenceThread(); });
        m_fenceNote   = "a fence after each copy, its completion stamped by a thread of the display";
    }

    void SwitchDisplay::FenceThread()
    {
        uint64_t next = 1;
        for (;;)
        {
            if (FAILED(m_fence->SetEventOnCompletion(next, m_fenceEvent))) return;
            const HANDLE handles[2] = { m_fenceStop, m_fenceEvent };
            if (WaitForMultipleObjects(2, handles, FALSE, INFINITE) != WAIT_OBJECT_0 + 1) return;
            LARGE_INTEGER now;
            QueryPerformanceCounter(&now);
            const uint64_t completed = m_fence->GetCompletedValue();
            if (completed == UINT64_MAX) return;  // a removed device completes every value
            const uint64_t done = (std::min)(completed, m_fenceSignalled.load(std::memory_order_acquire));
            for (; next <= done; ++next)
            {
                m_fenceDoneQpc[next % kFenceHistory].store(now.QuadPart, std::memory_order_relaxed);
                m_fenceDone[next % kFenceHistory].store(next, std::memory_order_release);
            }
        }
    }

    void SwitchDisplay::StopFence()
    {
        if (m_fenceThread.joinable())
        {
            SetEvent(m_fenceStop);
            m_fenceThread.join();
        }
        Close(m_fenceEvent);
        Close(m_fenceStop);
        Release(m_context4);
        Release(m_fence);
    }

    bool SwitchDisplay::GpuDoneQpc(uint64_t fence, int64_t& qpc) const
    {
        if (!fence) return false;
        if (m_fenceDone[fence % kFenceHistory].load(std::memory_order_acquire) != fence) return false;
        qpc = m_fenceDoneQpc[fence % kFenceHistory].load(std::memory_order_relaxed);
        return true;
    }

    bool SwitchDisplay::MakeSwapChain(HWND hwnd, uint32_t width, uint32_t height, std::string& error)
    {
        Release(m_media);
        Release(m_swapChain);
        m_hwnd = hwnd;
        if (!hwnd) return true;
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width            = width;
        desc.Height           = height;
        desc.Format           = kImageFormat;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage      = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount      = kSwapChainBuffers;
        desc.SwapEffect       = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        // A flip swap chain in a window presents at most once per refresh without tearing: with the client's
        // vertical sync off (gxVSync 0) the frame rate was held at the screen's (100 Hz: p50 10.02 ms in a test scene,
        // where the D3D9 device ran at 175 fps). With tearing allowed, a present of interval 0 goes out at once, as the
        // D3D9 device's PresentationInterval IMMEDIATE did.
        desc.Flags            = m_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        HRESULT hr            = m_factory->CreateSwapChainForHwnd(m_device, hwnd, &desc, nullptr, nullptr, &m_swapChain);
        if (FAILED(hr))
        {
            desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;  // before Windows 10
            hr              = m_factory->CreateSwapChainForHwnd(m_device, hwnd, &desc, nullptr, nullptr, &m_swapChain);
        }
        if (FAILED(hr)) return error = Hr(std::format("CreateSwapChainForHwnd {}x{}", width, height).c_str(), hr), false;
        m_swapChainNote = std::format("{} {}x{}, {} buffers, tearing {}", desc.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD ? "flip discard" : "flip sequential",
                                      width, height, kSwapChainBuffers, m_tearing ? "allowed" : "not supported");
        if (FAILED(m_swapChain->QueryInterface(__uuidof(IDXGISwapChainMedia), reinterpret_cast<void**>(&m_media)))) m_media = nullptr;
        // Alt+Enter is the client's (windowed only): DXGI must not take the window full screen itself.
        m_factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
        return true;
    }

    bool SwitchDisplay::MakeStream(std::string& error)
    {
        static std::atomic<uint32_t> sequence{ 0 };
        m_streamName = std::format(L"Local\\wxl-wxl-host-gxs-{}-{}", GetCurrentProcessId(), ++sequence);
        m_mapping    = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, static_cast<DWORD>(gm::kStreamBytes),
                                          m_streamName.c_str());
        if (!m_mapping) return error = std::format("stream section: CreateFileMappingW error {}", GetLastError()), false;
        m_view = MapViewOfFile(m_mapping, FILE_MAP_ALL_ACCESS, 0, 0, static_cast<SIZE_T>(gm::kStreamBytes));
        if (!m_view) return error = std::format("stream section: MapViewOfFile error {}", GetLastError()), false;
        m_control = static_cast<gm::StreamControl*>(m_view);
        gm::InitStream(*m_control);
        m_control->framesInFlight   = m_framesInFlight;
        m_control->shadowAnisotropy = m_shadowAnisotropy;
        m_control->pipelineWarm     = m_pipelineWarm;
        m_control->alphaTestVariantsOff = m_alphaTestVariantsOff;
        m_control->nativePasses     = m_nativePasses;
        m_control->nativePassAbi    = wxl::host::capture::kNativePassAbi;
        m_ring              = static_cast<uint8_t*>(m_view) + gm::kHeaderBytes;
        m_dataEvent         = CreateEventW(nullptr, FALSE, FALSE, gm::DataEventName(m_streamName).c_str());
        m_spaceEvent        = CreateEventW(nullptr, FALSE, FALSE, gm::SpaceEventName(m_streamName).c_str());
        m_doneEvent         = CreateEventW(nullptr, FALSE, FALSE, gm::DoneEventName(m_streamName).c_str());
        if (!m_dataEvent || !m_spaceEvent || !m_doneEvent) return error = std::format("stream events: error {}", GetLastError()), false;
        return true;
    }

    void SwitchDisplay::ReleaseSharedPair()
    {
        for (int i = 0; i < 2; ++i)
        {
            Release(m_mutex[i]);
            Release(m_shared[i]);
        }
        Release(m_staging);
    }

    bool SwitchDisplay::MakeSharedPair(uint32_t width, uint32_t height, uint32_t& handle0, uint32_t& handle1, std::string& error)
    {
        ReleaseSharedPair();
        HANDLE remote[2] = {};
        auto   fail      = [&](std::string why) {
            for (HANDLE& h : remote)
                if (h)  // closed in the engine, where it was duplicated
                {
                    HANDLE back = nullptr;
                    DuplicateHandle(m_engine, h, GetCurrentProcess(), &back, 0, FALSE, DUPLICATE_CLOSE_SOURCE);
                    if (back) CloseHandle(back);
                }
            ReleaseSharedPair();
            error = std::move(why);
            return false;
        };
        for (int i = 0; i < 2; ++i)
        {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width            = width;
            desc.Height           = height;
            desc.MipLevels        = 1;
            desc.ArraySize        = 1;
            desc.Format           = kImageFormat;
            desc.SampleDesc.Count = 1;
            desc.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            desc.MiscFlags        = D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
                             (m_keyedMutex ? D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX : D3D11_RESOURCE_MISC_SHARED);
            HRESULT hr = m_device->CreateTexture2D(&desc, nullptr, &m_shared[i]);
            if (FAILED(hr)) return fail(Hr(std::format("shared image {} ({}x{})", i, width, height).c_str(), hr));
            if (m_keyedMutex)
            {
                hr = m_shared[i]->QueryInterface(__uuidof(IDXGIKeyedMutex), reinterpret_cast<void**>(&m_mutex[i]));
                if (FAILED(hr)) return fail(Hr("IDXGIKeyedMutex", hr));
            }
            IDXGIResource1* resource = nullptr;
            hr = m_shared[i]->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&resource));
            if (FAILED(hr)) return fail(Hr("IDXGIResource1", hr));
            HANDLE nt = nullptr;
            hr        = resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt);
            resource->Release();
            if (FAILED(hr)) return fail(Hr("CreateSharedHandle", hr));
            const BOOL duplicated = DuplicateHandle(GetCurrentProcess(), nt, m_engine, &remote[i], 0, FALSE, DUPLICATE_SAME_ACCESS);
            CloseHandle(nt);
            if (!duplicated) return fail(std::format("DuplicateHandle into the engine: error {}", GetLastError()));
        }
        D3D11_TEXTURE2D_DESC staging{};
        staging.Width            = width;
        staging.Height           = height;
        staging.MipLevels        = 1;
        staging.ArraySize        = 1;
        staging.Format           = kImageFormat;
        staging.SampleDesc.Count = 1;
        staging.Usage            = D3D11_USAGE_STAGING;
        staging.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
        if (FAILED(m_device->CreateTexture2D(&staging, nullptr, &m_staging))) m_staging = nullptr;  // read back only: optional
        // An engine handle is a 32-bit value in its table (Handle in the protocol).
        handle0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(remote[0]));
        handle1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(remote[1]));
        return true;
    }

    void SwitchDisplay::DetachWindow()
    {
        Release(m_media);
        Release(m_swapChain);
        m_hwnd = nullptr;
    }

    bool SwitchDisplay::AttachWindow(HWND hwnd, uint32_t width, uint32_t height, std::string& error)
    {
        if (!MakeSwapChain(hwnd, m_width ? m_width : width, m_height ? m_height : height, error)) return false;
        return Resize(width, height, error);
    }

    bool SwitchDisplay::Write(const void* data, uint32_t size)
    {
        if (!m_control) return false;
        if (!gm::WriteRing(*m_control, m_ring, m_dataEvent, m_spaceEvent, data, size, kFrameTimeoutMs)) return false;
        // The host behind the client: this write found bytes of the ones before still unread.
        const uint32_t backlog = m_control->writePos - host::transport::LoadAcquire(m_control->readPos);
        if (backlog > size)
        {
            if (!m_behind) m_behindFrom = m_frameBytes;
            m_behind = true;
        }
        else
        {
            m_behind = false;
        }
        m_frameBytes += size;
        return true;
    }

    void SwitchDisplay::SetOptions(uint32_t framesInFlight, uint32_t shadowAnisotropy)
    {
        m_framesInFlight   = framesInFlight;
        m_shadowAnisotropy = shadowAnisotropy;
        if (!m_control) return;
        host::transport::StoreRelease(m_control->framesInFlight, framesInFlight);
        host::transport::StoreRelease(m_control->shadowAnisotropy, shadowAnisotropy);
    }

    void SwitchDisplay::SetPipelineWarm(bool on)
    {
        m_pipelineWarm = on ? 1u : 0u;
        if (m_control) host::transport::StoreRelease(m_control->pipelineWarm, m_pipelineWarm);
    }

    void SwitchDisplay::SetAlphaTestVariants(bool on)
    {
        m_alphaTestVariantsOff = on ? 0u : 1u;
        if (m_control) host::transport::StoreRelease(m_control->alphaTestVariantsOff, m_alphaTestVariantsOff);
    }

    void SwitchDisplay::SetNativePasses(bool on)
    {
        m_nativePasses = on ? 1u : 0u;
        if (m_control) host::transport::StoreRelease(m_control->nativePasses, m_nativePasses);
    }

    void SwitchDisplay::Submitted(uint32_t frame)
    {
        m_submitted = frame;
        if (m_control)
        {
            m_ringAtPresent.valid      = true;
            m_ringAtPresent.frameBytes = m_frameBytes;
            m_ringAtPresent.backlog    = m_control->writePos - host::transport::LoadAcquire(m_control->readPos);
            m_ringAtPresent.behindFrom = m_behind ? m_behindFrom : m_frameBytes;
        }
        m_frameBytes = 0;
        m_behindFrom = 0;
        m_behind     = false;
    }

    uint32_t SwitchDisplay::Completed() const { return m_control ? host::transport::LoadAcquire(m_control->completedFrame) : 0; }

    bool SwitchDisplay::WaitPublished(uint32_t frame, std::string& error)
    {
        const ULONGLONG deadline = GetTickCount64() + kFrameTimeoutMs;
        while (host::transport::LoadAcquire(m_control->completedFrame) < frame)
        {
            if (host::transport::LoadAcquire(m_control->closed) != 0)
            {
                std::lock_guard guard(m_replyLock);
                return error = std::format("the engine closed the GX stream at frame {} ({})", frame,
                                           m_statusText.empty() ? "no reason given" : m_statusText),
                       false;
            }
            if (GetTickCount64() >= deadline)
                return error = std::format("frame {} not published by the engine in {} ms (last {})", frame, kFrameTimeoutMs,
                                           host::transport::LoadAcquire(m_control->completedFrame)),
                       false;
            WaitForSingleObject(m_doneEvent, 20);
        }
        return true;
    }

    bool SwitchDisplay::Closed(uint32_t frame, std::string& error)
    {
        if (!m_control || host::transport::LoadAcquire(m_control->closed) == 0) return false;
        std::lock_guard guard(m_replyLock);
        error = std::format("the engine closed the GX stream at frame {} ({})", frame, m_statusText.empty() ? "no reason given" : m_statusText);
        return true;
    }

    HRESULT SwitchDisplay::AcquireImage(uint32_t slot, uint32_t frame, std::string& error)
    {
        // Waited for in short steps, so that a stream the engine closed ends the wait at once with its reason: a frame
        // the capture could not send leaves the image's key at 0, and a single long wait would run its 10 s, then stop
        // the game on "AcquireSync(1) on image 0 hr=0x00000102" (WAIT_TIMEOUT) without the engine's reason.
        const ULONGLONG deadline = GetTickCount64() + kFrameTimeoutMs;
        for (;;)
        {
            if (Closed(frame, error)) return E_ABORT;
            const HRESULT hr = m_mutex[slot]->AcquireSync(1, kAcquireStepMs);
            if (hr == S_OK) return hr;
            if (hr != static_cast<HRESULT>(WAIT_TIMEOUT) || GetTickCount64() >= deadline)
            {
                if (!Closed(frame, error))
                    error = Hr(std::format("AcquireSync(1) on image {} for frame {} (the engine published {}, its last status: {})", slot, frame,
                                           Completed(), StatusText()).c_str(), hr);
                return hr;
            }
        }
    }

    std::string SwitchDisplay::StatusText()
    {
        std::lock_guard guard(m_replyLock);
        return m_statusText.empty() ? std::string("none") : m_statusText;
    }

    bool SwitchDisplay::Show(uint32_t frame, uint32_t slot, uint32_t interval, ShowTimes& times, std::string& error,
                             std::vector<uint32_t>* readBack, DisplayProbe* probe)
    {
        times = {};
        if (!m_started) return error = "not started", false;
        slot &= 1u;
        const double t0 = NowUs();
        // A stream the engine closed ends here with its reason, also when this frame (one the capture could
        // not send: LiveEnd not called) was published before.
        if (Closed(frame, error)) return false;
        if (!WaitPublished(frame, error)) return false;
        const double t1 = NowUs();
        times.waitHostUs = t1 - t0;
        if (!m_swapChain) return true;

        ID3D11Texture2D* back = nullptr;
        HRESULT          hr   = m_swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&back));
        if (FAILED(hr)) return error = Hr("IDXGISwapChain::GetBuffer", hr), false;
        if (m_mutex[slot])
        {
            hr = AcquireImage(slot, frame, error);
            if (hr != S_OK)
            {
                back->Release();
                return false;
            }
        }
        const double t2 = NowUs();
        if (m_context4 && m_fence && m_mutex[slot])
        {
            // The image's key taken on the GPU, i.e. the engine's Vulkan work for it done (the keyed mutex's
            // wait is in this context's queue before the copy), apart from the copy into the back buffer.
            m_context4->Signal(m_fence, ++m_fenceValue);
            m_fenceSignalled.store(m_fenceValue, std::memory_order_release);
            times.fenceKey = m_fenceValue;
            m_lastFenceKey = m_fenceValue;
            m_lastFenceCopy = 0;
            m_lastFenceFrame = frame;
        }
        m_context->CopyResource(back, m_shared[slot]);
        std::string readError;
        if (readBack && !CopyOut(slot, *readBack, readError)) readBack->clear();
        if (probe)
        {
            // What was published and what the back buffer holds once copied, read while the image is held.
            std::string why;
            if (!Sample(m_shared[slot], probe->shared, why)) probe->error += "shared image: " + why + "; ";
            if (!Sample(back, probe->back, why)) probe->error += "back buffer: " + why + "; ";
        }
        if (m_context4 && m_fence)
        {
            // The copy done on the GPU (it waits there for the engine's Vulkan work: the keyed mutex).
            m_context4->Signal(m_fence, ++m_fenceValue);
            m_fenceSignalled.store(m_fenceValue, std::memory_order_release);
            times.fence = m_fenceValue;
            m_lastFenceCopy = m_fenceValue;
            m_lastFenceFrame = frame;
        }
        if (m_mutex[slot]) m_mutex[slot]->ReleaseSync(0);
        back->Release();
        const double t3 = NowUs();
        {
            LARGE_INTEGER call;
            QueryPerformanceCounter(&call);
            times.presentCallQpc = call.QuadPart;
        }
        times.present   = m_swapChain->Present(interval, interval == 0 && m_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
        const double t4 = NowUs();
        times.acquireUs = t2 - t1;
        times.copyUs    = t3 - t2;
        times.presentUs = t4 - t3;
        {
            auto it = std::find_if(m_presentResults.begin(), m_presentResults.end(), [&](const auto& p) { return p.first == times.present; });
            if (it != m_presentResults.end()) ++it->second;
            else if (m_presentResults.size() < 8) m_presentResults.emplace_back(times.present, 1u);
        }
        // DXGI_STATUS_OCCLUDED (minimised, covered) is no failure; a removed device is.
        if (times.present == DXGI_ERROR_DEVICE_REMOVED || times.present == DXGI_ERROR_DEVICE_RESET)
            return error = Hr("IDXGISwapChain::Present", times.present), false;
        return true;
    }
}
