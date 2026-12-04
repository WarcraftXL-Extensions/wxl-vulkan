// What the display's source files share (SwitchDisplay.cpp, SwitchDisplayEngine.cpp, SwitchDiagnostics.cpp): the timeouts, the
// image format and the small helpers.

#pragma once

#include <windows.h>

#include <d3d11_1.h>
#include <dxgi1_5.h>

#include <cstdint>
#include <format>
#include <string>

namespace wxl::vulkan::extension::gx::sw::internal
{
    constexpr uint32_t    kReplyTimeoutMs   = 15000;  ///< the engine's answer (its probe may still run: 0.1 to 0.3 s)
    constexpr uint32_t    kFrameTimeoutMs   = 10000;  ///< a frame the engine does not publish (a guess)
    constexpr uint32_t    kAcquireStepMs    = 20;     ///< the image's key waited for in steps (a guess)
    constexpr DXGI_FORMAT kImageFormat      = DXGI_FORMAT_B8G8R8A8_UNORM;
    constexpr UINT        kSwapChainBuffers = 2;

    template <class T>
    void Release(T*& p)
    {
        if (p) p->Release();
        p = nullptr;
    }

    inline void Close(HANDLE& h)
    {
        if (h) CloseHandle(h);
        h = nullptr;
    }

    inline double NowUs()
    {
        static const double perUs = [] {
            LARGE_INTEGER f;
            QueryPerformanceFrequency(&f);
            return static_cast<double>(f.QuadPart) / 1e6;
        }();
        LARGE_INTEGER c;
        QueryPerformanceCounter(&c);
        return static_cast<double>(c.QuadPart) / perUs;
    }

    inline std::string Hr(const char* what, HRESULT hr) { return std::format("{} hr=0x{:08X}", what, static_cast<uint32_t>(hr)); }
}
