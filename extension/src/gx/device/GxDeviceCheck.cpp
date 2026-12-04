// Display and window diagnostics for the Vulkan switch: window state, DWM cloak, centre cover,
// swapchain composition mode, GDI screen sampling, and foreign modules loaded into Wow.exe.

#include "gx/device/GxDeviceInternal.hpp"

#include <dwmapi.h>
#include <psapi.h>

#include <chrono>

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    namespace DisplayCheck
    {
        constexpr uint32_t kWatchLines  = 40;
        constexpr uint32_t kWatchFrames = 30000;

        struct WindowState
        {
            bool  exists = false, visible = false, iconic = false, foreground = false, centreOurs = false;
            DWORD cloaked = 0;
            HWND  foregroundWindow = nullptr, atCentre = nullptr;
        };

        WindowState Read(HWND hwnd)
        {
            WindowState st;
            st.exists = hwnd && IsWindow(hwnd);
            if (!st.exists) return st;
            st.visible          = IsWindowVisible(hwnd) != FALSE;
            st.iconic           = IsIconic(hwnd) != FALSE;
            st.foregroundWindow = GetForegroundWindow();
            st.foreground       = st.foregroundWindow == hwnd;
            if (FAILED(DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &st.cloaked, sizeof(st.cloaked)))) st.cloaked = 0;
            RECT rc{};
            GetClientRect(hwnd, &rc);
            POINT centre{ (rc.left + rc.right) / 2, (rc.top + rc.bottom) / 2 };
            ClientToScreen(hwnd, &centre);
            const HWND at = WindowFromPoint(centre);
            st.atCentre   = at ? GetAncestor(at, GA_ROOT) : nullptr;
            st.centreOurs = st.atCentre == hwnd;
            return st;
        }

        std::string Describe(HWND w)
        {
            if (!w) return "none";
            DWORD pid = 0;
            GetWindowThreadProcessId(w, &pid);
            char cls[64] = {}, title[64] = {};
            GetClassNameA(w, cls, sizeof(cls) - 1);
            GetWindowTextA(w, title, sizeof(title) - 1);
            return std::format("0x{:X} (pid {}{}, class '{}', title '{}')", reinterpret_cast<uintptr_t>(w), pid,
                               pid == GetCurrentProcessId() ? ", ours" : "", cls, title);
        }

        const char* ModeName(uint32_t mode)
        {
            switch (mode)
            {
                case 0: return "composed";
                case 1: return "overlay";
                case 2: return "none";
                case 3: return "composition failure";
                default: return "?";
            }
        }

        std::string SampleText(const sw::ImageSample& s)
        {
            if (!s.valid) return "not read";
            return std::format("mean {:.1f} max {} lit {}/{}", s.mean, s.max, s.lit, s.count);
        }

        std::string WindowText(HWND hwnd, const WindowState& st)
        {
            if (!st.exists) return std::format("window 0x{:X} gone", reinterpret_cast<uintptr_t>(hwnd));
            RECT wr{}, cr{};
            GetWindowRect(hwnd, &wr);
            GetClientRect(hwnd, &cr);
            return std::format("window 0x{:X} style 0x{:08X} ex 0x{:08X} at ({},{})-({},{}) client {}x{}, visible {}, minimised {}, "
                               "cloaked by DWM 0x{:X}, foreground {}, its centre shows {}",
                               reinterpret_cast<uintptr_t>(hwnd), static_cast<uint32_t>(GetWindowLongA(hwnd, GWL_STYLE)),
                               static_cast<uint32_t>(GetWindowLongA(hwnd, GWL_EXSTYLE)), wr.left, wr.top, wr.right, wr.bottom,
                               cr.right - cr.left, cr.bottom - cr.top, st.visible ? 1 : 0, st.iconic ? 1 : 0, st.cloaked,
                               st.foreground ? std::string("ours") : Describe(st.foregroundWindow),
                               st.centreOurs ? std::string("our window") : Describe(st.atCentre));
        }

        sw::ImageSample Screen(HWND hwnd, double& ms)
        {
            const auto     t0 = std::chrono::steady_clock::now();
            sw::ImageSample sample;
            constexpr int  kBox = 16, kGrid = 3;
            RECT           rc{};
            if (!hwnd || !GetClientRect(hwnd, &rc) || rc.right < kBox * kGrid || rc.bottom < kBox * kGrid) return sample;
            HDC screen = GetDC(nullptr);
            HDC mem    = CreateCompatibleDC(screen);
            BITMAPINFO bi{};
            bi.bmiHeader.biSize        = sizeof(bi.bmiHeader);
            bi.bmiHeader.biWidth       = kBox * kGrid;
            bi.bmiHeader.biHeight      = -kBox * kGrid;
            bi.bmiHeader.biPlanes      = 1;
            bi.bmiHeader.biBitCount    = 32;
            bi.bmiHeader.biCompression = BI_RGB;
            void*   bits = nullptr;
            HBITMAP bmp  = CreateDIBSection(screen, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
            if (bmp && bits && mem)
            {
                HGDIOBJ old = SelectObject(mem, bmp);
                for (int gy = 0; gy < kGrid; ++gy)
                    for (int gx = 0; gx < kGrid; ++gx)
                    {
                        POINT p{ (std::min)(rc.right - kBox, static_cast<LONG>((2 * gx + 1) * rc.right / (2 * kGrid) - kBox / 2)),
                                 (std::min)(rc.bottom - kBox, static_cast<LONG>((2 * gy + 1) * rc.bottom / (2 * kGrid) - kBox / 2)) };
                        ClientToScreen(hwnd, &p);
                        BitBlt(mem, gx * kBox, gy * kBox, kBox, kBox, screen, p.x, p.y, SRCCOPY);
                    }
                GdiFlush();
                uint64_t    sum = 0;
                const auto* px  = static_cast<const uint8_t*>(bits);
                for (int i = 0; i < kBox * kGrid * kBox * kGrid; ++i)
                {
                    const uint32_t rgb = px[i * 4] + px[i * 4 + 1] + px[i * 4 + 2];
                    sum += rgb;
                    sample.max = (std::max)(sample.max, rgb / 3);
                    sample.lit += rgb > 15;
                    ++sample.count;
                }
                sample.mean  = sample.count ? static_cast<double>(sum) / 3.0 / sample.count : 0.0;
                sample.valid = true;
                SelectObject(mem, old);
            }
            if (bmp) DeleteObject(bmp);
            if (mem) DeleteDC(mem);
            ReleaseDC(nullptr, screen);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return sample;
        }

        bool Due(uint32_t frame)
        {
            static constexpr uint32_t kFirst[] = { 1, 2, 3, 5, 10, 30, 60, 120, 300, 600 };
            for (uint32_t f : kFirst)
                if (frame == f) return true;
            return frame > 600 && frame <= 12000 && frame % 600 == 0;
        }

        void Watch(uint32_t frame, HWND hwnd)
        {
            Backend& b = B();
            if (b.watchLines >= kWatchLines || frame > kWatchFrames || !b.display) return;
            const WindowState st = Read(hwnd);
            sw::SwapChainState sc;
            const bool         known = b.display->QuerySwapChain(sc, false);
            const uint32_t     mode  = known && sc.media && SUCCEEDED(sc.mediaHr) ? sc.composition : 0xFFu;
            const uint64_t     key   = static_cast<uint64_t>(st.exists) | static_cast<uint64_t>(st.visible) << 1 |
                                 static_cast<uint64_t>(st.iconic) << 2 | static_cast<uint64_t>(st.foreground) << 3 |
                                 static_cast<uint64_t>(st.centreOurs) << 4 | static_cast<uint64_t>(st.cloaked != 0) << 5 |
                                 static_cast<uint64_t>(mode) << 8;
            if (key == b.watchKey) return;
            b.watchKey = key;
            ++b.watchLines;
            wxl::Log::Info("gx switch: display watch frame {}: {}; DXGI presentation {}{}", frame, WindowText(hwnd, st),
                           mode == 0xFFu ? std::string("unknown") : ModeName(mode),
                           mode == 0xFFu && sc.media ? std::format(" (GetFrameStatisticsMedia hr 0x{:08X})", static_cast<uint32_t>(sc.mediaHr))
                                                     : std::string());
        }

        void Full(uint32_t frame, HWND hwnd, const sw::DisplayProbe& probe, const sw::ShowTimes& times)
        {
            Backend&           b  = B();
            const WindowState  st = Read(hwnd);
            sw::SwapChainState sc;
            const bool         known = b.display->QuerySwapChain(sc, true);
            double             screenMs = 0;
            const auto         screen   = Screen(hwnd, screenMs);
            wxl::Log::Info("gx switch: display check frame {}: the engine's image {}, the back buffer after the copy {}{}; "
                           "presents since the last check {}, this one 0x{:08X}; DXGI presentation {} (shown {}, made {}), output {}; "
                           "the screen at the window (GDI) {} in {:.1f} ms; {}; swap chain {}",
                           frame, SampleText(probe.shared), SampleText(probe.back), probe.error.empty() ? std::string() : " (" + probe.error + ")",
                           b.display->TakePresentResults(), static_cast<uint32_t>(times.present),
                           !known ? std::string("no swap chain")
                           : !sc.media ? std::string("unknown (no IDXGISwapChainMedia)")
                           : FAILED(sc.mediaHr) ? std::format("unknown (hr 0x{:08X})", static_cast<uint32_t>(sc.mediaHr))
                                                : std::string(ModeName(sc.composition)),
                           sc.presentCount, sc.lastPresent, sc.output.empty() ? "-" : sc.output, SampleText(screen), screenMs,
                           WindowText(hwnd, st), b.display->SwapChainNote());
        }

        void LogWindowOnFormat(HWND hwnd, bool made, bool visibleAtCreation, BOOL foreground)
        {
            Backend&          b  = B();
            const WindowState st = Read(hwnd);
            wxl::Log::Info("gx switch: window: DeviceSetFormat call {}, the window {} (visible right after: {}), "
                           "SetForegroundWindow {}; now {}; swap chain {}",
                           b.setFormatCalls, made ? "made" : "kept", visibleAtCreation ? 1 : 0, foreground ? "done" : "refused",
                           WindowText(hwnd, st), b.display->SwapChainNote());
            b.watchKey = ~0ull;
        }
    }

    namespace
    {
        std::string ForeignModules()
        {
            wchar_t windows[MAX_PATH] = {}, game[MAX_PATH] = {};
            GetWindowsDirectoryW(windows, MAX_PATH);
            GetModuleFileNameW(nullptr, game, MAX_PATH);
            if (wchar_t* slash = wcsrchr(game, L'\\')) slash[1] = 0;
            const size_t windowsLen = wcslen(windows), gameLen = wcslen(game);
            HMODULE      modules[1024];
            DWORD        bytes = 0;
            if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes)) return std::format("unknown (error {})", GetLastError());
            std::string text;
            uint32_t    count = 0;
            for (DWORD i = 0; i < bytes / sizeof(HMODULE) && i < 1024; ++i)
            {
                wchar_t path[MAX_PATH] = {};
                if (!GetModuleFileNameW(modules[i], path, MAX_PATH)) continue;
                if (_wcsnicmp(path, windows, windowsLen) == 0 || _wcsnicmp(path, game, gameLen) == 0) continue;
                char utf8[MAX_PATH * 2] = {};
                WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8) - 1, nullptr, nullptr);
                ++count;
                if (text.size() < 500) text += std::format("{}{}", text.empty() ? "" : ", ", utf8);
            }
            return text.empty() ? std::string("none") : std::format("{} ({})", count, text);
        }
    }

    void LogHooks(const char* when)
    {
        Backend& b = B();
        if (!b.display || !b.display->Started()) return;
        static std::string last;
        std::string        now = std::format("{}; modules from outside Windows and the game's folder: {}", b.display->PresentHooks(), ForeignModules());
        if (now == last) return;
        last = now;
        wxl::Log::Info("gx switch: what sits on the way to the screen ({}): {}", when, now);
    }

    std::string Cover(HWND hwnd)
    {
        if (!hwnd || !IsWindow(hwnd)) return "no window";
        RECT wr{};
        GetWindowRect(hwnd, &wr);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        const bool known  = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mi) != FALSE;
        const bool covers = known && EqualRect(&wr, &mi.rcMonitor);
        std::string above;
        uint32_t    count = 0;
        for (HWND w = GetWindow(hwnd, GW_HWNDPREV); w && count < 64; w = GetWindow(w, GW_HWNDPREV), ++count)
        {
            if (!IsWindowVisible(w)) continue;
            DWORD cloaked = 0;
            if (SUCCEEDED(DwmGetWindowAttribute(w, DWMWA_CLOAKED, &cloaked, sizeof(cloaked))) && cloaked) continue;
            RECT r{}, both{};
            if (!GetWindowRect(w, &r) || !IntersectRect(&both, &r, &wr)) continue;
            above += std::format("{}{} at ({},{})-({},{}) ex 0x{:08X}", above.empty() ? "" : "; ", DisplayCheck::Describe(w), r.left, r.top, r.right,
                                 r.bottom, static_cast<uint32_t>(GetWindowLongA(w, GWL_EXSTYLE)));
            if (above.size() > 400) break;
        }
        CURSORINFO ci{};
        ci.cbSize = sizeof(ci);
        const bool    cursor = GetCursorInfo(&ci) != FALSE;
        const HCURSOR ours   = HardwareCursor::CursorHandle();
        return std::format("window ({},{})-({},{}) style 0x{:08X}, monitor ({},{})-({},{}): {}; visible windows above it over its area: {}; "
                           "cursor {} (handle 0x{:X}, the client's image {})",
                           wr.left, wr.top, wr.right, wr.bottom, static_cast<uint32_t>(GetWindowLongA(hwnd, GWL_STYLE)),
                           mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom,
                           !known ? "monitor unknown" : covers ? "covers it exactly" : "does NOT cover it exactly",
                           above.empty() ? std::string("none") : above,
                           !cursor ? "unknown" : (ci.flags & CURSOR_SHOWING) ? "shown" : "hidden",
                           reinterpret_cast<uintptr_t>(ci.hCursor), ci.hCursor && ci.hCursor == ours ? "yes" : "no");
    }
}
