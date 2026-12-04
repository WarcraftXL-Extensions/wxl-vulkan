// The system cursor for CGxDevice::m_hwCursor (gxCursor on), as D3D9 gives it: CGxDeviceD3d::ICursorDraw 0x0068E810
// hands the 32 x 32 image (m_cursor, A8R8G8B8 rows from the top) and its hotspot to SetCursorProperties, and
// WindowProcD3d 0x006A0360 answers WM_SETCURSOR over the client area with ShowCursor(m_cursorVisible && m_hwCursor).
// Here the image becomes an HCURSOR, set over the client area by a subclass of the game's window and at each present
// when it changed.

#include "gx/device/GxDeviceInternal.hpp"

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    namespace HardwareCursor
    {
        namespace
        {
            HWND     g_hwnd     = nullptr;
            WNDPROC  g_previous = nullptr;
            HCURSOR  g_cursor   = nullptr;
            HCURSOR  g_shown    = nullptr;
            uint64_t g_imageKey = 0;
            bool     g_on       = false;
            bool     g_logged   = false;

            HCURSOR Wanted(void* device)
            {
                return gxd::Field<int32_t>(device, off::CGxDevice::fields::m_cursorVisible) ? g_cursor : nullptr;
            }

            LRESULT CALLBACK Proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
            {
                const WNDPROC previous = g_previous;
                if (message == WM_SETCURSOR && g_on && LOWORD(lparam) == HTCLIENT && B().device)
                {
                    g_shown = Wanted(B().device);
                    SetCursor(g_shown);
                    return TRUE;
                }
                if (message == WM_NCDESTROY && hwnd == g_hwnd)
                {
                    SetWindowLongPtrA(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(previous));
                    g_hwnd     = nullptr;
                    g_previous = nullptr;
                }
                return CallWindowProcA(previous, hwnd, message, wparam, lparam);
            }

            void Attach(HWND hwnd)
            {
                if (!hwnd || hwnd == g_hwnd) return;
                g_previous = reinterpret_cast<WNDPROC>(SetWindowLongPtrA(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&Proc)));
                g_hwnd     = g_previous ? hwnd : nullptr;
            }

            HCURSOR Make(const uint32_t* argb, uint32_t hotX, uint32_t hotY)
            {
                BITMAPV5HEADER header{};
                header.bV5Size        = sizeof(header);
                header.bV5Width       = 32;
                header.bV5Height      = -32;  // rows from the top, as m_cursor
                header.bV5Planes      = 1;
                header.bV5BitCount    = 32;
                header.bV5Compression = BI_BITFIELDS;
                header.bV5RedMask     = 0x00FF0000;
                header.bV5GreenMask   = 0x0000FF00;
                header.bV5BlueMask    = 0x000000FF;
                header.bV5AlphaMask   = 0xFF000000;
                void*   bits  = nullptr;
                HDC     dc    = GetDC(nullptr);
                HBITMAP color = CreateDIBSection(dc, reinterpret_cast<BITMAPINFO*>(&header), DIB_RGB_COLORS, &bits, nullptr, 0);
                ReleaseDC(nullptr, dc);
                if (!color || !bits)
                {
                    if (color) DeleteObject(color);
                    return nullptr;
                }
                std::memcpy(bits, argb, 32 * 32 * 4);
                static const uint8_t kZero[32 * 4] = {};
                HBITMAP   mask = CreateBitmap(32, 32, 1, 1, kZero);
                ICONINFO  info{ FALSE, hotX, hotY, mask, color };
                HCURSOR   cursor = CreateIconIndirect(&info);
                DeleteObject(color);
                if (mask) DeleteObject(mask);
                return cursor;
            }
        }

        HCURSOR CursorHandle() { return g_cursor; }

        void Update(void* self)
        {
            g_on = gxd::Field<int32_t>(self, off::CGxDevice::fields::m_hwCursor) != 0;
            if (!g_logged)
            {
                g_logged = true;
                wxl::Log::Info("gx switch: cursor: {}", g_on ? "the system's (gxCursor on, as D3D9's SetCursorProperties): Windows moves it at the "
                                                               "mouse's rate, apart from the frames"
                                                             : "drawn into the frame (gxCursor off), as D3D9 without a hardware cursor");
            }
            if (!g_on) return;
            Attach(gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd));

            const auto*    image = At<uint32_t>(self, off::CGxDevice::fields::m_cursor);
            const uint32_t hotX  = gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_cursorHotspotX);
            const uint32_t hotY  = gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_cursorHotspotY);
            uint64_t key = 1469598103934665603ull ^ (static_cast<uint64_t>(hotX) << 32 | hotY);
            for (uint32_t i = 0; i < 32 * 32; ++i) key = (key ^ image[i]) * 1099511628211ull;
            if (key != g_imageKey || !g_cursor)
            {
                HCURSOR made = Make(image, hotX, hotY);
                if (made)
                {
                    if (g_cursor) DestroyCursor(g_cursor);
                    g_cursor   = made;
                    g_imageKey = key;
                    g_shown    = reinterpret_cast<HCURSOR>(-1);
                }
            }

            const HCURSOR wanted = Wanted(self);
            if (wanted == g_shown || !g_hwnd) return;
            POINT point{};
            RECT  rect{};
            if (!GetCursorPos(&point) || !ScreenToClient(g_hwnd, &point) || !GetClientRect(g_hwnd, &rect)) return;
            if (point.x >= rect.left && point.x < rect.right && point.y >= rect.top && point.y < rect.bottom)
            {
                SetCursor(wanted);
                g_shown = wanted;
            }
        }

        void ApplyVisibilityNow(void* self)
        {
            if (!g_on || !gxd::Field<int32_t>(self, off::CGxDevice::fields::m_context) || !g_hwnd) return;
            POINT point{};
            RECT  rect{};
            if (!GetCursorPos(&point) || !ScreenToClient(g_hwnd, &point) || !GetClientRect(g_hwnd, &rect)) return;
            if (point.x >= rect.left && point.x < rect.right && point.y >= rect.top && point.y < rect.bottom)
            {
                g_shown = Wanted(self);
                SetCursor(g_shown);
            }
        }
    }

    void __fastcall VkCursorSetVisible(void* self, void*, int32_t visible)
    {
        reinterpret_cast<void(__fastcall*)(void*, void*, int32_t)>(kBaseCursorSetVisible)(self, nullptr, visible);
        HardwareCursor::ApplyVisibilityNow(self);
    }
}
