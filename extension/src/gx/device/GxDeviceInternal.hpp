// Shared state and internal declarations of the client's CGxDevice without D3D9 (GxDeviceVk.cpp and device/*.cpp).
//
// Split by responsibility from GxDeviceVk.cpp:
//   - GxDeviceVk.cpp: device creation, capabilities, window/format slots, present/clear/draw, vtable and public API;
//   - device/GxDeviceResources.cpp: pools, buffers, textures, shaders and shadow constants;
//   - device/GxDeviceCursor.cpp: the Win32 hardware cursor and its window subclass;
//   - device/GxDeviceCheck.cpp: window, swapchain, GDI and foreign-module diagnostics.

#pragma once

#include "gx/GxCapture.hpp"
#include "gx/GxDeviceVk.hpp"
#include "gx/switch/SwitchDisplay.hpp"

#include <wxl/wxl.hpp>
#include <wxl/abi/GraphicsDevice.h>
#include <wxl/game/GxDevice.hpp>
#include <wxl/offsets/CGxBuf.hpp>
#include <wxl/offsets/CGxCaps.hpp>
#include <wxl/offsets/CGxDevice.hpp>
#include <wxl/offsets/CGxDeviceD3d.hpp>
#include <wxl/offsets/CGxFormat.hpp>
#include <wxl/offsets/CGxPool.hpp>
#include <wxl/offsets/CGxShader.hpp>
#include <wxl/offsets/CGxTex.hpp>

#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    namespace off = wxl::offsets;
    namespace gxd = wxl::game::gxdevice;
    namespace cap = wxl::vulkan::extension::gx::capture;
    namespace sw  = wxl::vulkan::extension::gx::sw;

    constexpr uint32_t kVtableSlots = 84;
    constexpr size_t   kDeviceSize  = off::CGxDeviceD3d::fields::kSize;  // 0x3EA4, as CGxDevice__NewD3d 0x00689EF0

    // Wow.exe 3.3.5a (12340). The base CGxDevice's functions the slots call, read in its vtable 0x00A2DDC0.
    constexpr uintptr_t kShadowConstants      = 0x00C5DFE0;  // CGxDevice::s_shadowConstants[2] (0 pixel, 1 vertex)
    constexpr uintptr_t kBaseTexMarkAsUpdated = 0x00684900;  // slot 0
    constexpr uintptr_t kBaseDeviceCreateWin  = 0x00682CD0;  // slot 9
    constexpr uintptr_t kBaseDeviceCreate     = 0x00682CB0;  // slot 10
    constexpr uintptr_t kBaseDeviceSetFormat  = 0x006840F0;  // slot 13
    constexpr uintptr_t kBaseSetGammaRamp     = 0x00684190;  // slot 15
    constexpr uintptr_t kBaseSetGamma         = 0x00684170;  // slot 16
    constexpr uintptr_t kBaseDeviceSetRt      = 0x006842A0;  // slot 23
    constexpr uintptr_t kBaseScenePresent     = 0x00682E50;  // slot 38
    constexpr uintptr_t kBasePoolDestroy      = 0x00688340;  // slot 53
    constexpr uintptr_t kBaseBufLock          = 0x00683150;  // slot 54
    constexpr uintptr_t kBaseBufUnlock        = 0x00683180;  // slot 55
    constexpr uintptr_t kBaseBufData          = 0x00683130;  // slot 56
    constexpr uintptr_t kBaseTexDestroy       = 0x00687980;  // slot 58
    constexpr uintptr_t kBaseShaderCreate     = 0x006897C0;  // slot 68
    constexpr uintptr_t kBaseShaderDestroy    = 0x00687820;  // slot 69
    constexpr uintptr_t kBaseShaderConstSet   = 0x006833E0;  // slot 70
    constexpr uintptr_t kBaseShaderLoad       = 0x00684970;  // CGxDevice::IShaderLoad
    constexpr uintptr_t kBaseICursorCreate    = 0x00684AD0;  // slot 2, CGxDevice::ICursorCreate
    constexpr uintptr_t kBaseICursorDestroy   = 0x006835E0;  // slot 3, CGxDevice::ICursorDestroy
    constexpr uintptr_t kBaseCursorSetVisible = 0x00683640;  // slot 73, CGxDevice::CursorSetVisible
    constexpr uintptr_t kClampRectToWindow    = 0x00683CE0;  // CGxDevice::ClampRectToWindow (this, CiRect&)
    constexpr uintptr_t kPixelsSetCount       = 0x00616CA0;  // TSGrowableArray<CImVector>::SetCount (this, count)
    constexpr uintptr_t kUiVertexShaders      = 0x00C5DFD8;  // CGxDevice::s_uiVertexShader[2]
    constexpr uintptr_t kUiPixelShader        = 0x00C5FFFC;  // CGxDevice::s_uiPixelShader
    constexpr uintptr_t kD3dXformSetProjection = 0x006A9B40;  // slot 40
    constexpr uintptr_t kD3dCapsWindowSize     = 0x006A5A00;  // slot 35
    constexpr uintptr_t kD3dCapsWindowScreen   = 0x006A9920;  // slot 36
    constexpr uintptr_t kMaxAnisoGlobal0       = 0x00AD8F7C;
    constexpr uintptr_t kMaxAnisoGlobal1       = 0x00AD8F80;

    constexpr uint32_t kPoolUsageStream = 2;  // EGxPoolUsage
    constexpr uint32_t kShaderVertex    = 0;  // EGxShTarget
    constexpr uint32_t kShaderPixel     = 4;

    template <class T>
    T* At(void* object, size_t offset)
    {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(object) + offset);
    }

    struct Samples
    {
        std::vector<float> values;
        void               Add(double us) { values.push_back(static_cast<float>(us)); }
        std::string        Text()
        {
            if (values.empty()) return "-";
            std::sort(values.begin(), values.end());
            const float p50 = values[values.size() / 2], p99 = values[(values.size() * 99) / 100], max = values.back();
            values.clear();
            return std::format("{:.0f}/{:.0f}/{:.0f}", p50, p99, max);
        }
    };

    struct Backend
    {
        wxl::vulkan::extension::gx::vkdevice::FatalFn   onFatal = nullptr;
        wxl::Service<WXL_GraphicsDeviceApi>   graphics;
        bool                                  factory = false;
        std::array<const void*, kVtableSlots> vtable{};
        bool                                  vtableBuilt = false;
        std::unique_ptr<sw::SwitchDisplay>    display;

        void*    device       = nullptr;
        bool     tearingDown  = false;
        uint32_t presentFrame = 0;
        uint32_t submitted    = 0;
        uint32_t readPixels   = 0;
        int      framesInFlight = -1, shadowAnisotropy = -1;
        int      framesInFlightSent = 3;
        int      pipelineWarm = -1;
        int      alphaTestVariants = -1;
        int      nativePasses = -1;
        int      keyedMutex = -1;
        Samples  backlogKiB, frameKiB, behindFromPct;

        std::vector<uint8_t>                            emergency;
        std::unordered_map<void*, std::vector<uint8_t>> backings;

        uint32_t frames = 0, occluded = 0;
        uint64_t streamBytes = 0;
        Samples  captureUs, waitHostUs, acquireUs, copyUs, presentUs, ageUs;
        Samples  onScreenUs;
        uint64_t lastRequestQpc = 0;
        std::array<std::pair<uint32_t, uint64_t>, 16> presentQpcs{};
        uint32_t presentsMatched = 0, statsFailures = 0, lastShownPresent = 0;
        long     statsError = 0;
        std::unique_ptr<sw::PresentLatency> latency;
        uint32_t latencyLastPresent = 0;
        uint32_t modeChanges = 0, modeLines = 0;
        Samples  drawUs, dataUs, uploadUs, streamUs;
        Samples  constantsUs;
        uint64_t kindBytes[7] = {}, dataSkippedBytes = 0;
        uint64_t uploads = 0;
        uint32_t keyframeShown = 0;

        bool     displayCheck     = true;
        uint32_t setFormatCalls   = 0;
        uint32_t wmLogged         = 0;
        uint32_t watchLines       = 0;
        uint32_t worldEnterChecks = 0;
        uint64_t watchKey         = ~0ull;
    };

    Backend& B();
    [[noreturn]] void FailGame(const std::string& reason);

    // --- Resources (device/GxDeviceResources.cpp) ---
    void     FlushShadowConstants();
    uint8_t* Backing(void* pool, uint32_t& size);
    void     CreateDeviceObjects(void* self, const void* format);
    void     DestroyDeviceObjects(void* self);

    void __fastcall    VkITexMarkAsUpdated(void* self, void*, void* tex);
    int32_t __fastcall VkPoolSizeSet(void*, void*, void* pool, uint32_t size);
    void __fastcall    VkPoolDestroy(void* self, void*, void* pool);
    char* __fastcall   VkBufLock(void* self, void*, void* buf);
    int32_t __fastcall VkBufUnlock(void* self, void*, void* buf, uint32_t size);
    void __fastcall    VkBufData(void* self, void*, void* buf, const void* data, uint32_t size, uint32_t offset);
    void __fastcall    VkTexDestroy(void* self, void*, void* tex);
    int32_t __fastcall VkTexCopy(void* self, void*, void* dest, const int32_t* destPos, const int32_t* srcPos, const int32_t* size,
                                 uint32_t level, uint32_t plane);
    int32_t __fastcall VkTexStretch(void* self, void*, void* dest, const int32_t* destRect, const int32_t* srcRect, uint32_t level,
                                    uint32_t face);
    void __fastcall    VkIShaderCreate(void* self, void*, void* shader);
    void __fastcall    VkShaderCreate(void* self, void*, void** shaders, int32_t target, const char* path, const char* name, uint32_t perms);
    void __fastcall    VkShaderDestroy(void* self, void*, void** shaderRef);
    int32_t __fastcall VkIShaderReload(void* self, void*, void* shader, uint32_t a, uint32_t b);
    void __fastcall    VkShaderConstantsSet(void* self, void*, int32_t target, uint32_t index, const float* constants, uint32_t count);

    // --- Hardware cursor (device/GxDeviceCursor.cpp) ---
    namespace HardwareCursor
    {
        void    Update(void* self);
        HCURSOR CursorHandle();
    }
    void __fastcall VkCursorSetVisible(void* self, void*, int32_t visible);

    // --- Display & window diagnostics (device/GxDeviceCheck.cpp) ---
    namespace DisplayCheck
    {
        bool Due(uint32_t frame);
        void Watch(uint32_t frame, HWND hwnd);
        void Full(uint32_t frame, HWND hwnd, const sw::DisplayProbe& probe, const sw::ShowTimes& times);
        void LogWindowOnFormat( HWND hwnd, bool made, bool visibleAtCreation, BOOL foreground);
    }
    std::string Cover(HWND hwnd);
    void        LogHooks(const char* when);

    // --- Presentation, clears & readback (device/GxDevicePresent.cpp) ---
    bool LiveWrite(void*, const void* data, uint32_t size);
    void LiveEnd(void*, uint32_t frame, uint32_t, uint32_t, uint64_t requestQpc, uint64_t captureMicros, uint64_t bytes);
    void __fastcall    VkDeviceReadPixels(void* self, void*, int32_t* rect, void* pixels);
    int32_t __fastcall VkDeviceReadDepths(void*, void*, void*, void*);
    void __fastcall    VkScenePresent(void* self, void*);
    void __fastcall    VkSceneClear(void* self, void*, uint32_t mask, uint32_t argb);
}
