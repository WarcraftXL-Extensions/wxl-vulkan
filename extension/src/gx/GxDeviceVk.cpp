// The client's CGxDevice without D3D9 (GxDeviceVk.hpp): the vtable the switch lays on the device the engine builds.
//
// Split by responsibility across device/GxDeviceInternal.hpp, device/GxDeviceResources.cpp, device/GxDeviceCursor.cpp,
// device/GxDeviceCheck.cpp, device/GxDevicePresent.cpp, and device/GxDeviceOptions.cpp.

#include "gx/device/GxDeviceInternal.hpp"

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    Backend& B()
    {
        static auto* backend = new Backend();  // left to the process' exit: the device outlives the extension's statics
        return *backend;
    }

    [[noreturn]] void FailGame(const std::string& reason)
    {
        if (B().display) wxl::Log::Error("gx switch: at the stop: {}", B().display->GpuState());
        wxl::Log::Error("gx switch: the game stops: {}", reason);
        if (B().onFatal) B().onFatal(("Vulkan (Render.VulkanBackend): " + reason).c_str());
        ExitProcess(1);
    }

    namespace
    {
        void InitCaps(void* device)
        {
            auto& caps = *At<off::layout::CGxCaps>(device, off::CGxDevice::fields::m_caps);
            std::memset(&caps, 0, sizeof(caps));
            caps.m_colorFormat       = 0;  // GxCF_argb
            caps.unk_0018            = 1;
            caps.m_numTmus           = 8;
            caps.m_pixelCenterOnEdge = 0;
            caps.m_texelCenterOnEdge = 1;
            for (auto& size : caps.m_texMaxSize) size = 16384;
            caps.m_maxIndex             = 0xFFFFFFu;
            caps.m_texFilterTrilinear   = 1;
            caps.m_texFilterAnisotropic = 1;
            caps.m_maxTexAnisotropy     = 16;
            caps.m_depthBias            = 1;
            caps.m_numStreams           = 16;
            // As CGxDeviceD3d::ISetCaps (m_d3dCaps.Caps2 & 1 == 0): 0 lets wxl-modern-m2's SetVertexWindow shift
            // CGxBuf::m_index by wideStart * stride for submeshes past 65535 vertices, which the host's PoolSource
            // binds at that byte offset.
            caps.m_streamOffset                   = 0;
            caps.m_shaderTargets[kShaderPixel]    = 4;  // ps_3_0
            caps.m_shaderTargets[kShaderVertex]   = 3;  // vs_3_0
            caps.m_shaderConstants[kShaderVertex] = 256;
            for (int i = 1; i <= 12; ++i) caps.m_texFmt[i] = 1;
            caps.m_texFmt[1]       = 0;
            caps.m_generateMipMaps = 1;
            caps.m_rttFormat[2]    = 1;  // Argb8888
            caps.m_rttFormat[5]    = 1;  // Rgb565
            caps.m_rttFormat[10]   = 1;  // Gr1616F
            caps.m_rttFormat[11]   = 1;  // R32F
            caps.m_rttFormat[12]   = 1;  // D24X8
            caps.m_colorWrite      = 1;
            caps.m_hwCursor        = 1;
            caps.m_maxClipPlanes   = 8;
            caps.m_texTarget[0]    = 1;  // 2d
            caps.m_texTarget[1]    = 1;  // cube map
            caps.m_texTarget[2]    = 0;  // rectangle
            caps.m_texTarget[3]    = 1;  // non power of two
            caps.m_texNonPow2      = 0;
            caps.m_occlusionQuery  = 0;
            caps.m_pointParameters = 1;
            caps.m_pointScaleMax   = 8192.0f;
            caps.m_pointSprite     = 1;
            caps.m_blendFactor     = 1;
            caps.m_shaderAlphaRef  = 1;
            caps.unk_0134          = 0;
            caps.unk_0138          = 0;
            *reinterpret_cast<uint32_t*>(kMaxAnisoGlobal0) = 3;
            *reinterpret_cast<uint32_t*>(kMaxAnisoGlobal1) = 3;
        }

        std::pair<uint32_t, uint32_t> ClientSize(HWND hwnd)
        {
            RECT rc{};
            GetClientRect(hwnd, &rc);
            return { static_cast<uint32_t>((std::max)(1L, rc.right - rc.left)), static_cast<uint32_t>((std::max)(1L, rc.bottom - rc.top)) };
        }

        void SetWindowRect(void* self, uint32_t w, uint32_t h)
        {
            const float rect[4] = { 0.0f, 0.0f, static_cast<float>(h), static_cast<float>(w) };
            gxd::SetDefWindow(self, rect);
        }

        void __fastcall VkIRsSendToHw(void*, void*, uint32_t) {}

        void StopDisplay()
        {
            Backend& b = B();
            cap::StopLiveMirror();
            cap::SetDirectMode(false);
            if (b.display) b.display->Stop();
        }

        void __fastcall VkDeviceDestroy(void* self, void*)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*)>(off::CGxDevice::DeviceDestroy)(self, nullptr);
            DestroyDeviceObjects(self);
            StopDisplay();
            HWND&     hwnd = gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd);
            uint32_t& own  = gxd::Field<uint32_t>(self, off::CGxDeviceD3d::fields::m_ownhwnd);
            if (hwnd && own) DestroyWindow(hwnd);
            hwnd = nullptr;
            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_context)       = 0;
            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowVisible) = 0;
            if (B().device == self) B().device = nullptr;
        }

        void* __fastcall VkDtor(void* self, void*, uint32_t flags)
        {
            B().tearingDown = true;
            VkDeviceDestroy(self, nullptr);
            gxd::DestroyBase(self);
            B().tearingDown = false;
            if (flags & 1u) std::free(self);
            return self;
        }

        int32_t __fastcall VkDeviceSetFormat(void* self, void*, const void* format)
        {
            if (!format) return 0;
            Backend& b = B();
            gxd::RegisterWindowClass();

            uint8_t copy[off::CGxFormat::fields::kSize];
            std::memcpy(copy, format, sizeof(copy));
            std::memcpy(At<uint8_t>(self, off::CGxDevice::fields::m_format), copy, sizeof(copy));

            HWND&     hwnd = gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd);
            uint32_t& own  = gxd::Field<uint32_t>(self, off::CGxDeviceD3d::fields::m_ownhwnd);
            if (hwnd && own)
            {
                if (b.display) b.display->DetachWindow();
                ShowWindow(hwnd, SW_HIDE);
                DestroyWindow(hwnd);
                hwnd = nullptr;
            }
            const bool made = !hwnd;
            if (!hwnd)
            {
                if (!gxd::CreateGameWindow(self, copy)) return 0;
                own = 1;
            }
            ++b.setFormatCalls;
            const bool visibleAtCreation = IsWindowVisible(hwnd) != FALSE;
            reinterpret_cast<int32_t(__fastcall*)(void*, void*, const void*)>(kBaseDeviceSetFormat)(self, nullptr, copy);

            const auto [w, h] = ClientSize(hwnd);
            SetWindowRect(self, w, h);

            std::string error;
            if (!b.display->Started())
            {
                if (!b.display->Start(hwnd, w, h, error)) FailGame(error);
                cap::SetDirectMode(true);
                if (!cap::StartLiveMirror(&LiveWrite, &LiveEnd, nullptr)) FailGame("the GX capture would not start its live stream");
                wxl::Log::Info("gx switch: Vulkan renders the game: {}x{}, keyed mutex {}, vertical sync {} (gxVSync; off: presents {}), "
                               "started in {:.1f} ms on {}",
                               w, h, b.display->KeyedMutex() ? 1 : 0,
                               gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_format + off::CGxFormat::fields::m_vsync) ? "on" : "off",
                               b.display->Tearing() ? "unsynchronised (tearing allowed, as D3D9's IMMEDIATE)"
                                                    : "held to the refresh (no tearing support)",
                               b.display->StartMs(), b.display->Gpu().line);
            }
            else if (!b.display->AttachWindow(hwnd, w, h, error))
            {
                FailGame(error);
            }
            if (!b.latency)
            {
                LARGE_INTEGER frequency{};
                QueryPerformanceFrequency(&frequency);
                b.latency = std::make_unique<sw::PresentLatency>(frequency.QuadPart);
            }
            b.latency->NewSwapChain();
            b.latencyLastPresent = 0;
            wxl::Log::Info("gx switch: the way to the screen (DeviceSetFormat call {}): {}; {}", b.setFormatCalls,
                           b.display->DescribePresentPath(), Cover(hwnd));
            LogHooks("the window made");

            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_context)       = 1;
            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_intF5C)        = 0;
            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowVisible) = 1;
            gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowFocus)   = 1;
            gxd::Field<void*>(self, off::CGxDeviceD3d::fields::m_d3dDevice)    = nullptr;
            CreateDeviceObjects(self, copy);
            const BOOL foreground = SetForegroundWindow(hwnd);
            if (b.displayCheck) DisplayCheck::LogWindowOnFormat(hwnd, made, visibleAtCreation, foreground);
            cap::SceneBegin(self);
            return 1;
        }

        int32_t __fastcall VkDeviceCreateOnWindow(void* self, void*, void* hwnd, const void* format)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*, void*, const void*)>(kBaseDeviceCreateWin)(self, nullptr, hwnd, format);
            gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd)        = static_cast<HWND>(hwnd);
            gxd::Field<uint32_t>(self, off::CGxDeviceD3d::fields::m_ownhwnd) = 0;
            return VkDeviceSetFormat(self, nullptr, format);
        }

        int32_t __fastcall VkDeviceCreate(void* self, void*, void* wndProc, const void* format)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*, void*, const void*)>(kBaseDeviceCreate)(self, nullptr, wndProc, format);
            return VkDeviceSetFormat(self, nullptr, format);
        }

        void __fastcall VkDeviceEvictResources(void*, void*) {}

        void __fastcall VkDeviceSetBaseMipLevel(void* self, void*, uint32_t level)
        {
            gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_baseMipLevel) = level;
        }

        void __fastcall VkDeviceSetGammaRamp(void* self, void*, const void* ramp)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*, const void*)>(kBaseSetGammaRamp)(self, nullptr, ramp);
            cap::GammaUpdated();
        }

        void __fastcall VkDeviceSetGamma(void* self, void*, float gamma)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*, float)>(kBaseSetGamma)(self, nullptr, gamma);
            cap::GammaUpdated();
        }

        HWND __fastcall VkDeviceWindow(void* self, void*) { return gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd); }

        void __fastcall VkDeviceWM(void* self, void*, uint32_t msg, uint32_t wParam, uint32_t)
        {
            if (B().displayCheck && B().wmLogged < 24)
            {
                ++B().wmLogged;
                static constexpr const char* kNames[] = { "focus lost", "size", "shown", "focus" };
                wxl::Log::Info("gx switch: window message after {} frame(s): DeviceWM {} ({}), wParam {}", B().presentFrame, msg,
                               msg < 4 ? kNames[msg] : "?", wParam);
            }
            switch (msg)
            {
                case 0: gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowFocus) = 0; break;
                case 3: gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowFocus) = 1; break;
                case 2: gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowVisible) = wParam ? 1 : 0; break;
                case 1:
                {
                    if (wParam == SIZE_MINIMIZED)
                    {
                        gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowVisible) = 0;
                        return;
                    }
                    gxd::Field<int32_t>(self, off::CGxDevice::fields::m_windowVisible) = 1;
                    const HWND hwnd = gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd);
                    if (!hwnd || !B().display || !B().display->Started()) return;
                    const auto [w, h] = ClientSize(hwnd);
                    if (w == B().display->Width() && h == B().display->Height()) return;
                    SetWindowRect(self, w, h);
                    std::string error;
                    if (!B().display->Resize(w, h, error)) FailGame(error);
                    wxl::Log::Info("gx switch: window {}x{}: swap chain and the engine's images resized", w, h);
                    break;
                }
                default: break;
            }
        }

        void __fastcall VkDeviceSetRenderTarget(void* self, void*, uint32_t buffer, void* tex, uint32_t plane)
        {
            reinterpret_cast<void(__fastcall*)(void*, void*, uint32_t, void*, uint32_t)>(kBaseDeviceSetRt)(self, nullptr, buffer, tex, plane);
            cap::Target(self, buffer, tex, plane);
        }

        void __fastcall VkDeviceNoOp0(void*, void*) {}
        void __fastcall VkDeviceNoOp1(void*, void*, uint32_t) {}
        void __fastcall VkDeviceCopyTex(void*, void*, void*, uint32_t, void*, uint32_t) {}

        using DeviceDrawFn             = void(__fastcall*)(void* self, void* edx, const void* batch, int32_t count);
        constexpr uintptr_t kD3dDraw   = 0x006A3620;
        constexpr int       kInnermost = 0x7FFFFFFF;
        wxl::Hook<DeviceDrawFn> g_drawEnd;

        void __fastcall DrawEnd(void* self, void* edx, const void* batch, int32_t count)
        {
            if (self != B().device) return g_drawEnd(self, edx, batch, count);
            FlushShadowConstants();
            cap::Draw(self, batch, count);
        }

        void __fastcall VkDraw(void* self, void*, const void* batch, int32_t count)
        {
            if (!gxd::HasContext(self) || gxd::Field<int32_t>(self, off::CGxDevice::fields::m_intF5C)) return;
            gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_hwMasterEnables) =
                gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_appMasterEnables);
            reinterpret_cast<DeviceDrawFn>(kD3dDraw)(self, nullptr, batch, count);
        }

        int32_t __fastcall VkQueryBegin(void*, void*, void*) { return 0; }
        int32_t __fastcall VkQueryEnd(void*, void*, void*) { return 0; }
        int32_t __fastcall VkQueryGetParam(void*, void*, void*, uint32_t, uint32_t*) { return 0; }
        int32_t __fastcall VkQueryGetData(void*, void*, void*, void*) { return 0; }

        void __fastcall VkStereoSet(void*, void*, uint32_t) {}
        float __fastcall VkStereoGetFloat(void*, void*) { return 0.0f; }
        int32_t __fastcall VkStereoGetInt(void*, void*) { return 0; }

        template <class Fn>
        const void* Slot(Fn fn)
        {
            return reinterpret_cast<const void*>(fn);
        }

        void BuildVtable(const void* const* base)
        {
            Backend& b = B();
            if (b.vtableBuilt) return;
            for (uint32_t i = 0; i < kVtableSlots; ++i) b.vtable[i] = base[i];
            auto& v = b.vtable;
            v[0]  = Slot(&VkITexMarkAsUpdated);
            v[1]  = Slot(&VkIRsSendToHw);
            v[8]  = Slot(&VkDtor);
            v[9]  = Slot(&VkDeviceCreateOnWindow);
            v[10] = Slot(&VkDeviceCreate);
            v[11] = Slot(&VkDeviceDestroy);
            v[12] = Slot(&VkDeviceEvictResources);
            v[13] = Slot(&VkDeviceSetFormat);
            v[14] = Slot(&VkDeviceSetBaseMipLevel);
            v[15] = Slot(&VkDeviceSetGammaRamp);
            v[16] = Slot(&VkDeviceSetGamma);
            v[17] = Slot(&VkDeviceWindow);
            v[20] = Slot(&VkDeviceReadPixels);
            v[21] = Slot(&VkDeviceReadDepths);
            v[22] = Slot(&VkDeviceWM);
            v[23] = Slot(&VkDeviceSetRenderTarget);
            v[24] = Slot(&VkDeviceNoOp0);
            v[25] = Slot(&VkDeviceNoOp0);
            v[26] = Slot(&VkDeviceNoOp1);
            v[27] = Slot(&VkDeviceCopyTex);
            v[35] = reinterpret_cast<const void*>(kD3dCapsWindowSize);
            v[36] = reinterpret_cast<const void*>(kD3dCapsWindowScreen);
            v[38] = Slot(&VkScenePresent);
            v[39] = Slot(&VkSceneClear);
            v[40] = reinterpret_cast<const void*>(kD3dXformSetProjection);
            v[42] = Slot(&VkDraw);
            v[52] = Slot(&VkPoolSizeSet);
            v[53] = Slot(&VkPoolDestroy);
            v[54] = Slot(&VkBufLock);
            v[55] = Slot(&VkBufUnlock);
            v[56] = Slot(&VkBufData);
            v[58] = Slot(&VkTexDestroy);
            v[59] = Slot(&VkTexCopy);
            v[60] = Slot(&VkTexStretch);
            v[64] = Slot(&VkQueryBegin);
            v[65] = Slot(&VkQueryEnd);
            v[66] = Slot(&VkQueryGetParam);
            v[67] = Slot(&VkQueryGetData);
            v[68] = Slot(&VkShaderCreate);
            v[69] = Slot(&VkShaderDestroy);
            v[70] = Slot(&VkShaderConstantsSet);
            v[71] = Slot(&VkIShaderReload);
            v[72] = Slot(&VkIShaderCreate);
            v[73] = Slot(&VkCursorSetVisible);
            v[76] = Slot(&VkStereoSet);
            v[77] = Slot(&VkStereoGetFloat);
            v[78] = Slot(&VkStereoSet);
            v[79] = Slot(&VkStereoGetFloat);
            v[80] = Slot(&VkStereoGetInt);
            b.vtableBuilt = true;
        }

        void* __cdecl DeviceFactory(int api, void* wndProc, void*)
        {
            Backend&    b        = B();
            const auto* graphics = b.graphics.Get();
            if (!graphics) return nullptr;
            void* device = std::calloc(1, kDeviceSize);
            if (!device) return nullptr;
            graphics->InitBaseDevice(device);
            BuildVtable(graphics->GetBaseVTable());
            *reinterpret_cast<const void**>(device)                           = b.vtable.data();
            gxd::Field<uint32_t>(device, off::CGxDevice::fields::m_api)        = static_cast<uint32_t>(api);
            gxd::Field<void*>(device, off::CGxDevice::fields::m_windowProc)    = wndProc;
            gxd::Field<void*>(device, off::CGxDeviceD3d::fields::m_d3dDevice) = nullptr;
            InitCaps(device);
            b.device = device;
            wxl::Log::Info("gx switch: the client's device made without D3D9 ({} bytes, GX api {})", kDeviceSize, api);
            return device;
        }
    }
}

namespace wxl::vulkan::extension::gx::vkdevice
{
    using namespace internal;

    void RegisterMessages(HostPort& host)
    {
        Backend& b = B();
        if (!b.display)
        {
            b.display = std::make_unique<sw::SwitchDisplay>(host);
            b.display->Register();
            if (b.framesInFlight > 0)
                b.display->SetOptions(static_cast<uint32_t>(b.framesInFlightSent), static_cast<uint32_t>((std::max)(b.shadowAnisotropy, 0)));
            if (b.pipelineWarm >= 0) b.display->SetPipelineWarm(b.pipelineWarm != 0);
            if (b.alphaTestVariants >= 0) b.display->SetAlphaTestVariants(b.alphaTestVariants != 0);
            if (b.nativePasses >= 0) b.display->SetNativePasses(b.nativePasses != 0);
            if (b.keyedMutex >= 0) b.display->SetKeyedMutexMode(b.keyedMutex);
        }
    }

    bool InstallFactory(FatalFn onFatal)
    {
        Backend& b = B();
        b.onFatal  = onFatal;
        const auto* graphics = b.graphics.Get();
        if (!graphics)
        {
            wxl::Log::Error("gx switch: no wxl.graphics.device v2 service in this core");
            return false;
        }
        if (!g_drawEnd.Attach("CGxDeviceD3d::Draw (gx switch, innermost)", kD3dDraw, &DrawEnd, kInnermost))
        {
            wxl::Log::Error("gx switch: CGxDeviceD3d::Draw 0x{:08X} could not be detoured", kD3dDraw);
            return false;
        }
        if (!graphics->RegisterFactory(&DeviceFactory, "wxl-vulkan"))
        {
            wxl::Log::Error("gx switch: wxl.graphics.device refused the factory");
            return false;
        }
        b.factory = true;
        wxl::Log::Info("gx switch: on (Render.VulkanBackend): the client's device is made without D3D9 and the host renders it");
        return true;
    }

    void Shutdown()
    {
        Backend& b = B();
        StopDisplay();
        if (b.factory)
            if (const auto* graphics = b.graphics.Get()) graphics->UnregisterFactory(&DeviceFactory);
        b.factory = false;
    }
}
