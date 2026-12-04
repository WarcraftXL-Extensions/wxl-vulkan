// Whether a D3D11 device can share images with the engine. Some D3D11 layers make no NT handle for a shared image,
// or expose IDXGIKeyedMutex without implementing it, or do not expose it at all; the tests that need either are
// skipped there.
#pragma once

#include <d3d11.h>
#include <dxgi1_2.h>

namespace wxl::host::test
{
    /// A 4 x 4 image with these misc flags, or nullptr.
    inline ID3D11Texture2D* ProbeTexture(ID3D11Device* device, UINT miscFlags)
    {
        D3D11_TEXTURE2D_DESC td{};
        td.Width            = 4;
        td.Height           = 4;
        td.MipLevels        = 1;
        td.ArraySize        = 1;
        td.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        td.MiscFlags        = miscFlags;
        ID3D11Texture2D* texture = nullptr;
        return SUCCEEDED(device->CreateTexture2D(&td, nullptr, &texture)) ? texture : nullptr;
    }

    /// Takes key 0 of a fresh keyed mutex, gives it back as key 1, then asks for key 0 again without waiting:
    /// a working keyed mutex answers WAIT_TIMEOUT. Returns nullptr when it does, otherwise what is missing.
    inline const char* KeyedMutexGap(ID3D11Device* device)
    {
        ID3D11Texture2D* texture = ProbeTexture(device, D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX);
        if (!texture) return "no texture with a keyed mutex";
        IDXGIKeyedMutex* mutex = nullptr;
        const char*      gap   = nullptr;
        if (FAILED(texture->QueryInterface(__uuidof(IDXGIKeyedMutex), reinterpret_cast<void**>(&mutex))))
            gap = "no IDXGIKeyedMutex interface";
        else if (mutex->AcquireSync(0, 0) != S_OK || FAILED(mutex->ReleaseSync(1)))
            gap = "AcquireSync or ReleaseSync failed";
        else if (mutex->AcquireSync(0, 0) != static_cast<HRESULT>(WAIT_TIMEOUT))
            gap = "AcquireSync ignores the key";
        if (mutex) mutex->Release();
        texture->Release();
        return gap;
    }

    /// Makes an NT handle for a plain shared image, as the switch's display does. Returns nullptr when it can,
    /// otherwise what is missing.
    inline const char* SharedHandleGap(ID3D11Device* device)
    {
        ID3D11Texture2D* texture = ProbeTexture(device, D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED);
        if (!texture) return "no shared texture with an NT handle";
        IDXGIResource1* resource = nullptr;
        const char*     gap      = nullptr;
        HANDLE          nt       = nullptr;
        if (FAILED(texture->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&resource))))
            gap = "no IDXGIResource1 interface";
        else if (FAILED(resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt)))
            gap = "CreateSharedHandle failed";
        if (nt) CloseHandle(nt);
        if (resource) resource->Release();
        texture->Release();
        return gap;
    }

    /// One of the probes above on a device of the default adapter.
    inline const char* DefaultDeviceGap(const char* (*probe)(ID3D11Device*))
    {
        ID3D11Device* device = nullptr;
        if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device,
                                     nullptr, nullptr)))
            return "no D3D11 device";
        const char* gap = probe(device);
        device->Release();
        return gap;
    }
}
