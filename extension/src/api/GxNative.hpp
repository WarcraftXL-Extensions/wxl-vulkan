// SPDX-License-Identifier: GPL-3.0-or-later
// The C++ side of wxl.gxnative: a small class over the table, and the traits that make Service<GxNative> work. A
// consumer keeps a copy of this header beside GxNativeApi.h.
//
//     Service<GxNative> native;
//     void OnWorldRenderEnd(void* device) override
//     {
//         if (native && native->Available())
//         {
//             WXL_GxNativePass pass = GxNative::Make("wxl-modern-adt/grade", &params, sizeof params);
//             pass.flags = WXL_GXNATIVE_READS_SCENE;
//             native->Pass(pass);  // runs after the world, before the interface
//         }
//         else { /* the Direct3D 9 way */ }
//     }

#pragma once

#include "api/GxNativeApi.h"

#include <wxl/Service.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

class GxNative
{
public:
    GxNative() = default;
    explicit GxNative(const WXL_GxNativeApi* api) : m_api(api) {}

    /// True when a pass can run in this session (the renderer draws the GX stream itself and the passes are on).
    bool Available() const { return m_api->Available() != 0; }

    /// The renderer's table version: 2 and more run compute passes and keep volumes (WXL_GXNATIVE_COMPUTE,
    /// WXL_GXNATIVE_INPUT_VOLUME).
    uint32_t ApiVersion() const { return m_api->apiVersion; }

    /// A pass of @p name with its parameter block, the other members zero (the back buffer, no input, no flag).
    static WXL_GxNativePass Make(const char* name, const void* params = nullptr, uint32_t paramBytes = 0)
    {
        WXL_GxNativePass pass;
        std::memset(&pass, 0, sizeof pass);
        pass.structSize = sizeof pass;
        pass.name       = name;
        pass.params     = params;
        pass.paramBytes = paramBytes;
        return pass;
    }

    /// WXL_GXNATIVE_OK, or why the pass was not written (LastError() then says more).
    uint32_t    Pass(const WXL_GxNativePass& pass) const { return m_api->Pass(&pass); }
    const char* LastError() const { return m_api->LastError(); }

    /// The state of the current frame.
    WXL_GxNativeFrame Frame() const
    {
        WXL_GxNativeFrame frame;
        std::memset(&frame, 0, sizeof frame);
        frame.structSize = sizeof frame;
        m_api->GetFrame(&frame);
        return frame;
    }

    /// Version 3: the world's frame block (zeros with an older renderer: check ApiVersion() >= 3).
    WXL_GxNativeScene Scene() const
    {
        WXL_GxNativeScene scene;
        std::memset(&scene, 0, sizeof scene);
        scene.structSize = sizeof scene;
        if (m_api->apiVersion >= 3 && m_api->structSize >= offsetof(WXL_GxNativeApi, GetScene) + sizeof(void*)) m_api->GetScene(&scene);
        return scene;
    }

    /// Version 4: uploads the shared per-frame point/spot lights for native passes (WXL_GXNATIVE_UNAVAILABLE if apiVersion < 4).
    uint32_t SetSceneLights(const WXL_GxNativeLight* lights, uint32_t count) const
    {
        if (m_api->apiVersion >= 4 && m_api->structSize >= offsetof(WXL_GxNativeApi, SetSceneLights) + sizeof(void*) && m_api->SetSceneLights)
            return m_api->SetSceneLights(lights, count);
        return WXL_GXNATIVE_UNAVAILABLE;
    }

    /// Version 3: an input of kind FILE (@p path in the client's data) or SHARED_VOLUME (@p name "<extension>:<number>").
    static WXL_GxNativeInput File(const char* path, uint32_t sampler = WXL_GXNATIVE_SAMPLER_LINEAR_CLAMP)
    {
        return WXL_GxNativeInput{ WXL_GXNATIVE_INPUT_FILE, sampler, path, 0u };
    }
    static WXL_GxNativeInput SharedVolume(const char* name, uint32_t sampler, uint32_t expectedSize = 0)
    {
        return WXL_GxNativeInput{ WXL_GXNATIVE_INPUT_SHARED_VOLUME, sampler, name, expectedSize };
    }

private:
    const WXL_GxNativeApi* m_api = nullptr;
};

template <>
struct wxl::ServiceTraits<GxNative>
{
    using Table                           = WXL_GxNativeApi;
    static constexpr const char* kName    = WXL_GXNATIVE_API_NAME;
    static constexpr uint32_t    kVersion = WXL_GXNATIVE_API_MIN_VERSION;  // a version 1 table serves too: ApiVersion() says more
};
