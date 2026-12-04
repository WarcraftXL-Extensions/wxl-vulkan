// The slots of the client's CGxDevice vtable (84 entries, client build 12340) where the device without D3D9 lays a
// function of its own (GxDeviceVk.cpp, BuildVtable); every other slot keeps the base device's function, as the core's
// wxl.graphics.device service gives it. Without the SDK: the x86 tests read it alone (tests/extension/VTableTest.cpp).
//
// Two sources besides the base device's:
//   Engine     a function of this extension (draws, buffers, textures, shaders, present... into the stream);
//   ClientD3d  a function of the client's own CGxDeviceD3d that needs no D3D9 device (window size, projection).

#pragma once

#include <cstddef>
#include <cstdint>

namespace wxl::vulkan::extension::gx::vkdevice::slots
{
    inline constexpr uint32_t kCount = 84;

    /// The laid slots by the names of the client's CGxDevice methods.
    enum Index : uint32_t
    {
        kITexMarkAsUpdated       = 0,
        kIRsSendToHw             = 1,
        kScalarDeletingDtor      = 8,
        kDeviceCreateOnWindow    = 9,
        kDeviceCreate            = 10,
        kDeviceDestroy           = 11,
        kDeviceEvictResources    = 12,
        kDeviceSetFormat         = 13,
        kDeviceSetBaseMipLevel   = 14,
        kDeviceSetGammaRamp      = 15,
        kDeviceSetGammaLevel     = 16,
        kDeviceWindow            = 17,
        kDeviceReadPixels        = 20,
        kDeviceReadDepths        = 21,
        kDeviceWM                = 22,
        kDeviceSetRenderTarget   = 23,
        kCaptureDepthStencil     = 24,
        kBindDepthStencil        = 25,
        kDeviceResolveDepth      = 26,
        kDeviceCopyTex           = 27,
        kCapsWindowSize          = 35,
        kCapsWindowSizeInScreen  = 36,
        kScenePresent            = 38,
        kSceneClear              = 39,
        kXformSetProjection      = 40,
        kDraw                    = 42,
        kPoolSizeSet             = 52,
        kPoolDestroy             = 53,
        kBufLock                 = 54,
        kBufUnlock               = 55,
        kBufData                 = 56,
        kTexDestroy              = 58,
        kTexCopy                 = 59,
        kTexStretch              = 60,
        kQueryBegin              = 64,
        kQueryEnd                = 65,
        kQueryGetParam           = 66,
        kQueryGetData            = 67,
        kShaderCreate            = 68,
        kShaderDestroy           = 69,
        kShaderConstantsSet      = 70,
        kIShaderReload           = 71,
        kIShaderCreate           = 72,
        kCursorSetVisible        = 73,
        kStereoSetConvergence    = 76,
        kStereoGetConvergence    = 77,
        kStereoSetSeparation     = 78,
        kStereoGetSeparation     = 79,
        kStereoEnabled           = 80,
    };

    enum class Source : uint8_t
    {
        Base,
        Engine,
        ClientD3d,
    };

    struct Laid
    {
        uint32_t index;
        Source   source;
    };

    /// Every laid slot once, in ascending order.
    inline constexpr Laid kLaid[] = {
        { kITexMarkAsUpdated, Source::Engine },      { kIRsSendToHw, Source::Engine },
        { kScalarDeletingDtor, Source::Engine },     { kDeviceCreateOnWindow, Source::Engine },
        { kDeviceCreate, Source::Engine },           { kDeviceDestroy, Source::Engine },
        { kDeviceEvictResources, Source::Engine },   { kDeviceSetFormat, Source::Engine },
        { kDeviceSetBaseMipLevel, Source::Engine },  { kDeviceSetGammaRamp, Source::Engine },
        { kDeviceSetGammaLevel, Source::Engine },    { kDeviceWindow, Source::Engine },
        { kDeviceReadPixels, Source::Engine },       { kDeviceReadDepths, Source::Engine },
        { kDeviceWM, Source::Engine },               { kDeviceSetRenderTarget, Source::Engine },
        { kCaptureDepthStencil, Source::Engine },    { kBindDepthStencil, Source::Engine },
        { kDeviceResolveDepth, Source::Engine },     { kDeviceCopyTex, Source::Engine },
        { kCapsWindowSize, Source::ClientD3d },      { kCapsWindowSizeInScreen, Source::ClientD3d },
        { kScenePresent, Source::Engine },           { kSceneClear, Source::Engine },
        { kXformSetProjection, Source::ClientD3d },  { kDraw, Source::Engine },
        { kPoolSizeSet, Source::Engine },            { kPoolDestroy, Source::Engine },
        { kBufLock, Source::Engine },                { kBufUnlock, Source::Engine },
        { kBufData, Source::Engine },                { kTexDestroy, Source::Engine },
        { kTexCopy, Source::Engine },                { kTexStretch, Source::Engine },
        { kQueryBegin, Source::Engine },             { kQueryEnd, Source::Engine },
        { kQueryGetParam, Source::Engine },          { kQueryGetData, Source::Engine },
        { kShaderCreate, Source::Engine },           { kShaderDestroy, Source::Engine },
        { kShaderConstantsSet, Source::Engine },     { kIShaderReload, Source::Engine },
        { kIShaderCreate, Source::Engine },          { kCursorSetVisible, Source::Engine },
        { kStereoSetConvergence, Source::Engine },   { kStereoGetConvergence, Source::Engine },
        { kStereoSetSeparation, Source::Engine },    { kStereoGetSeparation, Source::Engine },
        { kStereoEnabled, Source::Engine },
    };

    constexpr Source SourceOf(uint32_t index)
    {
        for (const Laid& laid : kLaid)
            if (laid.index == index) return laid.source;
        return Source::Base;
    }

    /// One function laid at a slot.
    struct Fill
    {
        uint32_t    index;
        const void* function;
    };

    /// Copies the base device's @p base (kCount entries) into @p table, then lays each of @p fills inside the table at its
    /// slot. True when the fills are exactly kLaid's slots, each once; a fill out of the table is skipped.
    inline bool Lay(const void** table, const void* const* base, const Fill* fills, size_t count)
    {
        for (uint32_t i = 0; i < kCount; ++i) table[i] = base[i];
        bool seen[kCount] = {};
        bool exact        = count == sizeof(kLaid) / sizeof(kLaid[0]);
        for (size_t i = 0; i < count; ++i)
        {
            const uint32_t index = fills[i].index;
            if (index >= kCount)
            {
                exact = false;
                continue;
            }
            exact       = exact && !seen[index] && SourceOf(index) != Source::Base;
            seen[index] = true;
            table[index] = fills[i].function;
        }
        return exact;
    }
}
