// The GX constants the replay reads from the stream: buffer masks, EGxTexFormat and the indices of EGxRenderState
// (Types.h and CGxDeviceD3d.cpp of the client). Used by the live switch session and by wxl-vulkan-gx-replay alike.

#pragma once

#include <cstdint>

namespace wxl::vulkan::render::replay {

    // GX constants (Types.h / CGxDeviceD3d.cpp)
    namespace gxconst {
        constexpr uint32_t kBufferColor = 0x1u;
        constexpr uint32_t kBufferDepth = 0x2u;

        // EGxTexFormat 0..12
        constexpr uint32_t kTexUnknown  = 0;
        constexpr uint32_t kTexAbgr8888 = 1;
        constexpr uint32_t kTexArgb8888 = 2;
        constexpr uint32_t kTexArgb4444 = 3;
        constexpr uint32_t kTexArgb1555 = 4;
        constexpr uint32_t kTexRgb565   = 5;
        constexpr uint32_t kTexDxt1     = 6;
        constexpr uint32_t kTexDxt3     = 7;
        constexpr uint32_t kTexDxt5     = 8;
        constexpr uint32_t kTexUv88     = 9;
        constexpr uint32_t kTexGr1616F  = 10;
        constexpr uint32_t kTexR32F     = 11;
        constexpr uint32_t kTexD24X8    = 12;

        // EGxRenderState indices utiles
        constexpr uint32_t kRsPolygonOffset   = 0;
        constexpr uint32_t kRsMatDiffuse      = 1;
        constexpr uint32_t kRsMatEmissive     = 2;
        constexpr uint32_t kRsMatSpecular     = 3;
        constexpr uint32_t kRsMatSpecularExp  = 4;
        constexpr uint32_t kRsNormalizeNorms  = 5;
        constexpr uint32_t kRsBlendingMode    = 6;
        constexpr uint32_t kRsAlphaRef        = 7;
        constexpr uint32_t kRsFogStart        = 8;
        constexpr uint32_t kRsFogEnd          = 9;
        constexpr uint32_t kRsFogColor        = 10;
        constexpr uint32_t kRsLighting        = 11;
        constexpr uint32_t kRsFog             = 12;
        constexpr uint32_t kRsDepthTest       = 13;
        constexpr uint32_t kRsDepthFunc       = 14;
        constexpr uint32_t kRsDepthWrite      = 15;
        constexpr uint32_t kRsColorWrite      = 16;
        constexpr uint32_t kRsCulling         = 17;
        constexpr uint32_t kRsClipPlaneMask   = 18;
        constexpr uint32_t kRsMultisample     = 19;
        constexpr uint32_t kRsScissorTest     = 20;
        constexpr uint32_t kRsTexture0        = 21;
        constexpr uint32_t kRsColorOp0        = 37;
        constexpr uint32_t kRsAlphaOp0        = 45;
        constexpr uint32_t kRsTexGen0         = 53;
        constexpr uint32_t kRsTextureShader0  = 61;
        constexpr uint32_t kRsTextureCoord0   = 69;
        constexpr uint32_t kRsVertexShader    = 77;
        constexpr uint32_t kRsPixelShader     = 78;
        constexpr uint32_t kRsPointScale      = 79;
        constexpr uint32_t kRsPointAtten      = 80;
        constexpr uint32_t kRsPointMin        = 81;
        constexpr uint32_t kRsPointMax        = 82;
        constexpr uint32_t kRsPointSprite     = 83;
        constexpr uint32_t kRsBlendFactor     = 84;
        constexpr uint32_t kRsColorMaterial   = 85;
    } // namespace gxconst

} // namespace wxl::vulkan::render::replay
