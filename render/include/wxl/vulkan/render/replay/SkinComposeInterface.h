// Shared C++ / HLSL interface for the 64-bit GPU character skin-sheet compositor (PsSkinCompose).
// Read by both SkinSheetHost.cpp (C++) and SkinCompose.hlsl (HLSL SM 6.6).

#ifndef WXL_VULKAN_RENDER_REPLAY_SKINCOMPOSEINTERFACE_H
#define WXL_VULKAN_RENDER_REPLAY_SKINCOMPOSEINTERFACE_H

#include "wxl/vulkan/render/legacy/Shared.h"

#define RENDER_SKIN_MAX_LAYERS 128u

// SkinComposeLayer::flags bit layout:
//   bits  0..1 : kind (0 = recipe layer, 1 = armour layer)
//   bits  2..5 : blend mode (0=Copy, 1=Alpha, 2=AlphaAdd, 3=Multiply, 4=Overlay, 5=Screen, 6=HardLight)
//   bit   6    : forceOpaque (1 when BLP alphaBits == 0)
//   bits  8..15: mip level to sample from the cached layer texture
#define RENDER_SKIN_FLAG_KIND_MASK     0x3u
#define RENDER_SKIN_FLAG_BLEND_SHIFT   2u
#define RENDER_SKIN_FLAG_BLEND_MASK    0xFu
#define RENDER_SKIN_FLAG_FORCE_OPAQUE  0x40u
#define RENDER_SKIN_FLAG_MIP_SHIFT     8u
#define RENDER_SKIN_FLAG_MIP_MASK      0xFFu

RENDER_SHADER_BEGIN

struct SkinComposePush {
    uint64 layersAddress;  // device address of SkinComposeLayer[layerCount] in the frame's constants ring
    uint   layerCount;     // number of layers to composite in paint order
    uint   width;          // target sheet width in pixels
    uint   height;         // target sheet height in pixels
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

struct SkinComposeLayer {
    uint4 rect;         // x, y, width, height in target sheet pixels
    uint  texSlot;      // bindless Texture2D slot
    uint  samplerSlot;  // bindless SamplerState slot (linear clamp or point clamp)
    uint  flags;        // kind | (blend << 2) | (forceOpaque << 6) | (mip << 8)
    uint  pad;
};

RENDER_SHADER_END

#ifdef __cplusplus
#include <cstddef>
static_assert(sizeof(wxl::vulkan::render::shaders::SkinComposePush) == 32);
static_assert(sizeof(wxl::vulkan::render::shaders::SkinComposeLayer) == 32);
#endif

#endif
