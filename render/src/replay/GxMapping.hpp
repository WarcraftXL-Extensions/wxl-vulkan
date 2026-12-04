// What each GX state is in Vulkan: blend factors, depth compare, primitive topology, vertex attribute locations and
// formats, texture samplers. Pure tables and switches, kept inline because a draw reads most of them
// (per-draw cost). Used by the live switch session and by wxl-vulkan-gx-replay alike.

#pragma once

#include <algorithm>
#include <cstdint>

#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"

namespace wxl::vulkan::render::replay {

    inline core::BlendTarget MapBlend(uint32_t mode, uint32_t colorWriteMask) {
        core::BlendTarget b;
        b.writeMask = static_cast<VkColorComponentFlags>(colorWriteMask & 0xFu);
        if (mode < 2 || mode >= 15) {
            b.enable = false;
            return b;
        }
        // Tables s_srcBlend / s_dstBlend de CGxDeviceD3d.cpp:52-55 (0..11) + wxl-modern-m2 BlendStates.cpp (12..14).
        static constexpr VkBlendFactor kSrc[15] = {
            VK_BLEND_FACTOR_ONE,                  // 0 Opaque
            VK_BLEND_FACTOR_ONE,                  // 1 AlphaKey
            VK_BLEND_FACTOR_SRC_ALPHA,            // 2 Alpha
            VK_BLEND_FACTOR_SRC_ALPHA,            // 3 Add
            VK_BLEND_FACTOR_DST_COLOR,            // 4 Mod
            VK_BLEND_FACTOR_DST_COLOR,            // 5 Mod2x
            VK_BLEND_FACTOR_DST_COLOR,            // 6 ModAdd
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,  // 7 InvSrcAlphaAdd
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,  // 8 InvSrcAlphaOpaque
            VK_BLEND_FACTOR_SRC_ALPHA,            // 9 SrcAlphaOpaque
            VK_BLEND_FACTOR_ONE,                  // 10 NoAlphaAdd
            VK_BLEND_FACTOR_CONSTANT_ALPHA,       // 11 ConstantAlpha
            VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,  // 12 ScreenAdd (wxl-modern-m2)
            VK_BLEND_FACTOR_ONE,                  // 13 PremultipliedAlpha (wxl-modern-m2)
            VK_BLEND_FACTOR_CONSTANT_COLOR,       // 14 BlendAddFaded (wxl-modern-m2)
        };
        static constexpr VkBlendFactor kDst[15] = {
            VK_BLEND_FACTOR_ZERO,                      // 0
            VK_BLEND_FACTOR_ZERO,                      // 1
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,       // 2
            VK_BLEND_FACTOR_ONE,                       // 3
            VK_BLEND_FACTOR_ZERO,                      // 4
            VK_BLEND_FACTOR_SRC_COLOR,                 // 5
            VK_BLEND_FACTOR_ONE,                       // 6
            VK_BLEND_FACTOR_ONE,                       // 7
            VK_BLEND_FACTOR_ZERO,                      // 8
            VK_BLEND_FACTOR_ZERO,                      // 9
            VK_BLEND_FACTOR_ONE,                       // 10
            VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,  // 11
            VK_BLEND_FACTOR_ONE,                       // 12 ScreenAdd
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,       // 13 PremultipliedAlpha
            VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,       // 14 BlendAddFaded
        };
        b.enable   = true;
        b.srcColor = kSrc[mode];
        b.dstColor = kDst[mode];
        b.srcAlpha = kSrc[mode];
        b.dstAlpha = kDst[mode];
        return b;
    }

    inline VkCompareOp MapDepthCmp(uint32_t cmp) {
        switch (cmp) {
            case 0: return VK_COMPARE_OP_LESS_OR_EQUAL;
            case 1: return VK_COMPARE_OP_EQUAL;
            case 2: return VK_COMPARE_OP_GREATER_OR_EQUAL;
            case 3: return VK_COMPARE_OP_LESS;
            default: return VK_COMPARE_OP_LESS_OR_EQUAL;
        }
    }

    inline VkPrimitiveTopology MapTopology(uint32_t primType) {
        switch (primType) {
            case 0: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
            case 1: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            case 2: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            case 3: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            case 4: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; // Fan converti en liste de triangles
            default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        }
    }

    inline uint32_t MapVertexLocation(uint32_t gxAttrib) {
        switch (gxAttrib) {
            case 0: return RENDER_DX9_INPUT_POSITION;
            case 1: return RENDER_DX9_INPUT_BLENDWEIGHT;
            case 2: return RENDER_DX9_INPUT_BLENDINDICES;
            case 3: return RENDER_DX9_INPUT_NORMAL;
            case 4: return RENDER_DX9_INPUT_COLOR0;
            case 5: return RENDER_DX9_INPUT_COLOR0 + 1;
            default:
                if (gxAttrib >= 6 && gxAttrib <= 13) return RENDER_DX9_INPUT_TEXCOORD0 + (gxAttrib - 6);
                return UINT32_MAX;
        }
    }

    inline VkFormat MapAttribFormat(uint32_t type) {
        // s_gxAttribToD3dAttribType[7] (CGxDeviceD3d.cpp:76) -> DX9 fournit toujours float4 au VS.
        switch (type) {
            case 0: return VK_FORMAT_B8G8R8A8_UNORM;     // D3DCOLOR
            case 1: return VK_FORMAT_R8G8B8A8_USCALED;   // UBYTE4 -> vec4(0..255)
            case 2: return VK_FORMAT_R8G8B8A8_UNORM;     // UBYTE4N -> vec4(0..1)
            case 3: return VK_FORMAT_R32G32_SFLOAT;      // FLOAT2
            case 4: return VK_FORMAT_R32G32B32_SFLOAT;   // FLOAT3
            case 5: return VK_FORMAT_R16G16_SSCALED;     // SHORT2 -> vec2(float)
            case 6: return VK_FORMAT_R32_SFLOAT;         // FLOAT1
            default: return VK_FORMAT_UNDEFINED;
        }
    }

    inline uint32_t TexCoordComponents(uint32_t type) {
        switch (type) {
            case 6: return 1;
            case 3:
            case 5: return 2;
            case 4: return 3;
            default: return 4;
        }
    }

    inline core::SamplerKey BuildSamplerKey(uint32_t flags) {
        core::SamplerKey k;
        const uint32_t filter = flags & 0x7u;
        switch (filter) {
            case 0: // Nearest
                k.magFilter = VK_FILTER_NEAREST;
                k.minFilter = VK_FILTER_NEAREST;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                k.maxLod = 0.25f;
                break;
            case 1: // Linear
                k.magFilter = VK_FILTER_LINEAR;
                k.minFilter = VK_FILTER_LINEAR;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                k.maxLod = 0.25f;
                break;
            case 2: // NearestMipNearest
                k.magFilter = VK_FILTER_NEAREST;
                k.minFilter = VK_FILTER_NEAREST;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                break;
            case 3: // LinearMipNearest
                k.magFilter = VK_FILTER_LINEAR;
                k.minFilter = VK_FILTER_LINEAR;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                break;
            case 5: { // Anisotropic
                k.magFilter = VK_FILTER_LINEAR;
                k.minFilter = VK_FILTER_LINEAR;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
                const uint32_t aniso = (flags >> 9) & 0x1Fu;
                k.anisotropy = static_cast<uint8_t>(std::clamp(aniso ? aniso : 4u, 1u, 16u));
                break;
            }
            default: // 4 LinearMipLinear
                k.magFilter = VK_FILTER_LINEAR;
                k.minFilter = VK_FILTER_LINEAR;
                k.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
                break;
        }
        k.addressU = static_cast<uint8_t>((flags & (1u << 3)) ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        k.addressV = static_cast<uint8_t>((flags & (1u << 4)) ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        k.addressW = static_cast<uint8_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        return k;
    }

} // namespace wxl::vulkan::render::replay
