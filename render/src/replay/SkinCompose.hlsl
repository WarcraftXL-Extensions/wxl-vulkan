// Single-pass GPU compositor for retail HD character skin sheets (2048x1024):
// runs over kNativeFullscreenVs into mip 0 of the target B8G8R8A8_UNORM sheet, sampling cached BC1/BC2/BC3 or
// BGRA8 BLP layers through the bindless set with hardware decompression and bilinear filtering.

#include "wxl/vulkan/render/replay/SkinComposeInterface.h"

[[vk::push_constant]] SkinComposePush g_push;
[[vk::binding(0, 0)]] Texture2D       g_textures[];
[[vk::binding(1, 0)]] SamplerState    g_samplers[];

float3 BlendOverlay(float3 base, float3 layer) {
    float3 lo = saturate(2.0 * base * layer);
    float3 hi = 1.0 - saturate(2.0 * (1.0 - base) * (1.0 - layer));
    return select(base < 0.5, lo, hi);
}

float3 BlendHardLight(float3 base, float3 layer) {
    float3 lo = saturate(2.0 * base * layer);
    float3 hi = 1.0 - saturate(2.0 * (1.0 - base) * (1.0 - layer));
    return select(layer < 0.5, lo, hi);
}

float4 BlendRecipe(float4 d, float4 s, uint blend) {
    const float sa = s.a;
    if (blend == 0u) {
        return s; // Copy
    }
    if (blend == 1u) {
        return lerp(d, s, sa); // Alpha
    }
    if (blend == 2u) {
        return float4(lerp(d.rgb, s.rgb, sa), saturate(sa + d.a * (1.0 - sa))); // AlphaAdd
    }
    if (blend == 3u) {
        const float fa = d.a * sa;
        return float4(lerp(d.rgb, d.rgb * s.rgb, fa), lerp(d.a, fa, fa)); // Multiply
    }
    if (blend == 4u) {
        return float4(lerp(d.rgb, BlendOverlay(d.rgb, s.rgb), sa), lerp(d.a, sa, sa)); // Overlay
    }
    if (blend == 5u) {
        const float3 sc = 1.0 - (1.0 - d.rgb) * (1.0 - s.rgb);
        return float4(lerp(d.rgb, sc, sa), lerp(d.a, sa, sa)); // Screen
    }
    if (blend == 6u) {
        return float4(lerp(d.rgb, BlendHardLight(d.rgb, s.rgb), sa), lerp(d.a, sa, sa)); // HardLight
    }
    return s;
}

float4 PsSkinCompose(float4 position : SV_Position) : SV_Target {
    float4 dst = float4(0.0, 0.0, 0.0, 1.0);
    if (g_push.layersAddress == 0) {
        return dst;
    }

    const float2 p = position.xy;
    for (uint i = 0; i < g_push.layerCount; ++i) {
        const uint64_t addr = g_push.layersAddress + uint64_t(i) * 32u;
        const uint4    rect = vk::RawBufferLoad<uint4>(addr, 16);
        const float2   origin = float2(rect.xy);
        const float2   extent = float2(rect.zw);
        if (p.x < origin.x || p.x >= origin.x + extent.x || p.y < origin.y || p.y >= origin.y + extent.y) {
            continue;
        }

        const uint4 meta        = vk::RawBufferLoad<uint4>(addr + 16u, 16);
        const uint  texSlot     = meta.x;
        const uint  samplerSlot = meta.y;
        const uint  flags       = meta.z;
        const uint  kind        = flags & RENDER_SKIN_FLAG_KIND_MASK;
        const uint  blend       = (flags >> RENDER_SKIN_FLAG_BLEND_SHIFT) & RENDER_SKIN_FLAG_BLEND_MASK;
        const bool  forceOpaque = (flags & RENDER_SKIN_FLAG_FORCE_OPAQUE) != 0u;
        const float lod         = float((flags >> RENDER_SKIN_FLAG_MIP_SHIFT) & RENDER_SKIN_FLAG_MIP_MASK);

        const float2 uv = (p - origin) / extent;
        float4 s = g_textures[NonUniformResourceIndex(texSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(samplerSlot)], uv, lod);
        if (forceOpaque) {
            s.a = 1.0;
        }

        if (kind == 0u) {
            dst = BlendRecipe(dst, s, blend);
        } else {
            // Armour layer (CCharacterComponent PasteToSection): opaque replaces RGB and keeps alpha 1.0;
            // alpha-bearing blends RGB by source alpha and keeps destination alpha 1.0.
            dst = forceOpaque ? float4(s.rgb, 1.0) : float4(lerp(dst.rgb, s.rgb, s.a), 1.0);
        }
    }
    return dst;
}
