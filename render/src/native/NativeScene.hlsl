// The engine's own programs of the scene's information (wxl.gxnative version 3): the world's linear depth and
// its Hi-Z, made once a frame when a native pass asks for them (replay/NativeScene.cpp). Utilities embedded in the DLL
// like the copies; they run over the full-screen triangle of NativeFullscreen.hlsl.
//
// PsLinearDepth (R32F target, the window's size): the window's depth (push.depth, point) turned into the view depth in
// yards, as the world was drawn: raw d under the world's viewport zMin..zMax (0..0.94 in the stock client),
// view_z = projA / ((d - zMin) / (zMax - zMin) - projB), computed as a / (d - c) with a = projA (zMax - zMin) and
// c = zMin + projB (zMax - zMin) worked out in double on the CPU (one subtraction of two close numbers instead of two). A
// depth at zMax or past it (the sky 0.999..1, the far horizon 0.998..0.999: no world) is RENDER_NATIVE_SKY_DEPTH.
// Parameters: float4 (a, c, zMax, 0).
//
// CsHiz (8 x 8 threads, a level of the Hi-Z a dispatch): min and max of the source's texels under the target's texel:
// 2x..2x+1, 2y..2y+1, and up to the source's last row or column for the target's last (each level after the first is
// halved and rounded down: an odd source's last texel falls to the target's last). Every texel of the source is under
// exactly one of the level. The Hi-Z is a buffer (push.buffers[0], float2 a texel, the levels one after the other); the
// source is the linear depth (push.inputs[0], R32F: its value both min and max) or the level before in the buffer.
// Parameters: uint4 (source width, height, target width, height), uint4 (source's first texel, target's, first, 0).

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];

float4 Params() { return vk::RawBufferLoad<float4>(g_push.params, 16); }

float PsLinearDepth(float4 position : SV_Position) : SV_Target {
    Texture2D depth = g_textures[NonUniformResourceIndex(g_push.depth & 0xFFFFu)];
    const float raw = depth.Load(int3(int2(position.xy), 0)).r;
    const float4 p = Params();
    if (raw >= p.z) {
        return RENDER_NATIVE_SKY_DEPTH;
    }
    const float z = p.x / (raw - p.y);
    return z > 0.0 ? z : RENDER_NATIVE_SKY_DEPTH;
}

[numthreads(8, 8, 1)]
void CsHiz(uint3 id : SV_DispatchThreadID) {
    const uint4 a = vk::RawBufferLoad<uint4>(g_push.params, 16);
    const uint4 b = vk::RawBufferLoad<uint4>(g_push.params + 16, 16);
    if (id.x >= a.z || id.y >= a.w || g_push.buffers[0] == 0) {
        return;
    }
    const uint2 lo2 = id.xy * 2u;
    const uint2 hi2 = uint2(id.x == a.z - 1u ? a.x - 1u : min(lo2.x + 1u, a.x - 1u), id.y == a.w - 1u ? a.y - 1u : min(lo2.y + 1u, a.y - 1u));
    float lo = 3.0e38, hi = -3.0e38;
    if (b.z != 0) {
        Texture2D source = g_textures[NonUniformResourceIndex(g_push.inputs[0] & 0xFFFFu)];
        for (uint y = lo2.y; y <= hi2.y; ++y) {
            for (uint x = lo2.x; x <= hi2.x; ++x) {
                const float v = source.Load(int3(int(x), int(y), 0)).r;
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
    } else {
        for (uint y = lo2.y; y <= hi2.y; ++y) {
            for (uint x = lo2.x; x <= hi2.x; ++x) {
                const float2 v = vk::RawBufferLoad<float2>(g_push.buffers[0] + 8u * (b.x + y * a.x + x), 8);
                lo = min(lo, v.x);
                hi = max(hi, v.y);
            }
        }
    }
    vk::RawBufferStore<float2>(g_push.buffers[0] + 8u * (b.y + id.y * a.z + id.x), float2(lo, hi), 8);
}
