// A test program of the native passes: volume 1 sampled as a 3D image (input 0, point clamp) and volume 2 as
// a 2D one (input 1), both copied from their memory before the pass. The 64 x 64 target in cells of 8 pixels: cell
// (x, y) = (volume 1 at (x, y, 1): red x / 8, green y / 8; blue volume 2 at (x, y) / 3; alpha 1).

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];
[[vk::binding(0, 0)]] Texture3D g_volumes[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

float4 PsMain(float4 position : SV_Position) : SV_Target {
    if (g_push.inputs[0] == RENDER_NATIVE_NO_SLOT || g_push.inputs[1] == RENDER_NATIVE_NO_SLOT) {
        return float4(1.0, 0.0, 1.0, 1.0);
    }
    const float2 cell = (floor(position.xy / 8.0) + 0.5) / 8.0;
    Texture3D volume = g_volumes[NonUniformResourceIndex(g_push.inputs[0] & 0xFFFFu)];
    Texture2D sums = g_textures[NonUniformResourceIndex(g_push.inputs[1] & 0xFFFFu)];
    const float4 a = volume.SampleLevel(g_samplers[NonUniformResourceIndex(g_push.inputs[0] >> 16)], float3(cell, 1.5 / 4.0), 0);
    const float b = sums.SampleLevel(g_samplers[NonUniformResourceIndex(g_push.inputs[1] >> 16)], cell, 0).r;
    return float4(a.r, a.g, b / 3.0, 1.0);
}
