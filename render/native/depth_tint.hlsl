// A test program of the native passes: the scene turned towards a colour by the world's depth, to see that
// the pass reads the depth the world was drawn with (Render.SwitchNativePassTest 2: the far world and the sky take the
// colour, the near world keeps its own). Not a fog: the depth is not made linear by the world's projection, only by
// k = 1 / (1 - depth) (inferred, not confirmed against the client: the distance in near planes when the far plane
// is much farther than the near one).
// See NativeDepthTintParams in wxl/vulkan/render/native/NativeInterface.h.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

float4 Sample(uint slot, float2 uv) {
    Texture2D texture = g_textures[NonUniformResourceIndex(slot & 0xFFFFu)];
    return texture.SampleLevel(g_samplers[NonUniformResourceIndex(slot >> 16)], uv, 0);
}

float4 PsMain(float4 position : SV_Position) : SV_Target {
    const float2 uv = position.xy / g_push.targetSize;
    float4 scene = g_push.scene != RENDER_NATIVE_NO_SLOT ? Sample(g_push.scene, uv) : float4(0.0, 0.0, 0.0, 1.0);
    if (g_push.depth == RENDER_NATIVE_NO_SLOT || g_push.params == 0 || g_push.paramBytes < 32) {
        return scene;
    }

    const float4 color = vk::RawBufferLoad<float4>(g_push.params, 16);
    const float4 shape = vk::RawBufferLoad<float4>(g_push.params + 16, 16);
    const float depth = Sample(g_push.depth, uv).r;
    float fog = 1.0;
    if (depth < 1.0) {
        fog = 1.0 - exp(-shape.x / (1.0 - depth));
    }
    return float4(lerp(scene.rgb, color.rgb, fog * color.a), scene.a);
}
