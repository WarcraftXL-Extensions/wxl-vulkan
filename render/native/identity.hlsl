// The trivial native program: the scene's colour, unchanged (times the tint when the pass sends one).
// It exists to prove the chain: a file of Extensions\wxl-host\shaders found by its name
// ("wxl-host/identity"), reloaded when that file changes; also the test pass of
// Render.SwitchNativePassTest 1 (a tint over the world). See wxl/vulkan/render/native/NativeInterface.h.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

float4 PsMain(float4 position : SV_Position) : SV_Target {
    if (g_push.scene == RENDER_NATIVE_NO_SLOT) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    const float2 uv = position.xy / g_push.targetSize;
    Texture2D scene = g_textures[NonUniformResourceIndex(g_push.scene & 0xFFFFu)];
    float4 color = scene.SampleLevel(g_samplers[NonUniformResourceIndex(g_push.scene >> 16)], uv, 0);

    if (g_push.params != 0 && g_push.paramBytes >= 16) {
        color *= vk::RawBufferLoad<float4>(g_push.params, 16);
    }

    return color;
}
