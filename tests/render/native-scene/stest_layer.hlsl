// A test program of another extension (wxl-shared-test) at wxl.fog v3's BEFORE_APPLY hook: its volume 2 (input 0,
// by address: width x height x 2, RGBA16F) filled as a near layer: z 0 the parameters' first float4 (light gathered r, g,
// b, share left), z 1 (the second float4's x: the texel's view depth, y: the view depth its light comes from), laid by
// wxl-modern-adt's vfog_apply in the froxels. Parameters: float4 light, float4 depths, uint4 (width, height, 0, 0).

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;

[numthreads(8, 8, 1)]
void CsMain(uint3 id : SV_DispatchThreadID) {
    if (g_push.buffers[0] == 0 || g_push.paramBytes < 48) {
        return;
    }
    const float4 light = vk::RawBufferLoad<float4>(g_push.params, 16);
    const float4 depths = vk::RawBufferLoad<float4>(g_push.params + 16, 16);
    const uint4 size = vk::RawBufferLoad<uint4>(g_push.params + 32, 16);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    const float4 v[2] = { light, float4(depths.xy, 0.0, 0.0) };
    for (uint z = 0; z < 2u; ++z) {
        const uint64_t at = g_push.buffers[0] + 8u * (id.x + size.x * (id.y + size.y * z));
        vk::RawBufferStore<uint2>(at, uint2(f32tof16(v[z].x) | (f32tof16(v[z].y) << 16), f32tof16(v[z].z) | (f32tof16(v[z].w) << 16)), 8);
    }
}
