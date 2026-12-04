// A test program of another extension (wxl-shared-test) at wxl.fog v3's BEFORE_INTEGRATE hook: its volume 1
// (input 0, by address: the froxels' size, RGBA16F) filled with the parameters' float4 (light scattered per yard r, g, b,
// extinction per yard), which wxl-modern-adt's vfog_integrate_media adds to the fog's own media. Parameters: float4 media,
// uint4 (fx, fy, fz, 0).

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;

[numthreads(8, 8, 1)]
void CsMain(uint3 id : SV_DispatchThreadID) {
    if (g_push.buffers[0] == 0 || g_push.paramBytes < 32) {
        return;
    }
    const float4 m = vk::RawBufferLoad<float4>(g_push.params, 16);
    const uint4 size = vk::RawBufferLoad<uint4>(g_push.params + 16, 16);
    if (id.x >= size.x || id.y >= size.y || id.z >= size.z) {
        return;
    }
    const uint64_t at = g_push.buffers[0] + 8u * (id.x + size.x * (id.y + size.y * id.z));
    vk::RawBufferStore<uint2>(at, uint2(f32tof16(m.x) | (f32tof16(m.y) << 16), f32tof16(m.z) | (f32tof16(m.w) << 16)), 8);
}
