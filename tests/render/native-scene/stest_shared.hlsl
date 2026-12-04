// A test program of another extension (wxl-shared-test): input 0 is wxl-host's volume 1 (RGBA16F
// 8 x 8 x 4, written by vtest_fill) named "wxl-host:1", by address: each texel's red plus 1, in place. The test
// reads the volume back through its owner and finds red = x / 8 + 1.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;

[numthreads(4, 4, 1)]
void CsMain(uint3 id : SV_DispatchThreadID) {
    if (g_push.buffers[0] == 0 || id.x >= 8 || id.y >= 8 || id.z >= 4) {
        return;
    }
    const uint64_t at = g_push.buffers[0] + 8u * (id.x + 8u * (id.y + 8u * id.z));
    const uint2 p = vk::RawBufferLoad<uint2>(at, 8);
    const float red = f16tof32(p.x & 0xFFFFu) + 1.0;
    vk::RawBufferStore<uint2>(at, uint2(f32tof16(red) | (p.x & 0xFFFF0000u), p.y), 8);
}
