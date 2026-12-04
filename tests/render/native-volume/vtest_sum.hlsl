// A test program of the native compute passes: volume 2 (input 0, by address, R32F 8 x 8, a 2D image) =
// the sum over z of volume 1's blue (input 1, by address: 0 + 0.25 + 0.5 + 0.75 = 1.5) plus its alpha at z 0 (the
// frames so far over 4). The second pass of a frame reads what the first wrote: the barrier between them.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;

float4 Unpack(uint2 p) { return float4(f16tof32(p.x & 0xFFFFu), f16tof32(p.x >> 16), f16tof32(p.y & 0xFFFFu), f16tof32(p.y >> 16)); }

[numthreads(8, 8, 1)]
void CsMain(uint3 id : SV_DispatchThreadID) {
    if (g_push.buffers[0] == 0 || g_push.buffers[1] == 0) {
        return;
    }
    float sum = 0.0;
    for (uint z = 0; z < 4; ++z) {
        sum += Unpack(vk::RawBufferLoad<uint2>(g_push.buffers[1] + 8u * (id.x + 8u * (id.y + 8u * z)), 8)).z;
    }
    sum += Unpack(vk::RawBufferLoad<uint2>(g_push.buffers[1] + 8u * (id.x + 8u * id.y), 8)).w;
    vk::RawBufferStore<float>(g_push.buffers[0] + 4u * (id.x + 8u * id.y), sum, 4);
}
