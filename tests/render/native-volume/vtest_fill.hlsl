// A test program of the native compute passes: volume 1 (input 0, by address, RGBA16F 8 x 8 x 4) read and
// written in place, texel (x, y, z) = (x / 8, y / 8, z / 4, its alpha before + 0.25): after n frames its alpha is n / 4,
// which proves the volume kept from one frame to the next. A volume made at this pass (NativePush::fresh bit 0) must hold
// zeros; one that does not writes 1 in its blue instead, which the test sees.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;

uint2 Pack(float4 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)); }
float4 Unpack(uint2 p) { return float4(f16tof32(p.x & 0xFFFFu), f16tof32(p.x >> 16), f16tof32(p.y & 0xFFFFu), f16tof32(p.y >> 16)); }

[numthreads(4, 4, 1)]
void CsMain(uint3 id : SV_DispatchThreadID) {
    if (g_push.buffers[0] == 0 || id.x >= 8 || id.y >= 8 || id.z >= 4) {
        return;
    }
    const uint64_t at = g_push.buffers[0] + 8u * (id.x + 8u * (id.y + 8u * id.z));
    const float4 before = Unpack(vk::RawBufferLoad<uint2>(at, 8));
    const bool fresh = (g_push.fresh & 1u) != 0;
    const float wrong = fresh && any(before != 0.0) ? 1.0 : id.z / 4.0;
    vk::RawBufferStore<uint2>(at, Pack(float4(id.x / 8.0, id.y / 8.0, wrong, before.w + 0.25)), 8);
}
