// The test program of wxl.gxnative version 3: one 32-bit word per pixel of the target, its four bytes in the
// pixel's red, green, blue and alpha (the test keeps the replay's pixels as they are), so that the test reads back exact
// floats. Parameters: uint4 (mode, a, b, c).
//   0: the linear depth at the pixel (frame block slots.x), its float's bits; 0xFFFFFFFF when not made
//   1: the window's raw depth at the pixel (push.depth)
//   2, 3: the Hi-Z's min (2) or max (3), its levels laid side by side: level 0 at (0, 0), level l > 0 at x = the widths
//      of levels 0 to l-1 together, y 0; 0 elsewhere
//   4: input 0, a file: level a, slice b (3D when c & 0x100), channel c & 3, at the pixel minus the second uint4's
//      x, y (a tile of the target); 0 outside the level
//   5: the frame block's word x + y * width (176 words), 0 past it
//   6: the frame before: the previous linear depth's bits (x < width / 2) or the previous colour's (x >= width / 2,
//      packed as BGRA8 bytes) at the pixel; 0xFFFFFFFF when the block says there is none
//   7: input 0, a volume by address: its word x + y * width, 0 past a bytes
#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];
[[vk::binding(0, 0)]] Texture3D g_volumes[];

float4 Bytes(uint v) { return float4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, v >> 24) / 255.0; }

float4 PsMain(float4 position : SV_Position) : SV_Target {
    if (g_push.params == 0 || g_push.paramBytes < 16) {
        return Bytes(0xDEADBEEFu);
    }
    const uint4 p = vk::RawBufferLoad<uint4>(g_push.params, 16);
    const int2 at = int2(position.xy);
    const uint4 slots = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_SLOTS);
    const uint4 state = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_STATE);
    if (p.x == 0) {
        if (!(state.x & RENDER_NATIVE_FRAME_LINEAR_DEPTH) || slots.x == RENDER_NATIVE_NO_SLOT) return Bytes(0xFFFFFFFFu);
        return Bytes(asuint(g_textures[NonUniformResourceIndex(slots.x & 0xFFFFu)].Load(int3(at, 0)).r));
    }
    if (p.x == 1) {
        if (g_push.depth == RENDER_NATIVE_NO_SLOT) return Bytes(0xFFFFFFFFu);
        return Bytes(asuint(g_textures[NonUniformResourceIndex(g_push.depth & 0xFFFFu)].Load(int3(at, 0)).r));
    }
    if (p.x == 2 || p.x == 3) {
        if (!(state.x & RENDER_NATIVE_FRAME_LINEAR_DEPTH)) return Bytes(0xFFFFFFFFu);
        const uint4 hiz = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_HIZ);
        const uint64_t address = NativeHizAddress(g_push);
        uint x0 = 0;
        for (uint l = 0; l < hiz.x; ++l) {
            const uint w = max(hiz.y >> l, 1u), hh = max(hiz.z >> l, 1u);
            if (uint(at.x) >= x0 && uint(at.x) < x0 + w && uint(at.y) < hh) {
                const float2 v = NativeHizLoad(hiz, address, l, uint2(uint(at.x) - x0, uint(at.y)));
                return Bytes(asuint(p.x == 2 ? v.x : v.y));
            }
            x0 += w;
        }
        return Bytes(0u);
    }
    if (p.x == 4) {
        if (g_push.inputs[0] == RENDER_NATIVE_NO_SLOT) return Bytes(0xFFFFFFFFu);
        const uint4 q = g_push.paramBytes >= 32 ? vk::RawBufferLoad<uint4>(g_push.params + 16, 16) : uint4(0, 0, 0, 0);
        const int2 tile = at - int2(q.xy);
        if (tile.x < 0 || tile.y < 0) return Bytes(0u);
        const bool three = (p.w & 0x100u) != 0;
        uint w, h, d, levels;
        float4 v;
        if (three) {
            Texture3D t = g_volumes[NonUniformResourceIndex(g_push.inputs[0] & 0xFFFFu)];
            t.GetDimensions(p.y, w, h, d, levels);
            if (uint(tile.x) >= w || uint(tile.y) >= h) return Bytes(0u);
            v = t.Load(int4(tile, int(p.z), int(p.y)));
        } else {
            Texture2D t = g_textures[NonUniformResourceIndex(g_push.inputs[0] & 0xFFFFu)];
            t.GetDimensions(p.y, w, h, levels);
            if (uint(tile.x) >= w || uint(tile.y) >= h) return Bytes(0u);
            v = t.Load(int3(tile, int(p.y)));
        }
        const uint c = p.w & 3u;
        return Bytes(asuint(c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w));
    }
    if (p.x == 5) {
        const uint i = uint(at.x) + uint(at.y) * uint(g_push.targetSize.x);
        if (i >= RENDER_NATIVE_FRAME_ROWS * 4) return Bytes(0u);
        return Bytes(vk::RawBufferLoad<uint>(NativeFrameAddress(g_push) + 4u * i, 4));
    }
    if (p.x == 6) {
        if (!(state.x & RENDER_NATIVE_FRAME_HISTORY)) return Bytes(0xFFFFFFFFu);
        if (position.x < g_push.targetSize.x * 0.5) {
            return Bytes(asuint(g_textures[NonUniformResourceIndex(slots.z & 0xFFFFu)].Load(int3(at, 0)).r));
        }
        const float4 c = g_textures[NonUniformResourceIndex(slots.w & 0xFFFFu)].Load(int3(at, 0));
        const uint4 b = uint4(round(saturate(c) * 255.0));
        return Bytes(b.z | (b.y << 8) | (b.x << 16) | (b.w << 24));
    }
    if (p.x == 7) {
        const uint i = uint(at.x) + uint(at.y) * uint(g_push.targetSize.x);
        if (g_push.buffers[0] == 0) return Bytes(0xFFFFFFFFu);
        if (4u * i >= p.y) return Bytes(0u);
        return Bytes(vk::RawBufferLoad<uint>(g_push.buffers[0] + 4u * i, 4));
    }
    return Bytes(0xDEADBEEFu);
}
