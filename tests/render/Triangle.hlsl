// The render tests' program: a triangle whose corners are read by device address, textured through the
// bindless set and tinted by a push constant, or the tint alone when textureSlot is 0xFFFFFFFF (the shared-image
// test draws a colour that encodes its frame number). Vulkan 1.3 RHI / core component.

struct Push {
    uint64_t vertices; // float4 per corner: position xy, texture coordinate zw
    uint textureSlot;
    uint samplerSlot;
    float4 tint;
};

[[vk::push_constant]] Push g_push;
[[vk::binding(0, 0)]] Texture2D g_textures[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

struct VsOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

VsOut VsMain(uint id : SV_VertexID) {
    const float4 corner = vk::RawBufferLoad<float4>(g_push.vertices + id * 16, 16);
    VsOut output;
    output.position = float4(corner.xy, 0.0, 1.0);
    output.uv = corner.zw;
    return output;
}

float4 PsMain(VsOut input) : SV_Target {
    if (g_push.textureSlot == 0xFFFFFFFFu) {
        return g_push.tint;
    }

    Texture2D image = g_textures[NonUniformResourceIndex(g_push.textureSlot)];
    return image.Sample(g_samplers[NonUniformResourceIndex(g_push.samplerSlot)], input.uv) * g_push.tint;
}
