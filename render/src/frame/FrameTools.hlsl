// Shared Vulkan 1.3 frame utility HLSL SM 6.6 shaders:
//   - VsFullscreen: fullscreen triangle from SV_VertexID
//   - PsHalfResDepth: half-resolution (w+1)/2 x (h+1)/2 depth downsample (min, max, avg, checker)
//   - PsBilateralUpsample: 2x2 joint bilateral upsample guided by depth, G-Buffer normal, and 8-bit stencil
//   - PsColorPyramidDownsample: 13-tap Jimenez prefiltered scene color mip-chain downsample

static const uint kNoSlot = 0xFFFFFFFFu;

struct FrameToolsPush {
    uint   srcSlot;
    uint   halfDepthSlot;
    uint   fullDepthSlot;
    uint   normalSlot;
    uint   stencilSlot;
    uint   samplerSlot;
    uint   srcWidth;
    uint   srcHeight;
    uint   dstWidth;
    uint   dstHeight;
    uint   stencilMask;
    uint   flags;
    float2 invSrcSize;
    float2 invDstSize;
    float  depthWeight;
    float  normalPower;
    float  pad0;
    float  pad1;
};

[[vk::push_constant]] FrameToolsPush g_push;
[[vk::binding(0, 0)]] Texture2D<float4> g_textures[]     : register(t0, space0);
[[vk::binding(0, 0)]] Texture2D<uint4>  g_uintTextures[] : register(t0, space1);
[[vk::binding(1, 0)]] SamplerState      g_samplers[]     : register(s0, space0);

struct VsOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

VsOut VsFullscreen(uint id : SV_VertexID) {
    VsOut o;
    const float2 uv = float2((id << 1) & 2, id & 2);
    o.uv = uv;
    o.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

float4 SanitizeHdr4(float4 c) {
    const bool4 bad = or(isnan(c), isinf(c));
    c = select(bad, float4(0.0, 0.0, 0.0, 1.0), c);
    return clamp(c, float4(0.0, 0.0, 0.0, 0.0), float4(65504.0, 65504.0, 65504.0, 65504.0));
}

float Luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float KarisWeight(float3 c) {
    return 1.0 / (1.0 + Luminance(c));
}

float3 DecodeNormal(float3 encoded) {
    const float3 n = encoded * 2.0 - 1.0;
    const float len2 = dot(n, n);
    return len2 > 1e-6 ? n * rsqrt(len2) : float3(0.0, 0.0, 1.0);
}

float SelectHalfResDepth(float4 d, uint channel) {
    if (channel == 1u) {
        return d.x; // min
    }
    if (channel == 2u) {
        return d.y; // max
    }
    if (channel == 3u) {
        return d.w; // checker
    }
    return d.z; // avg
}

// Half-res depth downsample: outputs (minDepth, maxDepth, avgDepth, checkerDepth) into RGBA32F.
float4 PsHalfResDepth(VsOut input) : SV_Target {
    const int2 halfCoord = int2(input.position.xy);
    const int2 fullMax = max(int2(int(g_push.srcWidth), int(g_push.srcHeight)) - int2(1, 1), int2(0, 0));
    const int2 base = halfCoord * 2;

    Texture2D<float4> depthTex = g_textures[NonUniformResourceIndex(g_push.srcSlot)];
    const float d00 = depthTex.Load(int3(min(base + int2(0, 0), fullMax), 0)).r;
    const float d10 = depthTex.Load(int3(min(base + int2(1, 0), fullMax), 0)).r;
    const float d01 = depthTex.Load(int3(min(base + int2(0, 1), fullMax), 0)).r;
    const float d11 = depthTex.Load(int3(min(base + int2(1, 1), fullMax), 0)).r;

    const float minD = min(min(d00, d10), min(d01, d11));
    const float maxD = max(max(d00, d10), max(d01, d11));
    const float avgD = 0.25 * (d00 + d10 + d01 + d11);
    const float checkerD = (((halfCoord.x ^ halfCoord.y) & 1) != 0) ? maxD : minD;
    return float4(minD, maxD, avgD, checkerD);
}

// 2x2 joint bilateral upsample guided by spatial bilinear weights, depth similarity,
// optional full-res G-Buffer normal dot product, and optional exact 8-bit stencil match.
float4 PsBilateralUpsample(VsOut input) : SV_Target {
    const int2 fullCoord = int2(input.position.xy);
    const int2 fullMax = max(int2(int(g_push.dstWidth), int(g_push.dstHeight)) - int2(1, 1), int2(0, 0));
    const int2 halfMax = max(int2(int(g_push.srcWidth), int(g_push.srcHeight)) - int2(1, 1), int2(0, 0));
    const int2 clampedFull = clamp(fullCoord, int2(0, 0), fullMax);

    Texture2D<float4> halfColorTex = g_textures[NonUniformResourceIndex(g_push.srcSlot)];
    Texture2D<float4> halfDepthTex = g_textures[NonUniformResourceIndex(g_push.halfDepthSlot)];
    Texture2D<float4> fullDepthTex = g_textures[NonUniformResourceIndex(g_push.fullDepthSlot)];

    const float fullDepth = fullDepthTex.Load(int3(clampedFull, 0)).r;
    const bool hasNormal = (g_push.normalSlot != kNoSlot) && (g_push.normalPower > 0.0);
    const bool hasStencil = (g_push.stencilSlot != kNoSlot) && (g_push.stencilMask != 0u);
    const uint depthChannel = (g_push.flags >> 1u) & 3u;

    float3 fullNormal = float3(0.0, 0.0, 1.0);
    if (hasNormal) {
        fullNormal = DecodeNormal(g_textures[NonUniformResourceIndex(g_push.normalSlot)].Load(int3(clampedFull, 0)).rgb);
    }

    uint fullStencil = 0u;
    if (hasStencil) {
        fullStencil = g_uintTextures[NonUniformResourceIndex(g_push.stencilSlot)].Load(int3(clampedFull, 0)).x & g_push.stencilMask;
    }

    // Map full-res pixel center to half-res texel space: full pixel 0 -> -0.25, pixel 1 -> +0.25, pixel 2 -> +0.75.
    const float2 halfPos = (float2(fullCoord) + 0.5) * 0.5 - 0.5;
    const int2 baseHalf = int2(floor(halfPos));
    const float2 fracHalf = halfPos - float2(baseHalf);

    float4 accumColor = float4(0.0, 0.0, 0.0, 0.0);
    float weightSum = 0.0;

    float4 fallbackColor = float4(0.0, 0.0, 0.0, 0.0);
    float fallbackDepthDiff = 3.4e38;
    bool fallbackStencilMatch = false;

    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            const int2 hCoord = clamp(baseHalf + int2(ox, oy), int2(0, 0), halfMax);
            const float wx = (ox == 0) ? (1.0 - fracHalf.x) : fracHalf.x;
            const float wy = (oy == 0) ? (1.0 - fracHalf.y) : fracHalf.y;
            const float wSpatial = wx * wy;

            const float4 tapColor = SanitizeHdr4(halfColorTex.Load(int3(hCoord, 0)));
            const float4 tapDepth4 = halfDepthTex.Load(int3(hCoord, 0));
            const float tapDepth = SelectHalfResDepth(tapDepth4, depthChannel);

            const float depthDiff = abs(fullDepth - tapDepth);
            const float depthScale = max(min(abs(fullDepth), abs(tapDepth)), 1e-4);
            const float relDiff = depthDiff / depthScale;
            const float wDepth = exp(-max(g_push.depthWeight, 0.0) * relDiff);

            const int2 tapFullCoord = min(hCoord * 2, fullMax);

            float wNormal = 1.0;
            if (hasNormal) {
                const float3 tapNormal = DecodeNormal(
                    g_textures[NonUniformResourceIndex(g_push.normalSlot)].Load(int3(tapFullCoord, 0)).rgb);
                wNormal = pow(saturate(dot(fullNormal, tapNormal)), g_push.normalPower);
            }

            float wStencil = 1.0;
            bool stencilMatch = true;
            if (hasStencil) {
                const uint tapStencil =
                    g_uintTextures[NonUniformResourceIndex(g_push.stencilSlot)].Load(int3(tapFullCoord, 0)).x & g_push.stencilMask;
                stencilMatch = (tapStencil == fullStencil);
                wStencil = stencilMatch ? 1.0 : 0.0;
            }

            const float w = wSpatial * wDepth * wNormal * wStencil;
            accumColor += tapColor * w;
            weightSum += w;

            if ((stencilMatch && !fallbackStencilMatch) ||
                (stencilMatch == fallbackStencilMatch && depthDiff < fallbackDepthDiff)) {
                fallbackStencilMatch = stencilMatch;
                fallbackDepthDiff = depthDiff;
                fallbackColor = tapColor;
            }
        }
    }

    if (weightSum > 1e-5) {
        return accumColor / weightSum;
    }
    return fallbackColor;
}

float4 SampleColor4(uint slot, uint samplerSlot, float2 uv) {
    return SanitizeHdr4(
        g_textures[NonUniformResourceIndex(slot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(samplerSlot)], uv, 0.0));
}

// 13-tap Jimenez box/tent downsample for opaque scene color pyramid (glossy SSR & refraction).
float4 PsColorPyramidDownsample(VsOut input) : SV_Target {
    const float2 uv = input.uv;
    const float2 t = g_push.invSrcSize;
    const uint s = g_push.srcSlot;
    const uint smp = g_push.samplerSlot;

    const float4 a = SampleColor4(s, smp, uv + float2(-2.0, -2.0) * t);
    const float4 b = SampleColor4(s, smp, uv + float2( 0.0, -2.0) * t);
    const float4 c = SampleColor4(s, smp, uv + float2( 2.0, -2.0) * t);

    const float4 d = SampleColor4(s, smp, uv + float2(-2.0,  0.0) * t);
    const float4 e = SampleColor4(s, smp, uv);
    const float4 f = SampleColor4(s, smp, uv + float2( 2.0,  0.0) * t);

    const float4 g = SampleColor4(s, smp, uv + float2(-2.0,  2.0) * t);
    const float4 h = SampleColor4(s, smp, uv + float2( 0.0,  2.0) * t);
    const float4 i = SampleColor4(s, smp, uv + float2( 2.0,  2.0) * t);

    const float4 j = SampleColor4(s, smp, uv + float2(-1.0, -1.0) * t);
    const float4 k = SampleColor4(s, smp, uv + float2( 1.0, -1.0) * t);
    const float4 l = SampleColor4(s, smp, uv + float2(-1.0,  1.0) * t);
    const float4 m = SampleColor4(s, smp, uv + float2( 1.0,  1.0) * t);

    if ((g_push.flags & 1u) != 0u) {
        const float4 g0 = (a + b + d + e) * 0.25;
        const float4 g1 = (b + c + e + f) * 0.25;
        const float4 g2 = (d + e + g + h) * 0.25;
        const float4 g3 = (e + f + h + i) * 0.25;
        const float4 g4 = (j + k + l + m) * 0.25;

        const float w0 = KarisWeight(g0.rgb) * 0.125;
        const float w1 = KarisWeight(g1.rgb) * 0.125;
        const float w2 = KarisWeight(g2.rgb) * 0.125;
        const float w3 = KarisWeight(g3.rgb) * 0.125;
        const float w4 = KarisWeight(g4.rgb) * 0.5;
        const float wSum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
        return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wSum;
    }

    float4 result = e * 0.125;
    result += (a + c + g + i) * 0.03125;
    result += (b + d + f + h) * 0.0625;
    result += (j + k + l + m) * 0.125;
    return result;
}
