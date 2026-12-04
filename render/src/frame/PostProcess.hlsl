// HDR Post-Process HLSL SM 6.6 shaders:
// Fullscreen triangle vertex shader, Karis-weighted soft-knee bloom prefilter, 13-tap Jimenez downsample,
// 9-tap tent additive upsample, and ACES / AgX / Khronos PBR Neutral tonemap with sRGB encode,
// triangular Interleaved Gradient Noise dithering, and G-Buffer / HDR diagnostic views.

static const uint kNoSlot = 0xFFFFFFFFu;

struct PostProcessPush {
    uint     srcSlot;
    uint     bloomSlot;
    uint     normalSlot;
    uint     motionSlot;
    uint     samplerSlot;
    uint     tonemapOperator;
    uint     debugView;
    uint     frameIndex;
    float2   invSrcSize;
    float2   invDstSize;
    float    exposure;
    float    bloomStrength;
    float    bloomThreshold;
    float    bloomKnee;
    float    ditherStrength;
    float    filterRadius;
    uint     linearDepthSlot;
    uint     stencilSlot;
    uint64_t autoExposureAddress;
};

[[vk::push_constant]] PostProcessPush g_push;
[[vk::binding(0, 0)]] Texture2D       g_textures[];
[[vk::binding(0, 0)]] Texture2D<uint> g_uintTextures[];
[[vk::binding(1, 0)]] SamplerState    g_samplers[];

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

float3 SanitizeHdr(float3 c) {
    const bool3 bad = or(isnan(c), isinf(c));
    c = select(bad, float3(0.0, 0.0, 0.0), c);
    return clamp(c, 0.0, 65504.0);
}

float Luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float KarisWeight(float3 c) {
    return 1.0 / (1.0 + Luminance(c));
}

float3 SoftThreshold(float3 color, float threshold, float knee) {
    const float brightness = max(color.r, max(color.g, color.b));
    const float k = max(threshold * knee, 1e-5);
    float soft = brightness - threshold + k;
    soft = clamp(soft, 0.0, 2.0 * k);
    soft = (soft * soft) / (4.0 * k + 1e-5);
    const float contribution = max(soft, brightness - threshold) / max(brightness, 1e-5);
    return color * max(contribution, 0.0);
}

float3 SampleSrc(uint slot, uint samplerSlot, float2 uv) {
    return SanitizeHdr(
        g_textures[NonUniformResourceIndex(slot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(samplerSlot)], uv, 0.0).rgb);
}

// 13-tap Jimenez prefilter with Karis average across the 5 overlapping 2x2 groups to suppress single-pixel fireflies.
float4 PsBloomPrefilter(VsOut input) : SV_Target {
    const float2 uv = input.uv;
    const float2 t = g_push.invSrcSize;
    const uint s = g_push.srcSlot;
    const uint smp = g_push.samplerSlot;

    const float3 a = SampleSrc(s, smp, uv + float2(-2.0, -2.0) * t);
    const float3 b = SampleSrc(s, smp, uv + float2( 0.0, -2.0) * t);
    const float3 c = SampleSrc(s, smp, uv + float2( 2.0, -2.0) * t);

    const float3 d = SampleSrc(s, smp, uv + float2(-2.0,  0.0) * t);
    const float3 e = SampleSrc(s, smp, uv);
    const float3 f = SampleSrc(s, smp, uv + float2( 2.0,  0.0) * t);

    const float3 g = SampleSrc(s, smp, uv + float2(-2.0,  2.0) * t);
    const float3 h = SampleSrc(s, smp, uv + float2( 0.0,  2.0) * t);
    const float3 i = SampleSrc(s, smp, uv + float2( 2.0,  2.0) * t);

    const float3 j = SampleSrc(s, smp, uv + float2(-1.0, -1.0) * t);
    const float3 k = SampleSrc(s, smp, uv + float2( 1.0, -1.0) * t);
    const float3 l = SampleSrc(s, smp, uv + float2(-1.0,  1.0) * t);
    const float3 m = SampleSrc(s, smp, uv + float2( 1.0,  1.0) * t);

    const float3 g0 = SoftThreshold((a + b + d + e) * 0.25, g_push.bloomThreshold, g_push.bloomKnee);
    const float3 g1 = SoftThreshold((b + c + e + f) * 0.25, g_push.bloomThreshold, g_push.bloomKnee);
    const float3 g2 = SoftThreshold((d + e + g + h) * 0.25, g_push.bloomThreshold, g_push.bloomKnee);
    const float3 g3 = SoftThreshold((e + f + h + i) * 0.25, g_push.bloomThreshold, g_push.bloomKnee);
    const float3 g4 = SoftThreshold((j + k + l + m) * 0.25, g_push.bloomThreshold, g_push.bloomKnee);

    const float w0 = KarisWeight(g0) * 0.125;
    const float w1 = KarisWeight(g1) * 0.125;
    const float w2 = KarisWeight(g2) * 0.125;
    const float w3 = KarisWeight(g3) * 0.125;
    const float w4 = KarisWeight(g4) * 0.5;
    const float wSum = max(w0 + w1 + w2 + w3 + w4, 1e-5);

    const float3 prefiltered = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wSum;
    return float4(prefiltered, 1.0);
}

// 13-tap Jimenez / Dual-Kawase box downsample.
float4 PsBloomDownsample(VsOut input) : SV_Target {
    const float2 uv = input.uv;
    const float2 t = g_push.invSrcSize;
    const uint s = g_push.srcSlot;
    const uint smp = g_push.samplerSlot;

    const float3 a = SampleSrc(s, smp, uv + float2(-2.0, -2.0) * t);
    const float3 b = SampleSrc(s, smp, uv + float2( 0.0, -2.0) * t);
    const float3 c = SampleSrc(s, smp, uv + float2( 2.0, -2.0) * t);

    const float3 d = SampleSrc(s, smp, uv + float2(-2.0,  0.0) * t);
    const float3 e = SampleSrc(s, smp, uv);
    const float3 f = SampleSrc(s, smp, uv + float2( 2.0,  0.0) * t);

    const float3 g = SampleSrc(s, smp, uv + float2(-2.0,  2.0) * t);
    const float3 h = SampleSrc(s, smp, uv + float2( 0.0,  2.0) * t);
    const float3 i = SampleSrc(s, smp, uv + float2( 2.0,  2.0) * t);

    const float3 j = SampleSrc(s, smp, uv + float2(-1.0, -1.0) * t);
    const float3 k = SampleSrc(s, smp, uv + float2( 1.0, -1.0) * t);
    const float3 l = SampleSrc(s, smp, uv + float2(-1.0,  1.0) * t);
    const float3 m = SampleSrc(s, smp, uv + float2( 1.0,  1.0) * t);

    float3 result = e * 0.125;
    result += (a + c + g + i) * 0.03125;
    result += (b + d + f + h) * 0.0625;
    result += (j + k + l + m) * 0.125;
    return float4(result, 1.0);
}

// 9-tap tent filter upsample (pipeline blends additively onto the next-finer bloom mip).
float4 PsBloomUpsample(VsOut input) : SV_Target {
    const float2 uv = input.uv;
    const float2 t = g_push.invSrcSize * max(g_push.filterRadius, 0.5);
    const uint s = g_push.srcSlot;
    const uint smp = g_push.samplerSlot;

    const float3 a = SampleSrc(s, smp, uv + float2(-1.0, -1.0) * t);
    const float3 b = SampleSrc(s, smp, uv + float2( 0.0, -1.0) * t);
    const float3 c = SampleSrc(s, smp, uv + float2( 1.0, -1.0) * t);

    const float3 d = SampleSrc(s, smp, uv + float2(-1.0,  0.0) * t);
    const float3 e = SampleSrc(s, smp, uv);
    const float3 f = SampleSrc(s, smp, uv + float2( 1.0,  0.0) * t);

    const float3 g = SampleSrc(s, smp, uv + float2(-1.0,  1.0) * t);
    const float3 h = SampleSrc(s, smp, uv + float2( 0.0,  1.0) * t);
    const float3 i = SampleSrc(s, smp, uv + float2( 1.0,  1.0) * t);

    float3 result = e * 4.0;
    result += (b + d + f + h) * 2.0;
    result += (a + c + g + i);
    result *= (1.0 / 16.0);
    return float4(result, 1.0);
}

// Stephen Hill fitted ACES RRT+ODT (sRGB -> AP1 -> RRT+ODT -> sRGB).
float3 RrtAndOdtFit(float3 v) {
    const float3 a = v * (v + 0.0245786) - 0.000090537;
    const float3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

float3 TonemapAces(float3 color) {
    const float3x3 kAcesInput = float3x3(
        0.59719, 0.35458, 0.04823,
        0.07600, 0.90834, 0.01566,
        0.02840, 0.13383, 0.83777
    );
    const float3x3 kAcesOutput = float3x3(
        1.60475, -0.53108, -0.07367,
        -0.10208, 1.10813, -0.00605,
        -0.00327, -0.07276, 1.07602
    );
    color = mul(kAcesInput, color);
    color = RrtAndOdtFit(color);
    color = mul(kAcesOutput, color);
    return saturate(color);
}

// Troy Sobotka AgX minimal 6th-order polynomial fit (output converted back to linear for unified sRGB encode).
float3 AgxContrastApprox(float3 x) {
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

float3 TonemapAgX(float3 color) {
    const float3x3 kAgxInset = float3x3(
        0.842479062253094,  0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772,  0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104
    );
    const float3x3 kAgxOutset = float3x3(
        1.19687900512017,   -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241, 1.15107367264116
    );
    const float kMinEv = -12.47393;
    const float kMaxEv = 4.026069;

    color = mul(kAgxInset, max(color, 0.0));
    color = clamp(log2(max(color, 1e-10)), kMinEv, kMaxEv);
    color = (color - kMinEv) / (kMaxEv - kMinEv);
    color = AgxContrastApprox(color);
    color = mul(kAgxOutset, color);
    color = pow(max(color, 0.0), 2.2);
    return saturate(color);
}

// Khronos PBR Neutral tone mapper.
float3 TonemapNeutral(float3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    const float x = min(color.r, min(color.g, color.b));
    const float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    const float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return saturate(color);
    }
    const float d = 1.0 - startCompression;
    const float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    const float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return saturate(lerp(color, float3(newPeak, newPeak, newPeak), g));
}

float3 ApplyTonemap(float3 color, uint op) {
    if (op == 1u) {
        return TonemapAces(color);
    }
    if (op == 2u) {
        return TonemapAgX(color);
    }
    if (op == 3u) {
        return TonemapNeutral(color);
    }
    return saturate(color);
}

float3 LinearToSrgb(float3 c) {
    c = max(c, 0.0);
    const float3 lo = c * 12.92;
    const float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return select(c <= 0.0031308, lo, hi);
}

float InterleavedGradientNoise(float2 pixel, uint frameIndex) {
    const float shift = float(frameIndex & 63u) * 5.588238;
    const float2 p = pixel + float2(shift, shift);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float3 TriangularDither(float2 pixel, uint frameIndex, float strength) {
    if (strength <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    const float n0 = InterleavedGradientNoise(pixel, frameIndex);
    const float n1 = InterleavedGradientNoise(pixel + float2(17.0, 31.0), frameIndex);
    const float tri = n0 - n1;
    return float3(tri, tri, tri) * (strength / 255.0);
}

float3 LuminanceHeatmap(float lum) {
    const float ev = clamp((log2(max(lum, 1e-4)) + 4.0) / 10.0, 0.0, 1.0);
    const float3 c0 = float3(0.02, 0.05, 0.35);
    const float3 c1 = float3(0.00, 0.65, 0.85);
    const float3 c2 = float3(0.15, 0.85, 0.25);
    const float3 c3 = float3(0.95, 0.85, 0.10);
    const float3 c4 = float3(0.95, 0.15, 0.10);
    const float3 c5 = float3(1.00, 1.00, 1.00);
    const float t = ev * 5.0;
    if (t < 1.0) return lerp(c0, c1, t);
    if (t < 2.0) return lerp(c1, c2, t - 1.0);
    if (t < 3.0) return lerp(c2, c3, t - 2.0);
    if (t < 4.0) return lerp(c3, c4, t - 3.0);
    return lerp(c4, c5, saturate(t - 4.0));
}

float EffectiveExposure() {
    float expMul = g_push.exposure;
    if (g_push.autoExposureAddress != 0ull) {
        // ExposureState layout: { float ev100; float exposure; float avgLuminance; uint validPixels; }
        const float gpuExp = vk::RawBufferLoad<float>(g_push.autoExposureAddress + 4ull, 4);
        if (!isnan(gpuExp) && !isinf(gpuExp) && gpuExp > 0.0) {
            expMul *= gpuExp;
        }
    }
    return expMul;
}

float3 LinearDepthRamp(float depth) {
    if (isnan(depth) || isinf(depth) || depth <= 0.0) {
        return float3(0.05, 0.05, 0.10);
    }
    if (depth >= 1e5) {
        return float3(0.06, 0.10, 0.25);
    }
    // Logarithmic perceptual ramp mapped across WoW view distance (~0..500 yd).
    const float t = saturate(log2(1.0 + depth) / log2(1.0 + 500.0));
    const float3 c0 = float3(0.98, 0.96, 0.88);
    const float3 c1 = float3(0.95, 0.55, 0.15);
    const float3 c2 = float3(0.15, 0.78, 0.65);
    const float3 c3 = float3(0.10, 0.30, 0.72);
    const float3 c4 = float3(0.04, 0.06, 0.18);
    const float s = t * 4.0;
    if (s < 1.0) return lerp(c0, c1, s);
    if (s < 2.0) return lerp(c1, c2, s - 1.0);
    if (s < 3.0) return lerp(c2, c3, s - 2.0);
    return lerp(c3, c4, saturate(s - 3.0));
}

float3 StencilCategoryPalette(uint rawStencil, float2 pixelPos) {
    const uint category = rawStencil & 0x0Fu;
    const bool indoor = (rawStencil & 0x40u) != 0u;
    float3 vis = float3(0.80, 0.80, 0.80);
    if (category == 0u)      vis = float3(0.18, 0.45, 0.95); // Sky
    else if (category == 1u) vis = float3(0.22, 0.78, 0.28); // Terrain
    else if (category == 2u) vis = float3(0.95, 0.55, 0.12); // WMO
    else if (category == 3u) vis = float3(0.92, 0.85, 0.15); // M2
    else if (category == 4u) vis = float3(0.95, 0.18, 0.45); // Characters
    else if (category == 5u) vis = float3(0.10, 0.85, 0.92); // Water
    else if (category == 6u) vis = float3(0.72, 0.30, 0.95); // Transparent

    if (indoor) {
        const uint p = (uint(pixelPos.x) + uint(pixelPos.y)) & 7u;
        const float hatch = (p < 2u) ? 0.55 : 1.0;
        vis = lerp(vis, float3(1.0, 0.92, 0.75), 0.25) * hatch;
    }
    return saturate(vis);
}

float4 PsTonemap(VsOut input) : SV_Target {
    const float2 uv = input.uv;
    const uint smp = g_push.samplerSlot;

    const float3 hdrRaw = SampleSrc(g_push.srcSlot, smp, uv);
    float3 bloom = float3(0.0, 0.0, 0.0);
    if (g_push.bloomSlot != kNoSlot) {
        bloom = SampleSrc(g_push.bloomSlot, smp, uv);
    }

    const float exposure = EffectiveExposure();

    if (g_push.debugView == 1u) {
        return float4(LuminanceHeatmap(Luminance(hdrRaw * exposure)), 1.0);
    }
    if (g_push.debugView == 2u) {
        const float3 bMapped = ApplyTonemap(bloom * max(g_push.bloomStrength, 1.0), g_push.tonemapOperator);
        return float4(saturate(LinearToSrgb(bMapped)), 1.0);
    }
    if (g_push.debugView == 3u) {
        if (g_push.normalSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        const float4 nr = g_textures[NonUniformResourceIndex(g_push.normalSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(smp)], uv, 0.0);
        return float4(saturate(nr.rgb), 1.0);
    }
    if (g_push.debugView == 4u) {
        if (g_push.normalSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        const float4 nr = g_textures[NonUniformResourceIndex(g_push.normalSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(smp)], uv, 0.0);
        return float4(nr.aaa, 1.0);
    }
    if (g_push.debugView == 5u) {
        if (g_push.motionSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        const float2 mv = g_textures[NonUniformResourceIndex(g_push.motionSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(smp)], uv, 0.0).xy;
        const float3 vis = float3(saturate(abs(mv.x) * 16.0), saturate(abs(mv.y) * 16.0), saturate(max(-mv.x, -mv.y) * 16.0));
        return float4(vis, 1.0);
    }
    if (g_push.debugView == 6u) {
        if (g_push.linearDepthSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        const float d = g_textures[NonUniformResourceIndex(g_push.linearDepthSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(smp)], uv, 0.0).r;
        return float4(LinearDepthRamp(d), 1.0);
    }
    if (g_push.debugView == 7u) {
        if (g_push.stencilSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        uint2 dims;
        g_uintTextures[NonUniformResourceIndex(g_push.stencilSlot)].GetDimensions(dims.x, dims.y);
        const int2 coord = clamp(int2(uv * float2(dims)), int2(0, 0), max(int2(dims) - int2(1, 1), int2(0, 0)));
        const uint rawStencil = g_uintTextures[NonUniformResourceIndex(g_push.stencilSlot)].Load(int3(coord, 0)).r;
        return float4(StencilCategoryPalette(rawStencil, input.position.xy), 1.0);
    }
    if (g_push.debugView == 8u) {
        if (g_push.linearDepthSlot == kNoSlot) {
            return float4(0.15, 0.15, 0.15, 1.0);
        }
        // Coarse Hi-Z tile visualization (8x8 tile min/max depth ramp with subtle tile grid).
        const float2 tileUv = (floor(input.position.xy / 8.0) * 8.0 + 4.0) * g_push.invDstSize;
        const float2 d2 = g_textures[NonUniformResourceIndex(g_push.linearDepthSlot)].SampleLevel(
            g_samplers[NonUniformResourceIndex(smp)], tileUv, 0.0).rg;
        float3 vis = LinearDepthRamp(d2.r);
        const uint2 local = uint2(input.position.xy) & 7u;
        if (local.x == 0u || local.y == 0u) {
            vis *= 0.72;
        }
        return float4(saturate(vis), 1.0);
    }

    float3 color = hdrRaw * exposure;
    if (g_push.bloomSlot != kNoSlot && g_push.bloomStrength > 0.0) {
        color += bloom * g_push.bloomStrength;
    }

    const float3 mapped = ApplyTonemap(color, g_push.tonemapOperator);
    const float3 srgb = LinearToSrgb(mapped) + TriangularDither(input.position.xy, g_push.frameIndex, g_push.ditherStrength);
    return float4(saturate(srgb), 1.0);
}
