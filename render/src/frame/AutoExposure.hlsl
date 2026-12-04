// Adaptive Auto-Exposure HLSL SM 6.6 compute shaders:
// - CsHistogramBuild: 16x16 workgroups accumulate a shared-memory 256-bin log2-luminance histogram
//   and flush atomically into a global 256-bin uint32 SSBO.
// - CsExposureAverage: single 256-thread workgroup computes a percentile-trimmed mean log-luminance,
//   converts to ISO 100 EV100, clamps to [minEv100, maxEv100], applies exponential temporal adaptation,
//   and stores ExposureState via buffer device address (BDA).

struct AutoExposurePush {
    uint64_t exposureStateAddress;
    uint     srcSlot;
    uint     width;
    uint     height;
    uint     resetAdaptation;
    float    minLogLum;
    float    maxLogLum;
    float    lowPercentile;
    float    highPercentile;
    float    minEv100;
    float    maxEv100;
    float    speedUp;
    float    speedDown;
    float    deltaSeconds;
    float    exposureCompensation;
};

[[vk::push_constant]] AutoExposurePush      g_push;
[[vk::binding(0, 0)]] Texture2D             g_textures[];
[[vk::binding(0, 1)]] RWStructuredBuffer<uint> g_histogram;

float3 SanitizeHdr(float3 c) {
    const bool3 bad = or(isnan(c), isinf(c));
    c = select(bad, float3(0.0, 0.0, 0.0), c);
    return clamp(c, 0.0, 65504.0);
}

float Luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

uint LuminanceToBin(float lum, float minLogLum, float maxLogLum) {
    if (lum < 1e-5) {
        return 0u;
    }
    const float range = max(maxLogLum - minLogLum, 1e-5);
    const float norm = saturate((log2(lum) - minLogLum) / range);
    return min(uint(norm * 254.0 + 0.5) + 1u, 255u);
}

float LuminanceToEv100(float lum) {
    return log2(max(lum, 1e-5) * 8.0);
}

float Ev100ToExposure(float ev100, float compensation) {
    return 1.0 / (1.2 * exp2(ev100 - compensation));
}

groupshared uint g_localHist[256];

[numthreads(16, 16, 1)]
void CsHistogramBuild(uint3 dispatchId : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex) {
    g_localHist[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (dispatchId.x < g_push.width && dispatchId.y < g_push.height) {
        const float3 rgb = SanitizeHdr(
            g_textures[NonUniformResourceIndex(g_push.srcSlot)].Load(int3(int2(dispatchId.xy), 0)).rgb);
        const float lum = Luminance(rgb);
        const uint bin = LuminanceToBin(lum, g_push.minLogLum, g_push.maxLogLum);
        InterlockedAdd(g_localHist[bin], 1u);
    }

    GroupMemoryBarrierWithGroupSync();

    const uint binCount = g_localHist[groupIndex];
    if (binCount > 0u) {
        InterlockedAdd(g_histogram[groupIndex], binCount);
    }
}

groupshared uint  g_bins[256];
groupshared uint  g_prefix[256];
groupshared float g_weightedSum[256];
groupshared uint  g_trimmedCount[256];

[numthreads(256, 1, 1)]
void CsExposureAverage(uint groupIndex : SV_GroupIndex) {
    const uint count = g_histogram[groupIndex];
    // Bin 0 collects near-black pixels; exclude it from the luminance average.
    g_bins[groupIndex] = (groupIndex == 0u) ? 0u : count;
    g_prefix[groupIndex] = g_bins[groupIndex];
    GroupMemoryBarrierWithGroupSync();

    // Inclusive Hillis-Steele prefix sum across all 256 bins.
    [unroll]
    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        const uint addVal = (groupIndex >= offset) ? g_prefix[groupIndex - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        g_prefix[groupIndex] += addVal;
        GroupMemoryBarrierWithGroupSync();
    }

    const uint totalValid = g_prefix[255];
    const uint binCount = g_bins[groupIndex];
    const uint binEnd = g_prefix[groupIndex];
    const uint binStart = binEnd - binCount;

    const float loPct = clamp(g_push.lowPercentile, 0.0, 0.99);
    const float hiPct = clamp(g_push.highPercentile, loPct + 0.01, 1.0);
    const uint lowCut = uint(floor(float(totalValid) * loPct));
    const uint highCut = max(lowCut + 1u, uint(ceil(float(totalValid) * hiPct)));

    const uint overlapLo = max(binStart, lowCut);
    const uint overlapHi = min(binEnd, highCut);
    const uint kept = (overlapHi > overlapLo) ? (overlapHi - overlapLo) : 0u;

    const float binLogLum = g_push.minLogLum + (float(max(groupIndex, 1u) - 1u) / 254.0) * (g_push.maxLogLum - g_push.minLogLum);
    g_weightedSum[groupIndex] = float(kept) * binLogLum;
    g_trimmedCount[groupIndex] = kept;
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction of trimmed log-luminance sum and pixel count.
    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (groupIndex < stride) {
            g_weightedSum[groupIndex] += g_weightedSum[groupIndex + stride];
            g_trimmedCount[groupIndex] += g_trimmedCount[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupIndex == 0u && g_push.exposureStateAddress != 0ull) {
        float avgLum = exp2(g_push.minLogLum);
        if (g_trimmedCount[0] > 0u) {
            const float avgLogLum = g_weightedSum[0] / float(g_trimmedCount[0]);
            avgLum = exp2(avgLogLum);
        }

        const float minEv = min(g_push.minEv100, g_push.maxEv100);
        const float maxEv = max(g_push.minEv100, g_push.maxEv100);
        const float targetEv = clamp(LuminanceToEv100(avgLum), minEv, maxEv);

        float adaptedEv = targetEv;
        if (g_push.resetAdaptation == 0u) {
            float prevEv = vk::RawBufferLoad<float>(g_push.exposureStateAddress, 4);
            if (!isnan(prevEv) && !isinf(prevEv)) {
                prevEv = clamp(prevEv, minEv, maxEv);
                const float dt = max(g_push.deltaSeconds, 0.0);
                const float speed = (targetEv > prevEv) ? max(g_push.speedUp, 0.0) : max(g_push.speedDown, 0.0);
                const float factor = 1.0 - exp(-dt * speed);
                adaptedEv = clamp(prevEv + (targetEv - prevEv) * factor, minEv, maxEv);
            }
        }

        const float exposure = Ev100ToExposure(adaptedEv, g_push.exposureCompensation);

        // ExposureState layout: { float ev100; float exposure; float avgLuminance; uint validPixels; }
        vk::RawBufferStore<float>(g_push.exposureStateAddress + 0ull, adaptedEv, 4);
        vk::RawBufferStore<float>(g_push.exposureStateAddress + 4ull, exposure, 4);
        vk::RawBufferStore<float>(g_push.exposureStateAddress + 8ull, avgLum, 4);
        vk::RawBufferStore<uint>(g_push.exposureStateAddress + 12ull, totalValid, 4);
    }
}
