// Native Vulkan 1.3 ADT Terrain Shaders (SM 6.6):
//   - VsTerrain: transforms coalesced 40-byte TerrainVertex via BDA TerrainFrameUniforms,
//                computes chunkIndex = SV_VertexID / 145u for zero-overhead indirect multi-draw.
//   - PsTerrain: 4-layer splat blending (optional height-blend) + directional sun lighting +
//                hemisphere sky/ground ambient + baked MCSH shadow + distance fog + optional
//                Clustered Forward+ LightGrid point-light evaluation; writes MRT:
//                  SV_Target0: hdrColor (RGBA16F)
//                  SV_Target1: normalRoughness (A2B10G10R10_UNORM: world normal * 0.5 + 0.5, roughness)

static const uint kNoSlot = 0xFFFFFFFFu;
static const uint kVerticesPerChunk = 145u;
static const uint kChunkMetaStride = 112u;
static const uint kChunkFlagHeightBlend = 1u;
static const uint kMaxEvaluatedClusterLights = 64u;

struct TerrainPush {
    uint64_t frameUniformsAddress;
    uint64_t chunkMetaAddress;
    uint     repeatSampler;
    uint     clampSampler;
    uint     tileFlags;
    uint     pad0;
};

[[vk::push_constant]] TerrainPush    g_push;
[[vk::binding(0, 0)]] Texture2D      g_textures[];
[[vk::binding(0, 0)]] Texture2DArray g_textureArrays[];
[[vk::binding(1, 0)]] SamplerState   g_samplers[];

struct VsIn {
    [[vk::location(0)]] float3 pos     : POSITION;
    [[vk::location(1)]] float3 normal  : NORMAL;
    [[vk::location(2)]] float2 uv      : TEXCOORD0;
    [[vk::location(3)]] float2 alphaUv : TEXCOORD1;
};

struct VsOut {
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    float2 alphaUv     : TEXCOORD3;
    float  viewDepth   : TEXCOORD4;
    nointerpolation uint chunkIndex : TEXCOORD5;
};

struct PsOut {
    float4 hdrColor        : SV_Target0;
    float4 normalRoughness : SV_Target1;
};

float4 LoadUniformFloat4(uint row) {
    return vk::RawBufferLoad<float4>(g_push.frameUniformsAddress + uint64_t(row) * 16ull, 16);
}

uint4 LoadUniformUint4(uint row) {
    return vk::RawBufferLoad<uint4>(g_push.frameUniformsAddress + uint64_t(row) * 16ull, 16);
}

float4x4 LoadUniformMatrix(uint firstRow) {
    return float4x4(
        LoadUniformFloat4(firstRow + 0u),
        LoadUniformFloat4(firstRow + 1u),
        LoadUniformFloat4(firstRow + 2u),
        LoadUniformFloat4(firstRow + 3u));
}

VsOut VsTerrain(VsIn input, uint vertexId : SV_VertexID) {
    const float4x4 viewProj = LoadUniformMatrix(0u);
    const float4x4 viewMat  = LoadUniformMatrix(4u);

    VsOut o;
    const float4 wp = float4(input.pos, 1.0);
    o.position = mul(wp, viewProj);
    const float4 vp = mul(wp, viewMat);
    o.worldPos = input.pos;
    o.worldNormal = input.normal;
    o.uv = input.uv;
    o.alphaUv = input.alphaUv;
    o.viewDepth = max(vp.z, 0.0);
    o.chunkIndex = vertexId / kVerticesPerChunk;
    return o;
}

float4 SampleLayerAlbedoHeight(uint texSlot, float4 tintAndRough, float2 uv, uint repeatSampler) {
    if (texSlot != kNoSlot && repeatSampler != kNoSlot) {
        const float4 tex = g_textures[NonUniformResourceIndex(texSlot)].Sample(
            g_samplers[NonUniformResourceIndex(repeatSampler)], uv);
        return float4(tex.rgb * tintAndRough.rgb, tex.a);
    }
    // Subtle deterministic procedural micro-variation when no diffuse BLP texture is bound yet.
    const float checker = 0.94 + 0.06 * sin(uv.x * 6.2831853) * sin(uv.y * 6.2831853);
    const float3 albedo = tintAndRough.rgb * checker;
    const float microHeight = saturate(dot(albedo, float3(0.299, 0.587, 0.114)));
    return float4(albedo, microHeight);
}

uint DepthToClusterSlice(float linearDepth, float sliceScale, float sliceBias, uint slicesZ) {
    const float sliceF = log2(max(linearDepth, 1e-6)) * sliceScale + sliceBias;
    return uint(clamp(int(floor(sliceF)), 0, int(slicesZ) - 1));
}

float3 EvaluateLightGrid(float2 pixelPos, float viewDepth, float3 worldPos, float3 N, float3 V,
                         float3 albedo, float roughness) {
    const uint4 gridDims = LoadUniformUint4(16u);
    const uint tilesX = gridDims.x;
    const uint tilesY = gridDims.y;
    const uint slicesZ = gridDims.z;
    const uint activeLights = gridDims.w;

    if (activeLights == 0u || tilesX == 0u || tilesY == 0u || slicesZ == 0u) {
        return float3(0.0, 0.0, 0.0);
    }

    const uint64_t lightsAddr  = vk::RawBufferLoad<uint64_t>(g_push.frameUniformsAddress + 224ull, 8);
    const uint64_t headersAddr = vk::RawBufferLoad<uint64_t>(g_push.frameUniformsAddress + 232ull, 8);
    const uint64_t indicesAddr = vk::RawBufferLoad<uint64_t>(g_push.frameUniformsAddress + 240ull, 8);
    if (lightsAddr == 0ull || headersAddr == 0ull || indicesAddr == 0ull) {
        return float3(0.0, 0.0, 0.0);
    }

    const float2 invScreen = vk::RawBufferLoad<float2>(g_push.frameUniformsAddress + 248ull, 8);
    const float4 sliceParams = LoadUniformFloat4(17u);

    const uint tileX = min(uint(pixelPos.x * invScreen.x * float(tilesX)), tilesX - 1u);
    const uint tileY = min(uint(pixelPos.y * invScreen.y * float(tilesY)), tilesY - 1u);
    const uint sliceZ = DepthToClusterSlice(viewDepth, sliceParams.x, sliceParams.y, slicesZ);
    const uint clusterIdx = tileX + tileY * tilesX + sliceZ * tilesX * tilesY;

    const uint2 header = vk::RawBufferLoad<uint2>(headersAddr + uint64_t(clusterIdx) * 8ull, 8);
    const uint count = min(header.y, kMaxEvaluatedClusterLights);
    if (count == 0u) {
        return float3(0.0, 0.0, 0.0);
    }

    const float specPow = lerp(64.0, 4.0, roughness * roughness);
    float3 accum = float3(0.0, 0.0, 0.0);

    for (uint i = 0u; i < count; ++i) {
        const uint lightIdx = vk::RawBufferLoad<uint>(indicesAddr + uint64_t(header.x + i) * 4ull, 4);
        const uint64_t lightAddr = lightsAddr + uint64_t(lightIdx) * 48ull;
        const float4 posRad = vk::RawBufferLoad<float4>(lightAddr, 16);
        const float4 colInt = vk::RawBufferLoad<float4>(lightAddr + 16ull, 16);

        const float3 toLight = posRad.xyz - worldPos;
        const float distSq = dot(toLight, toLight);
        const float radius = max(posRad.w, 1e-4);
        const float radiusSq = radius * radius;
        if (distSq >= radiusSq) {
            continue;
        }

        const float dist = sqrt(max(distSq, 1e-6));
        const float3 L = toLight / dist;
        const float NdotL = saturate(dot(N, L));
        if (NdotL <= 0.0) {
            continue;
        }

        const float ratio = saturate(dist / radius);
        const float window = saturate(1.0 - ratio * ratio * ratio * ratio);
        const float atten = (window * window) / (distSq + 1.0);

        const float3 H = normalize(L + V);
        const float NdotH = saturate(dot(N, H));
        const float spec = pow(NdotH, specPow) * (1.0 - roughness) * 0.12;

        accum += (albedo * NdotL + spec) * colInt.rgb * colInt.w * atten;
    }

    return accum;
}

PsOut PsTerrain(VsOut input) {
    const uint64_t metaAddr = g_push.chunkMetaAddress + uint64_t(input.chunkIndex) * uint64_t(kChunkMetaStride);
    const uint4 metaHeader  = vk::RawBufferLoad<uint4>(metaAddr + 0ull, 16);
    const uint4 texSlots    = vk::RawBufferLoad<uint4>(metaAddr + 16ull, 16);
    const uint4 alphaInfo   = vk::RawBufferLoad<uint4>(metaAddr + 32ull, 16);
    const float4 tint0      = vk::RawBufferLoad<float4>(metaAddr + 48ull, 16);
    const float4 tint1      = vk::RawBufferLoad<float4>(metaAddr + 64ull, 16);
    const float4 tint2      = vk::RawBufferLoad<float4>(metaAddr + 80ull, 16);
    const float4 tint3      = vk::RawBufferLoad<float4>(metaAddr + 96ull, 16);

    const uint metaFlags  = metaHeader.w;
    const uint alphaSlot  = alphaInfo.x;
    const uint alphaLayer = alphaInfo.y;
    const uint layerCount = max(alphaInfo.z, 1u);

    // Sample 64x64 chunk alpha-splat + baked MCSH shadow from 256-layer Texture2DArray.
    float4 alphaShadow = float4(0.0, 0.0, 0.0, 1.0);
    if (alphaSlot != kNoSlot && g_push.clampSampler != kNoSlot) {
        const float2 aUv = (saturate(input.alphaUv) * 63.0 + 0.5) / 64.0;
        alphaShadow = g_textureArrays[NonUniformResourceIndex(alphaSlot)].Sample(
            g_samplers[NonUniformResourceIndex(g_push.clampSampler)],
            float3(aUv, float(alphaLayer)));
    }

    float w1 = (layerCount > 1u) ? alphaShadow.r : 0.0;
    float w2 = (layerCount > 2u) ? alphaShadow.g : 0.0;
    float w3 = (layerCount > 3u) ? alphaShadow.b : 0.0;
    float w0 = saturate(1.0 - (w1 + w2 + w3));

    const float4 l0 = SampleLayerAlbedoHeight(texSlots.x, tint0, input.uv, g_push.repeatSampler);
    const float4 l1 = (layerCount > 1u) ? SampleLayerAlbedoHeight(texSlots.y, tint1, input.uv, g_push.repeatSampler) : float4(0.0, 0.0, 0.0, 0.0);
    const float4 l2 = (layerCount > 2u) ? SampleLayerAlbedoHeight(texSlots.z, tint2, input.uv, g_push.repeatSampler) : float4(0.0, 0.0, 0.0, 0.0);
    const float4 l3 = (layerCount > 3u) ? SampleLayerAlbedoHeight(texSlots.w, tint3, input.uv, g_push.repeatSampler) : float4(0.0, 0.0, 0.0, 0.0);

    const float4 camAndBlend = LoadUniformFloat4(8u);
    const float3 cameraPos = camAndBlend.xyz;
    const float heightSharpness = max(camAndBlend.w, 0.02);

    if ((metaFlags & kChunkFlagHeightBlend) != 0u && layerCount > 1u) {
        const float s0 = (w0 > 1e-4) ? (l0.a + w0) : -1.0;
        const float s1 = (w1 > 1e-4) ? (l1.a + w1) : -1.0;
        const float s2 = (w2 > 1e-4) ? (l2.a + w2) : -1.0;
        const float s3 = (w3 > 1e-4) ? (l3.a + w3) : -1.0;
        const float maxS = max(max(s0, s1), max(s2, s3)) - heightSharpness;
        const float b0 = (w0 > 1e-4) ? max(s0 - maxS, 0.0) : 0.0;
        const float b1 = (w1 > 1e-4) ? max(s1 - maxS, 0.0) : 0.0;
        const float b2 = (w2 > 1e-4) ? max(s2 - maxS, 0.0) : 0.0;
        const float b3 = (w3 > 1e-4) ? max(s3 - maxS, 0.0) : 0.0;
        const float invSum = 1.0 / max(b0 + b1 + b2 + b3, 1e-5);
        w0 = b0 * invSum;
        w1 = b1 * invSum;
        w2 = b2 * invSum;
        w3 = b3 * invSum;
    } else {
        const float invSum = 1.0 / max(w0 + w1 + w2 + w3, 1e-5);
        w0 *= invSum;
        w1 *= invSum;
        w2 *= invSum;
        w3 *= invSum;
    }

    const float3 albedo = l0.rgb * w0 + l1.rgb * w1 + l2.rgb * w2 + l3.rgb * w3;
    const float roughness = saturate(tint0.a * w0 + tint1.a * w1 + tint2.a * w2 + tint3.a * w3);

    const float3 N = normalize(input.worldNormal);
    const float3 V = normalize(cameraPos - input.worldPos);

    const float4 sunDirInt    = LoadUniformFloat4(9u);
    const float4 sunColAmbInt = LoadUniformFloat4(10u);
    const float4 skyAndFogS   = LoadUniformFloat4(11u);
    const float4 gndAndFogE   = LoadUniformFloat4(12u);
    const float4 fogColDens   = LoadUniformFloat4(13u);

    const float3 L = normalize(sunDirInt.xyz);
    const float3 H = normalize(L + V);
    const float NdotL = saturate(dot(N, L));
    const float NdotH = saturate(dot(N, H));

    const float bakedShadow = lerp(0.35, 1.0, alphaShadow.a);
    const float specPow = lerp(64.0, 4.0, roughness * roughness);
    const float spec = pow(NdotH, specPow) * (1.0 - roughness) * 0.15 * NdotL;

    const float3 direct = (albedo * NdotL + spec) * sunColAmbInt.rgb * sunDirInt.w * bakedShadow;
    const float hemi = saturate(N.z * 0.5 + 0.5);
    const float3 ambient = albedo * lerp(gndAndFogE.rgb, skyAndFogS.rgb, hemi) * sunColAmbInt.w;
    const float3 pointLights = EvaluateLightGrid(input.position.xy, input.viewDepth, input.worldPos, N, V, albedo, roughness);

    float3 hdr = direct + ambient + pointLights;

    // Optional linear/exponential distance fog.
    const float fogStart = skyAndFogS.w;
    const float fogEnd = gndAndFogE.w;
    const float fogDensity = fogColDens.w;
    if (fogDensity > 0.0 || fogEnd > fogStart) {
        const float dist = length(cameraPos - input.worldPos);
        float fogFactor = 0.0;
        if (fogDensity > 0.0) {
            fogFactor = 1.0 - exp(-max(dist - fogStart, 0.0) * fogDensity);
        } else {
            fogFactor = saturate((dist - fogStart) / max(fogEnd - fogStart, 1e-4));
        }
        hdr = lerp(hdr, fogColDens.rgb, saturate(fogFactor));
    }

    PsOut o;
    o.hdrColor = float4(max(hdr, 0.0), 1.0);
    o.normalRoughness = float4(saturate(N * 0.5 + 0.5), roughness);
    return o;
}
