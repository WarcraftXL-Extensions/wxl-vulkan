/// Native Vulkan 1.3 M2 Shaders (SM 6.6).
//   - VsM2: reads compacted 64-byte M2GpuInstance via BDA (SV_InstanceID), transforms 48-byte M2Vertex
//           with transposed 3x4 affine world matrix (matching WoW C44Matrix row-vector convention:
//           worldPos = float3(dot(row0, p4), dot(row1, p4), dot(row2, p4))), computes exact cofactor
//           world normal, view-space reflection UV for env-mapped layers, and flips clip.y for WoW's
//           D3D9 (+Y up) projection into Vulkan (+Y down) NDC.
//   - PsM2: loads 80-byte M2GpuBatch via BDA, samples bindless BLP2 textures (1 or 2 layers with WoW
//           M2 combiners), applies specialization-constant AlphaKey cutout (alphaRef = 128/255) so
//           Opaque pipelines keep full hardware Early-Z, evaluates WoW-matched sRGB directional +
//           ambient lighting + optional point lights, and applies optional linear distance fog.
//   Shared declarations are in M2Common.hlsli, the pixel stage in M2Pixel.hlsli.

#include "M2Common.hlsli"

VsOut VsM2(VsIn input, uint instanceId : SV_InstanceID) {
    const uint64_t instAddr = g_push.instanceAddr + uint64_t(instanceId) * uint64_t(kInstStride);
    const float4 row0 = vk::RawBufferLoad<float4>(instAddr + 0ull, 16);
    const float4 row1 = vk::RawBufferLoad<float4>(instAddr + 16ull, 16);
    const float4 row2 = vk::RawBufferLoad<float4>(instAddr + 32ull, 16);
    const uint4  meta = vk::RawBufferLoad<uint4>(instAddr + 48ull, 16);

    // Unlimited-bone 4-influence GPU skinning via BDA (zero bone loads on rigid static doodads where meta.w == kNoSlot).
    float3 localPos    = input.pos;
    float3 localNormal = input.normal;
    const uint boneBase = meta.w;
    if (boneBase != kNoSlot) {
        const uint64_t bonesAddr = vk::RawBufferLoad<uint64_t>(g_push.frameAddr + 320ull, 8);
        const uint     boneCount = vk::RawBufferLoad<uint>(g_push.frameAddr + 328ull, 4);
        if (bonesAddr != 0ull && boneCount > 0u) {
            float4 bRow0 = float4(0.0, 0.0, 0.0, 0.0);
            float4 bRow1 = float4(0.0, 0.0, 0.0, 0.0);
            float4 bRow2 = float4(0.0, 0.0, 0.0, 0.0);
            float  wSum  = 0.0;
            const float weights[4] = { input.boneWeights.x, input.boneWeights.y, input.boneWeights.z, input.boneWeights.w };
            const uint  indices[4] = { input.boneIndices.x, input.boneIndices.y, input.boneIndices.z, input.boneIndices.w };
            [unroll]
            for (uint bi = 0u; bi < 4u; ++bi) {
                const float w = weights[bi];
                if (w > 0.0) {
                    const uint idx = boneBase + indices[bi];
                    if (idx < boneCount) {
                        const uint64_t bAddr = bonesAddr + uint64_t(idx) * uint64_t(kBoneStride);
                        bRow0 += vk::RawBufferLoad<float4>(bAddr + 0ull, 16) * w;
                        bRow1 += vk::RawBufferLoad<float4>(bAddr + 16ull, 16) * w;
                        bRow2 += vk::RawBufferLoad<float4>(bAddr + 32ull, 16) * w;
                        wSum  += w;
                    }
                }
            }
            if (wSum > 1.0e-4) {
                const float invW = 1.0 / wSum;
                bRow0 *= invW;
                bRow1 *= invW;
                bRow2 *= invW;
                const float4 lp4 = float4(input.pos, 1.0);
                localPos = float3(dot(bRow0, lp4), dot(bRow1, lp4), dot(bRow2, lp4));

                const float3 bc0 = cross(bRow1.xyz, bRow2.xyz);
                const float3 bc1 = cross(bRow2.xyz, bRow0.xyz);
                const float3 bc2 = cross(bRow0.xyz, bRow1.xyz);
                const float  bd  = dot(bRow0.xyz, bc0);
                if (abs(bd) > 1.0e-12) {
                    const float sgn = (bd < 0.0) ? -1.0 : 1.0;
                    localNormal = SafeNormalize(sgn * float3(
                        dot(bc0, input.normal),
                        dot(bc1, input.normal),
                        dot(bc2, input.normal)));
                } else {
                    localNormal = SafeNormalize(float3(
                        dot(bRow0.xyz, input.normal),
                        dot(bRow1.xyz, input.normal),
                        dot(bRow2.xyz, input.normal)));
                }
            }
        }
    }

    const float4 p4 = float4(localPos, 1.0);
    // Instance translation is camera-relative (subtracted in double precision on CPU) so view-space
    // and depth transforms preserve full float32 mantissa precision even at large world coordinates.
    const float3 relPos = float3(
        dot(row0, p4),
        dot(row1, p4),
        dot(row2, p4));
    const float3 cameraPos = LoadFrameFloat4(12u).xyz;
    const float3 worldPos  = relPos + cameraPos;

    // Exact inverse-transpose 3x3 normal transform via cofactors (handles non-uniform & mirrored scale).
    const float3 cof0 = cross(row1.xyz, row2.xyz);
    const float3 cof1 = cross(row2.xyz, row0.xyz);
    const float3 cof2 = cross(row0.xyz, row1.xyz);
    const float  det  = dot(row0.xyz, cof0);
    float3 rawNormal;
    if (abs(det) > 1.0e-12) {
        const float detSign = (det < 0.0) ? -1.0 : 1.0;
        rawNormal = detSign * float3(
            dot(cof0, localNormal),
            dot(cof1, localNormal),
            dot(cof2, localNormal));
    } else {
        rawNormal = float3(
            dot(row0.xyz, localNormal),
            dot(row1.xyz, localNormal),
            dot(row2.xyz, localNormal));
    }
    const float3 worldNormal = SafeNormalize(rawNormal);

    const float4x4 viewMat = LoadFrameMatrix(0u);
    const float4x4 projMat = LoadFrameMatrix(4u);

    // Two-stage view -> clip projection matching WoW DX9 ModelView precision.
    const float4 viewPos4 = mul(float4(relPos, 1.0), viewMat);
    const float3 viewPos  = viewPos4.xyz;
    float4 clipPos = mul(viewPos4, projMat);
    if ((g_push.flags & kPushFlagFlipClipY) != 0u) {
        clipPos.y = -clipPos.y;
    }

    // View-space reflection sphere-map UV for env-mapped M2 layers (texCoordSlot == -1).
    const float3 viewNorm = SafeNormalize(mul(float4(worldNormal, 0.0), viewMat).xyz);
    const float3 refl     = reflect(SafeNormalize(viewPos), viewNorm);
    const float2 envUv    = refl.xy * 0.5 + 0.5;

    VsOut o;
    o.position     = clipPos;
    o.worldPos     = worldPos;
    o.worldNormal  = worldNormal;
    o.uv0          = input.uv0;
    o.uv1          = input.uv1;
    o.envUv        = envUv;
    o.materialBase = meta.x;
    o.batchIndex   = g_push.batchIndex;
    o.viewNormal   = viewNorm;
    o.viewZ        = viewPos.z;
    o.diffuseScale = float((meta.y >> 8u) & 0xFFu) * (1.0 / 255.0);
    const uint fadeAlpha  = meta.y & 0xFFu;
    const uint lodFade    = (meta.y >> 16u) & 0xFFu;
    const uint lodInvert  = (meta.y >> 24u) & 1u;
    const uint lodLevel   = (meta.y >> 25u) & 3u;
    const uint isAnimated = (boneBase != kNoSlot) ? 1u : 0u;
    o.lodMeta         = lodFade | (lodInvert << 8u) | (lodLevel << 9u) | (isAnimated << 11u) | (fadeAlpha << 12u);
    o.texOverrideMeta = meta.z;
    return o;
}

#include "M2Pixel.hlsli"
