// SPDX-License-Identifier: GPL-3.0-or-later
// Declarations shared by both stages of the M2 program (M2.hlsl): buffer strides and flags, specialization
// constants, push constants, bindless bindings, the stage interface structs, and the frame and unpack helpers.

static const uint  kNoSlot            = 0xFFFFFFFFu;
static const uint  kInstStride        = 64u;
static const uint  kBatchStride       = 80u;
static const uint  kBoneStride        = 48u;
static const uint  kMaterialStride    = 96u;
static const uint  kPointLightStride  = 48u;
static const uint  kMaxPointLights    = 64u;
static const uint  kPushFlagFlipClipY       = 1u << 0;
static const uint  kFrameFlagHasFog         = 1u << 1;
static const uint  kFrameFlagViewSun        = 1u << 2;
static const uint  kFrameFlagDebugTintShift = 3u;
static const uint  kMatFlagUnlit            = 0x01u;
static const uint  kMatFlagUnfogged         = 0x02u;
static const float kAlphaKeyRef             = 224.0 / 255.0; // WoW CM2SceneRender EGxBlend_AlphaKey (0xE0 / 255)

// Specialization constants:
//   kAlphaTest   : 0 = Opaque (zero discard -> hardware Early-Z), 1 = AlphaKey cutout / IGN dissolve.
//   kTransparent : 0 = Opaque/AlphaKey pass (alpha output 1.0), 1 = Sorted transparent pass (blendMode 2..6).
[[vk::constant_id(0)]] const uint kAlphaTest   = 0u;
[[vk::constant_id(1)]] const uint kTransparent = 0u;

struct M2Push {
    uint64_t frameAddr;        // BDA to M2FrameUniforms
    uint64_t instanceAddr;     // BDA to this model's M2GpuInstance[0]
    uint64_t batchAddr;        // BDA to GpuM2Model::batchBuffer (M2GpuBatch[0])
    uint32_t batchIndex;       // index into batchAddr
    uint32_t dummySlot;        // fallback white bindless texture slot
    uint32_t dummySamplerSlot; // fallback bindless sampler slot
    uint32_t flags;            // bit 0 = flipClipY
    uint32_t materialSlot;     // local slot added to instance materialBase (kNoSlot = static defaults)
    uint32_t pad;
};

[[vk::push_constant]] M2Push       g_push;
[[vk::binding(0, 0)]] Texture2D    g_textures[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];

struct VsIn {
    [[vk::location(0)]] float3 pos         : POSITION;
    [[vk::location(1)]] float3 normal      : NORMAL;
    [[vk::location(2)]] float2 uv0         : TEXCOORD0;
    [[vk::location(3)]] float2 uv1         : TEXCOORD1;
    [[vk::location(4)]] float4 boneWeights : BLENDWEIGHT;
    [[vk::location(5)]] uint4  boneIndices : BLENDINDICES;
};

struct VsOut {
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv0         : TEXCOORD2;
    float2 uv1         : TEXCOORD3;
    float2 envUv       : TEXCOORD4;
    nointerpolation uint materialBase : TEXCOORD5;
    nointerpolation uint batchIndex   : TEXCOORD6;
    float3 viewNormal  : TEXCOORD7;
    float  viewZ       : TEXCOORD8;
    nointerpolation float diffuseScale : TEXCOORD9;
    nointerpolation uint  lodMeta      : TEXCOORD10; // bits 0..7=lodFade, 8=lodInvert, 9..10=lodLevel, 11=isAnimated, 12..19=fadeAlpha
    nointerpolation uint  texOverrideMeta : TEXCOORD11; // kNoSlot = none; else bits 0..23=base word, 24..31=count
};

float4 LoadFrameFloat4(uint row) {
    return vk::RawBufferLoad<float4>(g_push.frameAddr + uint64_t(row) * 16ull, 16);
}

float4x4 LoadFrameMatrix(uint firstRow) {
    return float4x4(
        LoadFrameFloat4(firstRow + 0u),
        LoadFrameFloat4(firstRow + 1u),
        LoadFrameFloat4(firstRow + 2u),
        LoadFrameFloat4(firstRow + 3u));
}

float3 SafeNormalize(float3 v) {
    const float lenSq = dot(v, v);
    return (lenSq > 1.0e-12) ? (v * rsqrt(lenSq)) : float3(0.0, 0.0, 1.0);
}

float4 UnpackRgba8(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)) * (1.0 / 255.0);
}

int UnpackI16Lo(uint w) {
    return int(w << 16u) >> 16;
}

int UnpackI16Hi(uint w) {
    return int(w) >> 16;
}

float3 LinearToSrgb(float3 c) {
    c = max(c, float3(0.0, 0.0, 0.0));
    const float3 lo = c * 12.92;
    const float3 hi = 1.055 * pow(c, float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return select(c <= 0.0031308, lo, hi);
}
