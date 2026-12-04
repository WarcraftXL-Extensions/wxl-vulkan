/// Internal GPU layout constants and ABI structs shared across M2Renderer translation units.

#pragma once

#include <cstddef>
#include <cstdint>

#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"

namespace wxl::vulkan::render::m2::detail {

    inline constexpr uint64_t kUniformBlockBytes       = 512u;
    inline constexpr uint32_t kInitialUniformBlocks    = 16u;
    inline constexpr uint32_t kInitialInstances        = 8192u;
    inline constexpr uint32_t kInitialIndirects        = 4096u;
    inline constexpr uint32_t kInitialBones            = 16384u;
    inline constexpr uint32_t kInitialTexOverrides     = 4096u;
    inline constexpr uint32_t kInitialMaterials        = 4096u;
    inline constexpr uint32_t kPushFlagFlipClipY       = 1u << 0;
    inline constexpr uint32_t kFrameFlagHasFog         = 1u << 1;
    inline constexpr uint32_t kFrameFlagViewSun        = 1u << 2;
    inline constexpr uint32_t kFrameFlagDebugTintShift = 3u;

    /// Per-instance/batch evaluated material state read via BDA in M2.hlsl.
    struct alignas(16) M2GpuMaterialState {
        float colorTint[4] = { 1.0f, 1.0f, 1.0f, 1.0f }; ///< rgb = M2Color.rgb * modelTint.diffuse, a = M2Color.a * texWeight
        float uv0Row0[4]   = { 1.0f, 0.0f, 0.0f, 0.0f }; ///< Layer-0 UV transform row 0
        float uv0Row1[4]   = { 0.0f, 1.0f, 0.0f, 0.0f }; ///< Layer-0 UV transform row 1
        float uv1Row0[4]   = { 1.0f, 0.0f, 0.0f, 0.0f }; ///< Layer-1 UV transform row 0
        float uv1Row1[4]   = { 0.0f, 1.0f, 0.0f, 0.0f }; ///< Layer-1 UV transform row 1
        float emissive[4]  = { 0.0f, 0.0f, 0.0f, 0.0f }; ///< rgb = sRGB additive emissive model tint, w = 0
    };
    static_assert(sizeof(M2GpuMaterialState) == 96, "M2GpuMaterialState must match M2.hlsl");
    static_assert(alignof(M2GpuMaterialState) == 16, "M2GpuMaterialState must be 16-byte aligned");
    static_assert(offsetof(M2GpuMaterialState, emissive) == 80);

    struct alignas(16) M2FrameUniforms {
        float    view[16]         = {};
        float    proj[16]         = {};
        float    viewProj[16]     = {};
        float    cameraPos[4]     = {};
        float    sunDir[4]        = {};
        float    sunColor[4]      = {};
        float    directColor[4]   = {};
        float    ambientColor[4]  = {};
        float    fogColor[4]      = {};
        float    fogParams[4]     = {};
        uint64_t lightsAddr       = 0u;
        uint32_t lightCount       = 0u;
        uint32_t flags            = 0u;
        uint64_t bonesAddr        = 0u;
        uint32_t boneCount        = 0u;
        uint32_t padBones         = 0u;
        uint64_t texOverridesAddr = 0u;
        uint32_t texOverrideWords = 0u;
        uint32_t padTexOverrides  = 0u;
        uint64_t materialsAddr    = 0u;
        uint32_t materialCount    = 0u;
        uint32_t padMaterials     = 0u;
    };
    static_assert(sizeof(M2FrameUniforms) == 368, "M2FrameUniforms must match M2.hlsl");
    static_assert(offsetof(M2FrameUniforms, lightsAddr) == 304);
    static_assert(offsetof(M2FrameUniforms, lightCount) == 312);
    static_assert(offsetof(M2FrameUniforms, flags) == 316);
    static_assert(offsetof(M2FrameUniforms, bonesAddr) == 320);
    static_assert(offsetof(M2FrameUniforms, boneCount) == 328);
    static_assert(offsetof(M2FrameUniforms, padBones) == 332);
    static_assert(offsetof(M2FrameUniforms, texOverridesAddr) == 336);
    static_assert(offsetof(M2FrameUniforms, texOverrideWords) == 344);
    static_assert(offsetof(M2FrameUniforms, padTexOverrides) == 348);
    static_assert(offsetof(M2FrameUniforms, materialsAddr) == 352);
    static_assert(offsetof(M2FrameUniforms, materialCount) == 360);
    static_assert(offsetof(M2FrameUniforms, padMaterials) == 364);
    static_assert(sizeof(M2FrameUniforms) <= kUniformBlockBytes);

    struct alignas(16) M2GpuInstance {
        float    worldRow0[4]    = { 1.0f, 0.0f, 0.0f, 0.0f };
        float    worldRow1[4]    = { 0.0f, 1.0f, 0.0f, 0.0f };
        float    worldRow2[4]    = { 0.0f, 0.0f, 1.0f, 0.0f };
        uint32_t materialBase    = core::kNoSlot; // kNoSlot = static defaults; else M2GpuMaterialState[] base index
        uint32_t flagsAndScale   = 0x0000FFFFu;   // bits 0..7=fadeAlpha, 8..15=diffuseScale, 16..23=lodFade, 24=lodInvert, 25..26=lodLevel
        uint32_t texOverrideMeta = core::kNoSlot; // kNoSlot = none; else bits 0..23=base word, 24..31=count
        uint32_t boneBaseOffset  = core::kNoSlot; // kNoSlot (0xFFFFFFFF) = rigid fast path; else BoneMat3x4[] base index
    };
    static_assert(sizeof(M2GpuInstance) == 64, "M2GpuInstance must match M2.hlsl");
    static_assert(offsetof(M2GpuInstance, materialBase) == 48);
    static_assert(offsetof(M2GpuInstance, flagsAndScale) == 52);
    static_assert(offsetof(M2GpuInstance, texOverrideMeta) == 56);
    static_assert(offsetof(M2GpuInstance, boneBaseOffset) == 60);

    struct M2Push {
        uint64_t frameAddr        = 0u;
        uint64_t instanceAddr     = 0u;
        uint64_t batchAddr        = 0u;
        uint32_t batchIndex       = 0u;
        uint32_t dummySlot        = core::kNoSlot;
        uint32_t dummySamplerSlot = core::kNoSlot;
        uint32_t flags            = 0u;
        uint32_t materialSlot     = core::kNoSlot;
        uint32_t pad              = 0u;
    };
    static_assert(sizeof(M2Push) == 48 && sizeof(M2Push) <= core::kPushBytes,
                  "M2Push must match M2.hlsl and fit in core::kPushBytes");

    static_assert(sizeof(M2GpuBatch) == 80);
    static_assert(offsetof(M2GpuBatch, materialFlags) == 16);
    static_assert(offsetof(M2GpuBatch, blendMode) == 18);
    static_assert(offsetof(M2GpuBatch, shaderId) == 20);
    static_assert(offsetof(M2GpuBatch, textureCount) == 24);
    static_assert(offsetof(M2GpuBatch, texCoordSlots) == 32);
    static_assert(offsetof(M2GpuBatch, textureBindlessSlots) == 48);
    static_assert(offsetof(M2GpuBatch, samplerBindlessSlots) == 64);

    static_assert(sizeof(vulkan::m2::M2Vertex) == 48);
    static_assert(offsetof(vulkan::m2::M2Vertex, pos) == 0);
    static_assert(offsetof(vulkan::m2::M2Vertex, boneWeights) == 12);
    static_assert(offsetof(vulkan::m2::M2Vertex, boneIndices) == 16);
    static_assert(offsetof(vulkan::m2::M2Vertex, normal) == 20);
    static_assert(offsetof(vulkan::m2::M2Vertex, uv0) == 32);
    static_assert(offsetof(vulkan::m2::M2Vertex, uv1) == 40);
    static_assert(sizeof(animation::BoneMat3x4) == 48);

    inline bool FormatHasStencil(VkFormat fmt) noexcept {
        return fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
               fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
               fmt == VK_FORMAT_D16_UNORM_S8_UINT;
    }

} // namespace wxl::vulkan::render::m2::detail
