// SPDX-License-Identifier: GPL-3.0-or-later
/// Value types of the M2Renderer interface: the draw pass context, the per-instance animation, split-body and tint
/// overrides, and the per-pass draw statistics.

#ifndef WXL_VULKAN_RENDER_M2_M2RENDERERTYPES_HPP
#define WXL_VULKAN_RENDER_M2_M2RENDERERTYPES_HPP

#include <cstdint>

#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/m2/M2LodSelector.hpp"

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::render::m2 {

    /// Render target, camera, lighting, fog, and stencil parameters for one M2 draw pass.
    struct M2DrawContext {
        VkImageView colorView   = VK_NULL_HANDLE;
        VkFormat    colorFormat = VK_FORMAT_B8G8R8A8_UNORM;
        VkImageView depthView   = VK_NULL_HANDLE;
        VkFormat    depthFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        bool        hasStencil  = true;

        VkRect2D   renderArea = {};
        VkViewport viewport   = {};
        VkRect2D   scissor    = {};

        float view[16]     = {}; ///< row-major D3D9 view matrix (p_view = p_world * view)
        float proj[16]     = {}; ///< row-major D3D9 projection matrix
        float cameraPos[3] = {};

        float sunDir[3]       = { 0.35f, 0.45f, 0.82f }; ///< unit vector towards sun
        float sunColor[3]     = { 1.0f, 0.95f, 0.85f };  ///< linear RGB
        float directColor[3]  = { 0.85f, 0.82f, 0.78f }; ///< linear RGB (converted to sRGB if colorsAreLinear)
        float ambientColor[3] = { 0.28f, 0.30f, 0.34f }; ///< linear RGB (converted to sRGB if colorsAreLinear)
        float fogColor[3]     = { 0.55f, 0.65f, 0.78f }; ///< linear or sRGB (controlled by fogColorIsLinear)
        float fogStart        = 0.0f;
        float fogEnd          = 0.0f; ///< <= fogStart disables linear fog
        float fogDensity      = 0.0f;
        float farClip         = 1000.0f;

        bool colorsAreLinear   = true;  ///< true when direct/ambient/sun colors come from linear NENV
        bool fogColorIsLinear  = true;  ///< true when fogColor is linear (false when sRGB from GX / CM2Lighting)
        bool sunDirIsViewSpace = false; ///< true when sunDir is WoW view-space CM2Lighting::m_sunDir (FROM light TO surface)

        uint64_t lightsAddr = 0u; ///< optional BDA to NativePointLight[]
        uint32_t lightCount = 0u;

        uint32_t dummySlot        = core::kNoSlot;
        uint32_t dummySamplerSlot = core::kNoSlot;

        uint32_t stencilRef  = 3u;   ///< kSceneTagM2 (3) or kSceneTagM2 | kSceneTagIndoorBit (0x43)
        bool     flipClipY   = true; ///< true for WoW D3D9 (+Y up) projection into Vulkan (+Y down) NDC
        uint64_t frameSerial = 0u;   ///< monotonic frame counter; resets per-slot bump cursors when changed

        const WXL_HostSchedulerApi* scheduler     = nullptr;
        uint32_t                    animTimeMs    = 0u;
        float                       windDir[3]    = { 1.0f, 0.0f, 0.0f };
        float                       windStrength  = 0.0f;
        bool                        enableAnimLod = true;

        bool        enableLod     = true;
        M2LodConfig lodConfig     = {};
        uint8_t     debugTintMode = 0u; ///< 0 = off, 1 = violet coverage overlay, 2 = LOD/animated color-code

        /// Optional callback resolving a live host GX texture ID to its current bindless image slot.
        uint32_t (*resolveGxTexture)(void* user, uint64_t gxTexId) = nullptr;
        void* resolveGxTextureUser = nullptr;
    };

    /// Per-slot split-body upper animation track and optional Follow-parent skeleton binding.
    struct M2InstanceSplitAnim {
        bool     hasUpperTrack    = false;
        uint32_t upperSeqIndex    = 0u;
        uint32_t upperTimeMs      = 0u;
        uint32_t upperPrevSeqIdx  = 0u;
        uint32_t upperPrevTimeMs  = 0u;
        float    upperBlendWeight = 0.0f;
        uint64_t upperBoneMask[4] = {};
        bool     followParent     = false;
        uint32_t followParentSlot = 0u;
    };

    /// Explicit animation state override for a specific instance slot.
    struct M2InstanceAnimState {
        uint32_t seqIndex         = 0u;
        uint32_t timeMs           = 0u;
        uint32_t prevSeqIndex     = 0u;
        uint32_t prevTimeMs       = 0u;
        float    blendWeight      = 0.0f;
        uint32_t baseSceneTimeMs  = 0u;    ///< scene clock anchor when steadyRate is active
        bool     useCustomTime    = false; ///< false -> drives from M2DrawContext::animTimeMs
        bool     loopSequence     = true;
        bool     steadyRate       = false; ///< advances timeMs at 1x scene clock delta from baseSceneTimeMs
        bool     hasBaseSceneTime = false; ///< true once baseSceneTimeMs has been anchored to a draw pass
        bool     forceEval        = false;
    };

    /// Computes the effective primary sequence timestamp for @p ov at @p sceneTimeMs.
    inline uint32_t EffectiveAnimTimeMs(const M2InstanceAnimState& ov, uint32_t sceneTimeMs) noexcept {
        if (!ov.useCustomTime) {
            return sceneTimeMs;
        }
        if (!ov.steadyRate || !ov.hasBaseSceneTime) {
            return ov.timeMs;
        }
        const int32_t delta = static_cast<int32_t>(sceneTimeMs - ov.baseSceneTimeMs);
        return (delta > 0) ? (ov.timeMs + static_cast<uint32_t>(delta)) : ov.timeMs;
    }

    /// Per-slot diffuse and emissive color tint override matching CM2Model diffuse and emissive color fields.
    struct M2InstanceModelTint {
        float diffuse[3]  = { 1.0f, 1.0f, 1.0f };
        float emissive[3] = { 0.0f, 0.0f, 0.0f };
    };

    /// Per-call diagnostics returned by DrawOpaque() and DrawTransparent().
    struct M2DrawStats {
        uint32_t visibleSlots       = 0u; ///< bits set in visibleBits matching active ready models
        uint32_t pendingInstances   = 0u; ///< bits set whose model is still loading asynchronously
        uint32_t culledInstances    = 0u; ///< rejected by SIMD frustum culling
        uint32_t drawnInstances     = 0u; ///< surviving instances uploaded to GPU
        uint32_t animatedInstances  = 0u; ///< surviving animated instances evaluated via M2AnimationSystem
        uint32_t uploadedBones      = 0u; ///< total BoneMat3x4 matrices uploaded to GPU this pass
        uint32_t indirectDraws      = 0u; ///< draw commands issued
        uint32_t modelsDrawn        = 0u; ///< unique models drawn
        uint32_t lodDraws[4]        = {}; ///< surviving instances by primary LOD level (0..3)
        uint32_t crossFadeInstances = 0u; ///< surviving instances currently in an IGN LOD cross-fade band
    };

} // namespace wxl::vulkan::render::m2

#endif
