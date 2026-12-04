/// Unlimited-bone M2 skeleton hierarchy solver.
/// Evaluates inline M2 or external M2SkeletonData into model-space Mat4[] and 48-byte GPU BoneMat3x4[],
/// supporting parent-inheritance masks, spherical/cylindrical billboards, procedural transforms, and wind sway.

#ifndef WXL_VULKAN_ANIMATION_M2SKELETONSOLVER_HPP
#define WXL_VULKAN_ANIMATION_M2SKELETONSOLVER_HPP

#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/animation/M2TrackEval.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <cstdint>
#include <span>

namespace wxl::vulkan::animation {

    namespace M2BoneFlag {
        inline constexpr uint32_t IgnoreParentTranslate     = 0x0001u;
        inline constexpr uint32_t IgnoreParentScale         = 0x0002u;
        inline constexpr uint32_t IgnoreParentRotation      = 0x0004u;
        inline constexpr uint32_t SphericalBillboard        = 0x0008u;
        inline constexpr uint32_t CylindricalBillboardLockX = 0x0010u;
        inline constexpr uint32_t CylindricalBillboardLockY = 0x0020u;
        inline constexpr uint32_t CylindricalBillboardLockZ = 0x0040u;
        inline constexpr uint32_t ProceduralTransform       = 0x0080u;
        inline constexpr uint32_t Transformed               = 0x0200u;
        inline constexpr uint32_t Physics                   = 0x0400u;
        inline constexpr uint32_t BillboardMask             = SphericalBillboard | CylindricalBillboardLockX |
                                                              CylindricalBillboardLockY | CylindricalBillboardLockZ;
    } // namespace M2BoneFlag

    /// Per-bone override: either composed procedurally around the pivot (FaceBones 0x80) or
    /// replacing the final model-space bone matrix directly (Follow bone copy for 3D capes/armor).
    struct BoneOverride {
        uint16_t boneIndex = 0u;
        Mat4     transform = Mat4::Identity();
        bool     replace   = false;
    };

    /// World-space wind parameters for procedural foliage/cloth sway.
    struct WindParams {
        float dir[3]    = { 1.0f, 0.0f, 0.0f };
        float strength  = 0.0f; ///< 0 disables wind; typical range [0, 1]
        float timeSec   = 0.0f;
        float gustPhase = 0.0f;
    };

    /// Input bundle for evaluating one M2 instance's skeleton.
    struct SkeletonEvalInput {
        const m2::M2ModelData*    model    = nullptr;
        const m2::M2SkeletonData* skeleton = nullptr; ///< Overrides model's bones/tracks when non-empty
        AnimSampleState               anim;
        bool                          hasSecondaryAnim     = false; ///< Enables split-body secondary sequence sampling
        AnimSampleState               secondaryAnim;                ///< Upper-body sequence state when hasSecondaryAnim is true
        uint64_t                      secondaryBoneMask[4] = {};    ///< Bit i set selects secondaryAnim for bone i (0..255)
        Mat4                          instanceWorld        = Mat4::Identity();
        float                         cameraPos[3]         = { 0.0f, 0.0f, 0.0f };
        float                         cameraRight[3]       = { 1.0f, 0.0f, 0.0f };
        float                         cameraUp[3]          = { 0.0f, 0.0f, 1.0f };
        float                         cameraForward[3]     = { 0.0f, 1.0f, 0.0f };
        std::span<const BoneOverride> overrides;
        WindParams                    wind;
        bool                          enableWindSway = false;
    };

    /// Returns the active bone count for @p model / @p skeleton (0 if neither has bones).
    uint32_t ActiveBoneCount(const m2::M2ModelData* model,
                             const m2::M2SkeletonData* skeleton = nullptr) noexcept;

    /// Evaluates all active bones into model-local Mat4[] (optional if empty) and packed GPU BoneMat3x4[].
    /// Returns the number of bones written. No 64/75-bone limit.
    uint32_t EvaluateSkeleton(const SkeletonEvalInput& in,
                              std::span<Mat4> outModelMats,
                              std::span<BoneMat3x4> outGpuBones) noexcept;

} // namespace wxl::vulkan::animation

#endif
