/// Attachment classification and world-space transform computation for attached CM2Model instances.

#pragma once

#include <cstdint>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    /// Attachment relationship of a CM2Model instance.
    enum class AttachKind : uint8_t
    {
        Standalone       = 0, ///< Root model in the scene; m_worldTransform is already world-space
        Attached         = 1, ///< Equipment or child attached to a parent bone/attachment slot
        FollowCollection = 2, ///< Root-attached collection whose skeleton copies its parent character's bones
    };

    /// Classifies @p model as Standalone, Attached, or FollowCollection using m_attachParent and attachment flags.
    AttachKind ClassifyModelAttachment(const void* model) noexcept;

    /// Computes the exact world-space row-major C44Matrix for @p model.
    /// For attached models, evaluates m_matrixF4 * m_scene->m_viewInv in double precision.
    /// Returns false if required pointers are null or the resulting affine matrix contains non-finite values.
    bool ComputeModelWorldMatrix(const void* model, AttachKind kind, float (&outC44)[16]) noexcept;

} // namespace wxl::vulkan::extension::gx::nativem2::detail
