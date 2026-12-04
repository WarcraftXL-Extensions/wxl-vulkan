/// Attachment classification and world-space transform computation for attached CM2Model instances.

#include "gx/nativem2/NativeM2Attachments.hpp"
#include "gx/nativem2/NativeM2Internal.hpp"

#include <cmath>
#include <cstring>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace
    {
        inline constexpr uint32_t kModelFlagAttachToRoot = 0x40000u;
        inline constexpr uint32_t kFollowAttachmentBase  = 0x5A00u;

        /// Returns true if all 12 affine elements of a WoW row-major C44Matrix are finite.
        bool IsAffineFinite(const float (&m)[16]) noexcept
        {
            return std::isfinite(m[0]) && std::isfinite(m[1]) && std::isfinite(m[2]) &&
                   std::isfinite(m[4]) && std::isfinite(m[5]) && std::isfinite(m[6]) &&
                   std::isfinite(m[8]) && std::isfinite(m[9]) && std::isfinite(m[10]) &&
                   std::isfinite(m[12]) && std::isfinite(m[13]) && std::isfinite(m[14]);
        }
    } // namespace

    AttachKind ClassifyModelAttachment(const void* model) noexcept
    {
        if (!model)
        {
            return AttachKind::Standalone;
        }
        const void* parent = ReadAt<const void*>(model, kModelAttachParentOff);
        if (!parent)
        {
            return AttachKind::Standalone;
        }
        const uint32_t attachId = ReadAt<uint32_t>(model, kModelAttachmentIdOff);
        const uint32_t fFlags   = ReadAt<uint32_t>(model, kModelFFlagsOff);
        if (attachId >= kFollowAttachmentBase && (fFlags & kModelFlagAttachToRoot) != 0u)
        {
            return AttachKind::FollowCollection;
        }
        return AttachKind::Attached;
    }

    bool ComputeModelWorldMatrix(const void* model, AttachKind kind, float (&outC44)[16]) noexcept
    {
        if (!model)
        {
            return false;
        }
        if (kind == AttachKind::Standalone)
        {
            std::memcpy(outC44, static_cast<const uint8_t*>(model) + kModelWorldTransformOff, sizeof(outC44));
            return IsAffineFinite(outC44);
        }

        const void* scene = ReadAt<const void*>(model, kModelSceneOff);
        if (!scene)
        {
            return false;
        }

        // CM2Model::m_matrixF4 holds the final animated view-space matrix (including the entire parent
        // attachment chain); multiplying by CM2Scene::m_viewInv recovers the exact world-space C44Matrix.
        float f4[16]      = {};
        float viewInv[16] = {};
        std::memcpy(f4, static_cast<const uint8_t*>(model) + kModelMatrixF4Off, sizeof(f4));
        std::memcpy(viewInv, static_cast<const uint8_t*>(scene) + kSceneViewInvOff, sizeof(viewInv));

        for (int r = 0; r < 4; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                double sum = 0.0;
                for (int k = 0; k < 4; ++k)
                {
                    sum += static_cast<double>(f4[r * 4 + k]) * static_cast<double>(viewInv[k * 4 + c]);
                }
                outC44[r * 4 + c] = static_cast<float>(sum);
            }
        }
        outC44[3]  = 0.0f;
        outC44[7]  = 0.0f;
        outC44[11] = 0.0f;
        outC44[15] = 1.0f;
        return IsAffineFinite(outC44);
    }

} // namespace wxl::vulkan::extension::gx::nativem2::detail
