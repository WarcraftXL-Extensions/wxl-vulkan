// Fixed-size cross-architecture entity commands for x86 terminal -> x64 host world sync.
// No pointers, no bools, no architecture-dependent alignment so the exact struct crosses engine/link rings.

#ifndef WXL_VULKAN_WORLD_COMMANDS_HPP
#define WXL_VULKAN_WORLD_COMMANDS_HPP

#include <cstdint>
#include "wxl/host/protocol/Types.hpp"

namespace wxl::vulkan::world {

    enum class EntityCommandKind : uint32_t {
        None = 0,
        SetTransform,
        SetLocalBounds,
        SetAttachment,
        Detach,
        SetVisibility,
        SetAsset,
        SetPointLight,
        SetAnimProxy,
        Destroy,
    };

    /// Fixed-size 64-byte POD command applied in batch by WorldRegistry::ApplyCommands().
    struct alignas(8) EntityCommand {
        EntityCommandKind kind = EntityCommandKind::None;
        wxl::host::protocol::Handle entity{ 0u };
        uint32_t u0 = 0; ///< parent handle / visibility flags / asset kind / sequenceId / flickerSeed
        uint32_t u1 = 0; ///< attachment slot / lodLevel / timeMs
        uint64_t u64 = 0; ///< assetId (FileDataID or path hash)
        float f[10] = {}; ///< TRS (pos[3], rot[4], scale[3]), bounds (min[3], max[3]), light, anim, fadeAlpha
    };

    static_assert(sizeof(EntityCommand) == 64, "EntityCommand stays one cache line (64 bytes) across x86/x64");
    static_assert(alignof(EntityCommand) == 8);

    inline EntityCommand MakeTransformCmd(wxl::host::protocol::Handle entity,
                                          float px, float py, float pz,
                                          float qx = 0.0f, float qy = 0.0f, float qz = 0.0f, float qw = 1.0f,
                                          float sx = 1.0f, float sy = 1.0f, float sz = 1.0f) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetTransform;
        c.entity = entity;
        c.f[0] = px; c.f[1] = py; c.f[2] = pz;
        c.f[3] = qx; c.f[4] = qy; c.f[5] = qz; c.f[6] = qw;
        c.f[7] = sx; c.f[8] = sy; c.f[9] = sz;
        return c;
    }

    inline EntityCommand MakeLocalBoundsCmd(wxl::host::protocol::Handle entity,
                                            float minX, float minY, float minZ,
                                            float maxX, float maxY, float maxZ) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetLocalBounds;
        c.entity = entity;
        c.f[0] = minX; c.f[1] = minY; c.f[2] = minZ;
        c.f[3] = maxX; c.f[4] = maxY; c.f[5] = maxZ;
        return c;
    }

    inline EntityCommand MakeAttachCmd(wxl::host::protocol::Handle child, wxl::host::protocol::Handle parent,
                                       uint32_t slot, uint8_t followParentBones = 0) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetAttachment;
        c.entity = child;
        c.u0 = parent.value;
        c.u1 = slot;
        c.u64 = followParentBones;
        return c;
    }

    inline EntityCommand MakeDetachCmd(wxl::host::protocol::Handle child) {
        EntityCommand c;
        c.kind = EntityCommandKind::Detach;
        c.entity = child;
        return c;
    }

    inline EntityCommand MakeVisibilityCmd(wxl::host::protocol::Handle entity, uint32_t flags, float fadeAlpha = 1.0f) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetVisibility;
        c.entity = entity;
        c.u0 = flags;
        c.f[0] = fadeAlpha;
        return c;
    }

    inline EntityCommand MakeAssetCmd(wxl::host::protocol::Handle entity, uint64_t assetId, uint32_t kind, uint32_t lodLevel = 0) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetAsset;
        c.entity = entity;
        c.u0 = kind;
        c.u1 = lodLevel;
        c.u64 = assetId;
        return c;
    }

    inline EntityCommand MakePointLightCmd(wxl::host::protocol::Handle entity,
                                           float r, float g, float b, float intensity, float radius,
                                           float att0 = 1.0f, float att1 = 0.0f, float att2 = 0.01f, uint32_t flickerSeed = 0) {
        EntityCommand c;
        c.kind = EntityCommandKind::SetPointLight;
        c.entity = entity;
        c.u0 = flickerSeed;
        c.f[0] = r; c.f[1] = g; c.f[2] = b;
        c.f[3] = intensity;
        c.f[4] = radius;
        c.f[5] = att0; c.f[6] = att1; c.f[7] = att2;
        return c;
    }

    inline EntityCommand MakeDestroyCmd(wxl::host::protocol::Handle entity) {
        EntityCommand c;
        c.kind = EntityCommandKind::Destroy;
        c.entity = entity;
        return c;
    }

} // namespace wxl::vulkan::world

#endif
