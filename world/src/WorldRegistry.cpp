// WorldRegistry implementation.

#include "wxl/vulkan/world/WorldRegistry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::world {

    namespace {

        /// Builds a row-major 4x4 TRS matrix (row-vector convention: p' = p * M).
        void ComposeTrs(const float pos[3], const float q[4], const float s[3], float out[16]) noexcept {
            const float x = q[0], y = q[1], z = q[2], w = q[3];
            const float lenSq = x * x + y * y + z * z + w * w;
            float nx = 0.0f, ny = 0.0f, nz = 0.0f, nw = 1.0f;
            if (lenSq > 1.0e-12f) {
                const float inv = 1.0f / std::sqrt(lenSq);
                nx = x * inv;
                ny = y * inv;
                nz = z * inv;
                nw = w * inv;
            }

            const float xx = nx * nx, yy = ny * ny, zz = nz * nz;
            const float xy = nx * ny, xz = nx * nz, yz = ny * nz;
            const float wx = nw * nx, wy = nw * ny, wz = nw * nz;

            // Row 0 (X basis scaled by s[0])
            out[0]  = (1.0f - 2.0f * (yy + zz)) * s[0];
            out[1]  = (2.0f * (xy + wz)) * s[0];
            out[2]  = (2.0f * (xz - wy)) * s[0];
            out[3]  = 0.0f;

            // Row 1 (Y basis scaled by s[1])
            out[4]  = (2.0f * (xy - wz)) * s[1];
            out[5]  = (1.0f - 2.0f * (xx + zz)) * s[1];
            out[6]  = (2.0f * (yz + wx)) * s[1];
            out[7]  = 0.0f;

            // Row 2 (Z basis scaled by s[2])
            out[8]  = (2.0f * (xz + wy)) * s[2];
            out[9]  = (2.0f * (yz - wx)) * s[2];
            out[10] = (1.0f - 2.0f * (xx + yy)) * s[2];
            out[11] = 0.0f;

            // Row 3 (Translation)
            out[12] = pos[0];
            out[13] = pos[1];
            out[14] = pos[2];
            out[15] = 1.0f;
        }

        /// Row-major matrix multiply: out = a * b (row-vector p * (local * parent)).
        void Mul4x4(const float a[16], const float b[16], float out[16]) noexcept {
            for (int r = 0; r < 4; ++r) {
                const float a0 = a[r * 4 + 0];
                const float a1 = a[r * 4 + 1];
                const float a2 = a[r * 4 + 2];
                const float a3 = a[r * 4 + 3];
                out[r * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8]  + a3 * b[12];
                out[r * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9]  + a3 * b[13];
                out[r * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10] + a3 * b[14];
                out[r * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3 * b[15];
            }
        }

        /// Transforms a local AABB by a row-major affine matrix using the Arvo center/extent method (18 muls, exact).
        void TransformBounds(const LocalBounds& lb, const float m[16], WorldBounds& out) noexcept {
            const float cx = 0.5f * (lb.min[0] + lb.max[0]);
            const float cy = 0.5f * (lb.min[1] + lb.max[1]);
            const float cz = 0.5f * (lb.min[2] + lb.max[2]);
            const float ex = 0.5f * (lb.max[0] - lb.min[0]);
            const float ey = 0.5f * (lb.max[1] - lb.min[1]);
            const float ez = 0.5f * (lb.max[2] - lb.min[2]);

            for (int a = 0; a < 3; ++a) {
                const float wc = cx * m[a] + cy * m[4 + a] + cz * m[8 + a] + m[12 + a];
                const float we = std::abs(m[a]) * ex + std::abs(m[4 + a]) * ey + std::abs(m[8 + a]) * ez;
                out.min[a] = wc - we;
                out.max[a] = wc + we;
            }
        }

    } // namespace

    WorldRegistry::WorldRegistry() {
        // Reserve entity slot 0 forever so wxl::host::protocol::Handle{0} can never collide with a live entity.
        m_sentinel = m_registry.create();
    }

    void WorldRegistry::Reserve(uint32_t count) {
        m_boundsSoA.Reserve(count);
    }

    EntityHandle WorldRegistry::Create() {
        const entt::entity e = m_registry.create();
        m_registry.emplace<Transform>(e);
        m_registry.emplace<Visibility>(e);
        ++m_aliveCount;
        return FromEntt(e);
    }

    bool WorldRegistry::Alive(EntityHandle entity) const noexcept {
        if (IsNull(entity)) {
            return false;
        }
        const entt::entity e = ToEntt(entity);
        return e != m_sentinel && m_registry.valid(e);
    }

    uint32_t WorldRegistry::AliveCount() const noexcept {
        return m_aliveCount;
    }

    bool WorldRegistry::Destroy(EntityHandle entity) {
        if (!Alive(entity)) {
            return false;
        }

        // Detach any live children pointing to this entity so no dangling parent handle survives.
        std::vector<EntityHandle> detachedChildren;
        auto attachView = m_registry.view<Attachment>();
        for (const entt::entity childEnt : attachView) {
            auto& att = attachView.get<Attachment>(childEnt);
            if (att.parent == entity) {
                detachedChildren.push_back(FromEntt(childEnt));
            }
        }
        for (EntityHandle child : detachedChildren) {
            Detach(child);
        }

        m_registry.destroy(ToEntt(entity));
        --m_aliveCount;
        return true;
    }

    bool WorldRegistry::SetTransform(EntityHandle entity, const float pos[3], const float rotQuat[4], const float scale[3]) {
        Transform* t = TryGet<Transform>(entity);
        if (!t) return false;
        t->position[0] = pos[0]; t->position[1] = pos[1]; t->position[2] = pos[2];
        t->rotation[0] = rotQuat[0]; t->rotation[1] = rotQuat[1]; t->rotation[2] = rotQuat[2]; t->rotation[3] = rotQuat[3];
        t->scale[0] = scale[0]; t->scale[1] = scale[1]; t->scale[2] = scale[2];
        t->dirty = 1;
        return true;
    }

    bool WorldRegistry::SetLocalBounds(EntityHandle entity, const float min[3], const float max[3]) {
        if (!Alive(entity)) return false;
        const entt::entity e = ToEntt(entity);
        auto& lb = m_registry.emplace_or_replace<LocalBounds>(e);
        lb.min[0] = min[0]; lb.min[1] = min[1]; lb.min[2] = min[2];
        lb.max[0] = max[0]; lb.max[1] = max[1]; lb.max[2] = max[2];
        if (!m_registry.all_of<WorldBounds>(e)) {
            m_registry.emplace<WorldBounds>(e);
        }
        if (auto* t = m_registry.try_get<Transform>(e)) {
            t->dirty = 1;
        }
        return true;
    }

    bool WorldRegistry::WouldCreateCycle(EntityHandle child, EntityHandle candidateParent) const noexcept {
        EntityHandle cur = candidateParent;
        for (uint8_t step = 0; step <= kMaxAttachmentDepth + 1u; ++step) {
            if (IsNull(cur)) return false;
            if (cur == child) return true;
            const Attachment* att = TryGet<Attachment>(cur);
            if (!att) return false;
            cur = att->parent;
        }
        return true;
    }

    uint8_t WorldRegistry::ComputeDepth(EntityHandle parent) const noexcept {
        uint8_t depth = 1;
        EntityHandle cur = parent;
        while (!IsNull(cur) && depth <= kMaxAttachmentDepth) {
            const Attachment* att = TryGet<Attachment>(cur);
            if (!att || IsNull(att->parent)) {
                break;
            }
            cur = att->parent;
            ++depth;
        }
        return depth;
    }

    void WorldRegistry::RefreshChildDepths(EntityHandle root) {
        // Recompute depth for all descendants after a reparent/detach (depths are bounded by kMaxAttachmentDepth).
        auto view = m_registry.view<Attachment>();
        bool changed = true;
        uint8_t guard = 0;
        while (changed && guard++ <= kMaxAttachmentDepth) {
            changed = false;
            for (const entt::entity e : view) {
                auto& att = view.get<Attachment>(e);
                if (IsNull(att.parent)) continue;
                const uint8_t d = ComputeDepth(att.parent);
                if (att.depth != d) {
                    att.depth = d;
                    changed = true;
                    if (auto* t = m_registry.try_get<Transform>(e)) {
                        t->dirty = 1;
                    }
                }
            }
        }
        (void)root;
    }

    bool WorldRegistry::SetAttachment(EntityHandle child, EntityHandle parent, uint32_t slot, bool followParentBones) {
        if (!Alive(child) || !Alive(parent) || child == parent) {
            return false;
        }
        if (WouldCreateCycle(child, parent)) {
            return false;
        }
        const uint8_t depth = ComputeDepth(parent);
        if (depth > kMaxAttachmentDepth) {
            return false;
        }

        const entt::entity childEnt = ToEntt(child);
        auto& att = m_registry.emplace_or_replace<Attachment>(childEnt);
        att.parent = parent;
        att.slot = slot;
        att.depth = depth;
        att.followParentBones = followParentBones ? 1u : 0u;

        if (auto* vis = m_registry.try_get<Visibility>(childEnt)) {
            vis->flags |= VisibilityBits::Attached;
        }
        if (auto* t = m_registry.try_get<Transform>(childEnt)) {
            t->dirty = 1;
        }
        RefreshChildDepths(child);
        return true;
    }

    bool WorldRegistry::Detach(EntityHandle child) {
        if (!Alive(child)) return false;
        const entt::entity childEnt = ToEntt(child);
        m_registry.remove<Attachment>(childEnt);
        if (auto* vis = m_registry.try_get<Visibility>(childEnt)) {
            vis->flags &= ~VisibilityBits::Attached;
        }
        if (auto* t = m_registry.try_get<Transform>(childEnt)) {
            t->dirty = 1;
        }
        RefreshChildDepths(child);
        return true;
    }

    bool WorldRegistry::SetVisibility(EntityHandle entity, uint32_t flags, float fadeAlpha) {
        Visibility* v = TryGet<Visibility>(entity);
        if (!v) return false;
        const bool attached = m_registry.all_of<Attachment>(ToEntt(entity));
        v->flags = attached ? (flags | VisibilityBits::Attached) : (flags & ~VisibilityBits::Attached);
        v->fadeAlpha = fadeAlpha;
        return true;
    }

    bool WorldRegistry::SetAsset(EntityHandle entity, uint64_t assetId, AssetKind kind, uint8_t lodLevel) {
        if (!Alive(entity)) return false;
        auto& ref = m_registry.emplace_or_replace<AssetRef>(ToEntt(entity));
        ref.assetId = assetId;
        ref.kind = kind;
        ref.lodLevel = lodLevel;
        return true;
    }

    bool WorldRegistry::SetPointLight(EntityHandle entity, const PointLight& light) {
        if (!Alive(entity)) return false;
        m_registry.emplace_or_replace<PointLight>(ToEntt(entity), light);
        return true;
    }

    bool WorldRegistry::SetAnimProxy(EntityHandle entity, const AnimProxy& anim) {
        if (!Alive(entity)) return false;
        m_registry.emplace_or_replace<AnimProxy>(ToEntt(entity), anim);
        return true;
    }

    uint32_t WorldRegistry::ApplyCommands(std::span<const EntityCommand> commands) {
        uint32_t applied = 0;
        for (const EntityCommand& cmd : commands) {
            bool ok = false;
            switch (cmd.kind) {
                case EntityCommandKind::None:
                    break;
                case EntityCommandKind::SetTransform: {
                    const float pos[3]   = { cmd.f[0], cmd.f[1], cmd.f[2] };
                    const float rot[4]   = { cmd.f[3], cmd.f[4], cmd.f[5], cmd.f[6] };
                    const float scale[3] = { cmd.f[7], cmd.f[8], cmd.f[9] };
                    ok = SetTransform(cmd.entity, pos, rot, scale);
                    break;
                }
                case EntityCommandKind::SetLocalBounds: {
                    const float mn[3] = { cmd.f[0], cmd.f[1], cmd.f[2] };
                    const float mx[3] = { cmd.f[3], cmd.f[4], cmd.f[5] };
                    ok = SetLocalBounds(cmd.entity, mn, mx);
                    break;
                }
                case EntityCommandKind::SetAttachment:
                    ok = SetAttachment(cmd.entity, EntityHandle{ cmd.u0 }, cmd.u1, cmd.u64 != 0);
                    break;
                case EntityCommandKind::Detach:
                    ok = Detach(cmd.entity);
                    break;
                case EntityCommandKind::SetVisibility:
                    ok = SetVisibility(cmd.entity, cmd.u0, cmd.f[0]);
                    break;
                case EntityCommandKind::SetAsset:
                    ok = SetAsset(cmd.entity, cmd.u64, static_cast<AssetKind>(cmd.u0), static_cast<uint8_t>(cmd.u1));
                    break;
                case EntityCommandKind::SetPointLight: {
                    PointLight pl;
                    pl.color[0] = cmd.f[0]; pl.color[1] = cmd.f[1]; pl.color[2] = cmd.f[2];
                    pl.intensity = cmd.f[3];
                    pl.radius = cmd.f[4];
                    pl.attenuation[0] = cmd.f[5]; pl.attenuation[1] = cmd.f[6]; pl.attenuation[2] = cmd.f[7];
                    pl.flickerSeed = cmd.u0;
                    ok = SetPointLight(cmd.entity, pl);
                    break;
                }
                case EntityCommandKind::SetAnimProxy: {
                    AnimProxy ap;
                    ap.sequenceId = cmd.u0;
                    ap.timeMs = cmd.u1;
                    ap.speed = cmd.f[0];
                    ap.blendAlpha = cmd.f[1];
                    ok = SetAnimProxy(cmd.entity, ap);
                    break;
                }
                case EntityCommandKind::Destroy:
                    ok = Destroy(cmd.entity);
                    break;
            }
            if (ok) {
                ++applied;
            }
        }
        return applied;
    }

    WorldUpdateStats WorldRegistry::UpdateWorldTransforms(bool rebuildBoundsSoA) {
        WorldUpdateStats stats;

        // Pass 0: update all root entities (entities without Attachment).
        auto rootView = m_registry.view<Transform>(entt::exclude<Attachment>);
        for (const entt::entity e : rootView) {
            if (e == m_sentinel) continue;
            auto& t = rootView.get<Transform>(e);
            if (!t.dirty) continue;
            ComposeTrs(t.position, t.rotation, t.scale, t.world);
            t.dirty = 0;
            if (auto* lb = m_registry.try_get<LocalBounds>(e)) {
                auto& wb = m_registry.get_or_emplace<WorldBounds>(e);
                TransformBounds(*lb, t.world, wb);
            }
            ++stats.rootsUpdated;
        }

        // Bucket attached entities by depth 1..kMaxAttachmentDepth so every parent's world matrix
        // is guaranteed up to date before its children compute local * parent.world.
        std::array<std::vector<entt::entity>, kMaxAttachmentDepth + 1u> buckets;
        auto attachView = m_registry.view<Transform, Attachment>();
        for (const entt::entity e : attachView) {
            const auto& att = attachView.get<Attachment>(e);
            if (att.depth >= 1u && att.depth <= kMaxAttachmentDepth) {
                buckets[att.depth].push_back(e);
                if (att.depth > stats.maxDepthSeen) {
                    stats.maxDepthSeen = att.depth;
                }
            }
        }

        for (uint8_t depth = 1u; depth <= stats.maxDepthSeen; ++depth) {
            for (const entt::entity e : buckets[depth]) {
                auto& t = attachView.get<Transform>(e);
                const auto& att = attachView.get<Attachment>(e);
                const Transform* parentT = TryGet<Transform>(att.parent);
                if (!parentT) continue;

                float local[16];
                ComposeTrs(t.position, t.rotation, t.scale, local);
                Mul4x4(local, parentT->world, t.world);
                t.dirty = 0;

                if (auto* lb = m_registry.try_get<LocalBounds>(e)) {
                    auto& wb = m_registry.get_or_emplace<WorldBounds>(e);
                    TransformBounds(*lb, t.world, wb);
                }
                ++stats.attachedUpdated;
            }
        }

        // Rebuild contiguous 64-byte aligned BoundsSoA for root entities only (attached children inherit
        // visibility from their root, preventing shadow/frustum culling bugs at local (0,0,0)).
        if (rebuildBoundsSoA) {
            m_boundsSoA.Clear();
            auto boundsView = m_registry.view<WorldBounds, Visibility>(entt::exclude<Attachment>);
            for (const entt::entity e : boundsView) {
                if (e == m_sentinel) continue;
                m_boundsSoA.Push(FromEntt(e), boundsView.get<Visibility>(e).flags, boundsView.get<WorldBounds>(e));
            }
            stats.boundsSynced = static_cast<uint32_t>(m_boundsSoA.Count());
        }

        return stats;
    }

} // namespace wxl::vulkan::world
