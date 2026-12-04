// EnTT-backed world ECS registry:
// manages 32-bit generational entity handles (Handle{0} strictly null), parent->child Attachment
// hierarchies with cycle protection, depth-ordered transform & world-bounds propagation, 64-byte
// aligned BoundsSoA output for SIMD culling, and batched x86->x64 command ingestion.

#ifndef WXL_VULKAN_WORLD_WORLDREGISTRY_HPP
#define WXL_VULKAN_WORLD_WORLDREGISTRY_HPP

#include <cstdint>
#include <span>
#include <entt/entt.hpp>
#include "wxl/vulkan/world/Commands.hpp"
#include "wxl/vulkan/world/Components.hpp"
#include "wxl/vulkan/world/Entity.hpp"

namespace wxl::vulkan::world {

    struct WorldUpdateStats {
        uint32_t rootsUpdated = 0;
        uint32_t attachedUpdated = 0;
        uint32_t boundsSynced = 0;
        uint8_t maxDepthSeen = 0;
    };

    class WorldRegistry {
        public:
        WorldRegistry();
        ~WorldRegistry() = default;

        WorldRegistry(const WorldRegistry&) = delete;
        WorldRegistry& operator=(const WorldRegistry&) = delete;

        /// Pre-allocates entity storage for @p count entities.
        void Reserve(uint32_t count);

        /// Creates a new entity with default Transform and Visibility components. Never returns kNullEntity.
        EntityHandle Create();

        /// Destroys @p entity if alive. Any direct children are detached cleanly (and marked dirty).
        /// Returns false if @p entity was null or already destroyed/stale.
        bool Destroy(EntityHandle entity);

        /// True iff @p entity is non-null, non-sentinel, and its generation matches the live slot.
        bool Alive(EntityHandle entity) const noexcept;

        /// Number of live user entities (excludes the internal null sentinel).
        uint32_t AliveCount() const noexcept;

        /// Sets local TRS on @p entity and marks its world transform dirty.
        bool SetTransform(EntityHandle entity,
                          const float pos[3],
                          const float rotQuat[4],
                          const float scale[3]);

        /// Sets or updates model-space bounds on @p entity.
        bool SetLocalBounds(EntityHandle entity, const float min[3], const float max[3]);

        /// Attaches @p child to @p parent at @p slot. Rejects self-attachment, cycles, dead handles,
        /// and chains exceeding kMaxAttachmentDepth.
        bool SetAttachment(EntityHandle child, EntityHandle parent, uint32_t slot, bool followParentBones = false);

        /// Detaches @p child from its parent (no-op returning true if alive and already detached).
        bool Detach(EntityHandle child);

        /// Updates Visibility component on @p entity.
        bool SetVisibility(EntityHandle entity, uint32_t flags, float fadeAlpha = 1.0f);

        /// Attaches or updates AssetRef on @p entity.
        bool SetAsset(EntityHandle entity, uint64_t assetId, AssetKind kind, uint8_t lodLevel = 0);

        /// Attaches or updates PointLight on @p entity.
        bool SetPointLight(EntityHandle entity, const PointLight& light);

        /// Attaches or updates AnimProxy on @p entity.
        bool SetAnimProxy(EntityHandle entity, const AnimProxy& anim);

        /// Applies a batch of fixed-size commands from the terminal ring. Returns count of valid commands applied.
        uint32_t ApplyCommands(std::span<const EntityCommand> commands);

        /// Propagates transforms in strict parent -> child depth order (roots first, then depth 1..kMaxAttachmentDepth),
        /// recomputes WorldBounds, and rebuilds the 64-byte aligned BoundsSoA table for SIMD culling.
        WorldUpdateStats UpdateWorldTransforms(bool rebuildBoundsSoA = true);

        /// Direct typed component accessors (null when entity is dead or lacks the component).
        template <class T>
        const T* TryGet(EntityHandle entity) const {
            if (!Alive(entity)) return nullptr;
            return m_registry.try_get<T>(ToEntt(entity));
        }

        template <class T>
        T* TryGet(EntityHandle entity) {
            if (!Alive(entity)) return nullptr;
            return m_registry.try_get<T>(ToEntt(entity));
        }

        const BoundsSoA& CullBounds() const noexcept {
            return m_boundsSoA;
        }

        entt::registry& Raw() noexcept {
            return m_registry;
        }

        const entt::registry& Raw() const noexcept {
            return m_registry;
        }

        private:
        uint8_t ComputeDepth(EntityHandle parent) const noexcept;
        bool WouldCreateCycle(EntityHandle child, EntityHandle candidateParent) const noexcept;
        void RefreshChildDepths(EntityHandle root);

        entt::registry m_registry;
        entt::entity m_sentinel = entt::null; ///< permanently reserves index 0 so Handle{0} is strictly null
        uint32_t m_aliveCount = 0;
        BoundsSoA m_boundsSoA;
    };

} // namespace wxl::vulkan::world

#endif
