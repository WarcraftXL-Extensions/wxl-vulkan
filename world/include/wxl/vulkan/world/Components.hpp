// Core ECS components for world:
// compact, cache-friendly POD structs stored densely in EnTT sparse sets, plus 64-byte aligned
// BoundsSoA arrays synchronized for AVX2/AVX-512 frustum & shadow culling.

#ifndef WXL_VULKAN_WORLD_COMPONENTS_HPP
#define WXL_VULKAN_WORLD_COMPONENTS_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>
#include "wxl/vulkan/world/Entity.hpp"

namespace wxl::vulkan::world {

    /// Local TRS + cached row-major 4x4 world matrix (matching WoW / DirectX row-vector convention: p' = p * M).
    struct Transform {
        float position[3] = { 0.0f, 0.0f, 0.0f };
        float rotation[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; ///< unit quaternion (x, y, z, w)
        float scale[3]    = { 1.0f, 1.0f, 1.0f };
        float world[16]   = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        uint8_t dirty = 1;
    };

    /// Model-space axis-aligned bounding box.
    struct LocalBounds {
        float min[3] = { -0.5f, -0.5f, -0.5f };
        float max[3] = {  0.5f,  0.5f,  0.5f };
    };

    /// World-space axis-aligned bounding box recomputed by WorldRegistry::UpdateWorldTransforms().
    struct WorldBounds {
        float min[3] = { -0.5f, -0.5f, -0.5f };
        float max[3] = {  0.5f,  0.5f,  0.5f };
    };

    /// Parent -> child attachment link (weapons, shoulders, helmets, buckles, 3D cloaks, 3D armor, riders).
    /// WorldRegistry maintains `depth` (1 = child of root, 2 = grandchild, ...) and guarantees cycle freedom.
    struct Attachment {
        EntityHandle parent = kNullEntity;
        uint32_t slot = 0;               ///< WoW attachment id or custom skinned link id
        uint8_t depth = 0;               ///< 0 = detached, 1..kMaxAttachmentDepth = hierarchy depth
        uint8_t followParentBones = 0;   ///< 1 for retail skinned 3D armor / cloak collections
    };

    inline constexpr uint8_t kMaxAttachmentDepth = 8;

    namespace VisibilityBits {
        inline constexpr uint32_t Visible      = 1u << 0;
        inline constexpr uint32_t ShadowCaster = 1u << 1;
        inline constexpr uint32_t Static       = 1u << 2;
        inline constexpr uint32_t Culled       = 1u << 3;
        inline constexpr uint32_t Attached     = 1u << 4;
    }

    struct Visibility {
        uint32_t flags = VisibilityBits::Visible | VisibilityBits::ShadowCaster;
        float fadeAlpha = 1.0f;
    };

    enum class AssetKind : uint8_t {
        None = 0,
        M2,
        Wmo,
        Light,
        Particle,
        Proxy,
    };

    struct AssetRef {
        uint64_t assetId = 0; ///< FileDataID or path hash in systems/assets
        AssetKind kind = AssetKind::None;
        uint8_t lodLevel = 0;
    };

    /// Local point light component (_lgt.wdt lamps, M2 attached lights, spell lights).
    struct PointLight {
        float color[3] = { 1.0f, 1.0f, 1.0f };
        float intensity = 1.0f;
        float radius = 16.0f;
        float attenuation[3] = { 1.0f, 0.0f, 0.01f };
        uint32_t flickerSeed = 0;
    };

    /// Lightweight animation state proxy sent by Wow.exe (consumed by animation/).
    struct AnimProxy {
        uint32_t sequenceId = 0;
        uint32_t timeMs = 0;
        float speed = 1.0f;
        float blendAlpha = 1.0f;
    };

    /// 64-byte aligned allocator for SIMD-ready Structure-of-Arrays buffers (SSE4.2 / AVX2 / AVX-512).
    template <class T, size_t Alignment = 64>
    struct AlignedAllocator {
        using value_type = T;

        AlignedAllocator() noexcept = default;
        template <class U>
        constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

        template <class U>
        struct rebind {
            using other = AlignedAllocator<U, Alignment>;
        };

        [[nodiscard]] T* allocate(size_t n) {
            if (n == 0) return nullptr;
            const size_t bytes = n * sizeof(T);
            const size_t padded = (bytes + Alignment - 1u) & ~(Alignment - 1u);
            void* p = _aligned_malloc(padded, Alignment);
            if (!p) throw std::bad_alloc();
            return static_cast<T*>(p);
        }

        void deallocate(T* p, size_t) noexcept {
            if (p) _aligned_free(p);
        }

        template <class U>
        bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
            return true;
        }
    };

    /// Contiguous 64-byte aligned world AABB arrays synchronized from the ECS for SIMD culling.
    /// Root entities only (attached children inherit visibility from their root so they are never culled at (0,0,0)).
    struct BoundsSoA {
        std::vector<EntityHandle, AlignedAllocator<EntityHandle, 64>> entities;
        std::vector<uint32_t, AlignedAllocator<uint32_t, 64>> flags;
        std::vector<float, AlignedAllocator<float, 64>> minX;
        std::vector<float, AlignedAllocator<float, 64>> minY;
        std::vector<float, AlignedAllocator<float, 64>> minZ;
        std::vector<float, AlignedAllocator<float, 64>> maxX;
        std::vector<float, AlignedAllocator<float, 64>> maxY;
        std::vector<float, AlignedAllocator<float, 64>> maxZ;

        void Clear() {
            entities.clear();
            flags.clear();
            minX.clear();
            minY.clear();
            minZ.clear();
            maxX.clear();
            maxY.clear();
            maxZ.clear();
        }

        void Reserve(size_t n) {
            entities.reserve(n);
            flags.reserve(n);
            minX.reserve(n);
            minY.reserve(n);
            minZ.reserve(n);
            maxX.reserve(n);
            maxY.reserve(n);
            maxZ.reserve(n);
        }

        void Push(EntityHandle e, uint32_t visFlags, const WorldBounds& b) {
            entities.push_back(e);
            flags.push_back(visFlags);
            minX.push_back(b.min[0]);
            minY.push_back(b.min[1]);
            minZ.push_back(b.min[2]);
            maxX.push_back(b.max[0]);
            maxY.push_back(b.max[1]);
            maxZ.push_back(b.max[2]);
        }

        size_t Count() const noexcept {
            return entities.size();
        }
    };

} // namespace wxl::vulkan::world

#endif
