// 32-bit generational entity handles matching wxl::host::protocol::Handle bit for bit:
// EnTT's default entt::entity uses 20 bits of index + 12 bits of version, identical to
// wxl::host::protocol::kHandleIndexBits / kHandleGenerationBits. Entity slot 0 is reserved by WorldRegistry
// so wxl::host::protocol::Handle{0} is strictly the null handle.

#ifndef WXL_VULKAN_WORLD_ENTITY_HPP
#define WXL_VULKAN_WORLD_ENTITY_HPP

#include <cstdint>
#include <entt/entt.hpp>
#include "wxl/host/protocol/Types.hpp"

namespace wxl::vulkan::world {

    using EntityHandle = wxl::host::protocol::Handle;

    inline constexpr EntityHandle kNullEntity{ 0u };

    static_assert(sizeof(entt::entity) == sizeof(EntityHandle), "entt::entity must be 32-bit");
    static_assert(entt::entt_traits<entt::entity>::entity_mask == ((1u << wxl::host::protocol::kHandleIndexBits) - 1u),
                  "EnTT index bits must match wxl::host::protocol::Handle (20 bits)");
    static_assert(entt::entt_traits<entt::entity>::version_mask == ((1u << wxl::host::protocol::kHandleGenerationBits) - 1u),
                  "EnTT version bits must match wxl::host::protocol::Handle (12 bits)");

    inline constexpr bool IsNull(EntityHandle h) noexcept {
        return h.value == 0u;
    }

    inline constexpr bool operator==(EntityHandle a, EntityHandle b) noexcept {
        return a.value == b.value;
    }

    inline constexpr bool operator!=(EntityHandle a, EntityHandle b) noexcept {
        return a.value != b.value;
    }

    inline constexpr uint32_t HandleIndex(EntityHandle h) noexcept {
        return h.value & entt::entt_traits<entt::entity>::entity_mask;
    }

    inline constexpr uint32_t HandleGeneration(EntityHandle h) noexcept {
        return (h.value >> wxl::host::protocol::kHandleIndexBits) & entt::entt_traits<entt::entity>::version_mask;
    }

    inline constexpr entt::entity ToEntt(EntityHandle h) noexcept {
        return h.value == 0u ? entt::null : static_cast<entt::entity>(h.value);
    }

    inline constexpr EntityHandle FromEntt(entt::entity e) noexcept {
        return e == entt::null ? kNullEntity : EntityHandle{ static_cast<uint32_t>(e) };
    }

} // namespace wxl::vulkan::world

#endif
