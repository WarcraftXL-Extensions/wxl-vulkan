// Internal constants shared across TerrainRenderer translation units.

#pragma once

#include <cstdint>

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"

namespace wxl::vulkan::render::terrain::detail {

    inline constexpr uint64_t kFrameUniformsStride = 512u;

    inline constexpr VkShaderStageFlags kTerrainPushStages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

} // namespace wxl::vulkan::render::terrain::detail
