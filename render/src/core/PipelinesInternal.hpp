// Declarations shared by the pipelines' files (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "wxl/vulkan/render/core/Pipelines.hpp"

namespace wxl::vulkan::render::core::detail {

    // Point, line and triangle topologies form the three classes a pipeline is made for (PipelinesKeys.cpp).
    uint32_t TopologyClass(VkPrimitiveTopology topology);

    // A whole file read into bytes; false when it cannot be opened (Pipelines.cpp).
    bool ReadFile(const std::string& path, std::vector<uint8_t>& bytes);

} // namespace wxl::vulkan::render::core::detail
