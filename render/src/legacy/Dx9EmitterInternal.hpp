// Declarations shared by the translator's files (Dx9Emitter.hpp).

#pragma once

#include <cstdint>

#include "wxl/vulkan/render/legacy/Dx9Program.hpp"

namespace wxl::vulkan::render::legacy::detail {

    // The key of a register in the co-issue snapshot (Dx9Registers.cpp).
    uint32_t RegisterKey(const Dx9Register& reg);

} // namespace wxl::vulkan::render::legacy::detail
