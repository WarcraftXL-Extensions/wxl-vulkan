// The bindless word of a native pass input: the image slot in the low 16 bits, the sampler slot in the high 16 bits.

#pragma once

#include <cstdint>

namespace wxl::vulkan::render::replay::detail {

    inline uint32_t Slot(uint32_t image, uint32_t sampler) { return (image & 0xFFFFu) | ((sampler & 0xFFFFu) << 16); }

} // namespace wxl::vulkan::render::replay::detail
