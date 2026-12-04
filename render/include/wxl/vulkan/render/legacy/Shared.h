// What HLSL and C++ both read: the types the push constant and data structures are written in. A
// structure declared with these types has the same layout on both sides; each one is checked with a
// static_assert on its size in C++.

#ifndef RENDER_SHADERS_SHARED_H
#define RENDER_SHADERS_SHARED_H

#ifdef __cplusplus

#include <cstdint>

namespace wxl::vulkan::render::shaders {
    using uint = uint32_t;
    using uint64 = uint64_t;

    struct float2 {
        float x, y;
    };

    struct float4 {
        float x, y, z, w;
    };

    struct uint4 {
        uint32_t x, y, z, w;
    };
}

#define RENDER_SHADER_BEGIN namespace wxl::vulkan::render::shaders {
#define RENDER_SHADER_END }

#else

#define uint64 uint64_t
#define RENDER_SHADER_BEGIN
#define RENDER_SHADER_END

#endif

#endif
