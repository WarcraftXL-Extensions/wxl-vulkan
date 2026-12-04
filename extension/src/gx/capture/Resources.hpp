// What the capture sends of the client's shaders, pools and buffers (Shaders.cpp, Pools.cpp). Each call sends a record or
// bytes into the frame's writer once and remembers it (s_shaders, s_pools, s_bufs...); none writes a draw.

#pragma once

#include "gx/capture/CaptureState.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    // Shaders.cpp
    void Shader(const void* shader);

    // Pools.cpp
    void Pool(const void* pool);
    void Data(const void* pool, uint32_t offset, uint32_t size, cap::DataSource source, const void* bytes);
    void PoolBytes(const void* pool);
    void Buffer(const void* buf);
    void ForgetPoolBuffers(uint64_t poolId);
    void ForgetPool(const void* pool, bool knownToHost);
    bool PatchWritten(const void* pool, uint32_t index, uint32_t size, const char* data);
    void MirrorRange(const void* pool, uint32_t begin, uint32_t byteCount, const char* data);
} // namespace wxl::vulkan::extension::gx::capture_internal
