// What the capture reads back from D3D9 itself (its own mode, no client callback): a surface's texels, and the render
// targets and default-pool textures the client rendered into, drawn into an atlas and read as ordinary textures.
// It does not run in the switch's direct mode, where the engine holds the targets.

#pragma once

#include "gx/capture/CaptureState.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    bool ReadSurface(IDirect3DDevice9* d3d, IDirect3DSurface9* surface, uint32_t format,
                     std::vector<uint8_t>& out, uint32_t& width, uint32_t& height);
    void ResolvePendingDefaultTextures(IDirect3DDevice9* d3d, FILE* outFile, uint64_t& writtenBytes, bool& writeOk,
                                       wxl::vulkan::extension::gx::capture::LiveWriteFn liveWrite = nullptr, void* liveUser = nullptr);
} // namespace wxl::vulkan::extension::gx::capture_internal
