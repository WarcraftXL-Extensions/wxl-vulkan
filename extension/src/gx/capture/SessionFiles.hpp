// The files of a capture session on disk: the session's folder, the back buffer's PNG, and the keyframe's .gxcap header.
// It does not write the frame's chunks (FrameStream.hpp) or decide when a session starts (CaptureSession.cpp).

#pragma once

#include "gx/capture/CaptureState.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    bool Shot(IDirect3DDevice9* d3d);
    std::string MakeSessionFolder();
    /// The keyframe's chunks as a .gxcap of their own (the file header first, as Present writes it for a capture).
    void WriteKeyframe(const void* device, uint32_t liveFrame, uint32_t w, uint32_t h);
} // namespace wxl::vulkan::extension::gx::capture_internal
