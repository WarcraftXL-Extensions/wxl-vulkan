// Where a frame's bytes go (the writers the capture fills, the live stream the filled part is
// flushed into as the frame goes, the keyframe's file written as its bytes are sent, and the reset between frames.
// It does not decide what a frame holds: the other files write chunks, this one moves them.

#pragma once

#include "gx/capture/CaptureState.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    void KeyOpen();
    void KeyWrite(const void* data, size_t size);
    void KeyAbandon();
    bool LiveStreaming();
    void StreamOut(size_t tallyBytes);
    void StreamDirect(const void* data, size_t size);
    void FlushLivePartial();
    void ResetFrame(bool keepLiveCaches = false);
} // namespace wxl::vulkan::extension::gx::capture_internal
