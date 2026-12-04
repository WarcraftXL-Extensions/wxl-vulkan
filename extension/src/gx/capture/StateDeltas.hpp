// The client's device state and render states as the host holds them read from the client's structures
// into the capture's own layout (BuildState, BuildRenderStates), compared field by field with the host's copy and sent as
// runs (Sync). It does not decide when a draw is written: Draw (CaptureDraws.cpp) calls Sync before each one.

#pragma once

#include "gx/capture/CaptureState.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{

    /// With Render.SwitchCaptureDeltas: the state and the render states compared field by field with what the
    /// host holds, and only what changed written, in the delta format of Writer::Delta (the host reads it unchanged).
    /// Building both whole at each draw (2192 and 2064 bytes) and sending them by blocks of 64 bytes would cost 64 to
    /// 128 bytes for a buffer pointer that changed. In a capture bench these two steps were 923 of the 1515 us of a
    /// frame's draws (with the step timers) when sent by blocks.
    inline bool s_fineDeltas = true;

    /// @p n bytes equal (SSE2, by 16 then 4 then 1).
    inline bool Same(const uint8_t* a, const uint8_t* b, size_t n)
    {
        for (; n >= 16; a += 16, b += 16, n -= 16)
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
                                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)))) != 0xFFFF)
                return false;
        for (; n >= 4; a += 4, b += 4, n -= 4)
        {
            uint32_t x, y;
            std::memcpy(&x, a, 4);
            std::memcpy(&y, b, 4);
            if (x != y) return false;
        }
        for (; n; ++a, ++b, --n)
            if (*a != *b) return false;
        return true;
    }

    void BuildState(const void* device, cap::DeviceState& state);
    void BuildRenderStates(const void* device, cap::RenderState (&states)[cap::kRenderStates]);
    /// The state and the render states of @p device into the stream, as deltas (or whole with s_fineDeltas off).
    void Sync(const void* device, uint64_t* step = nullptr);
} // namespace wxl::vulkan::extension::gx::capture_internal
