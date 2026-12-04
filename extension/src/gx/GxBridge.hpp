// The GX stream observer's attachment to the client: when the client has made its device (GxDevCreate
// 0x00681290, inside InitializeGlobal 0x004067F0 at the extension's engine stage), the copy of its vtable is laid on
// it (GxStream.hpp); CGWorldFrame::RenderWorld 0x004FAF90 marks the world's draws; the core's OnFrame rolls the
// interval, OnWorldEnter and OnWorldLeave start one, as wxl-engine-fixes' frame profiler does, so that both count the
// same frames.
//
// Log lines (wxl-core.log, under the extension's name):
//   gx stream: CGxDevice vtable copied on the device <p> at <where>: vptr 0x00A2E718 -> <copy> (84 slots, <n> read
//     their arguments, the others count and jump) | not observed (<why>)
//   gx stream (periodic|world enter|world leave|exit, map <m>|no world, <s> s, <n> frames, ...): ...
//   gx stream slots (...): <slot> <name> <calls per frame>, ...
//   gx stream: stock vtable put back on the device at the exit | the device was already gone

#pragma once

#include <cstdint>

namespace wxl::vulkan::extension::gxbridge
{
    /// Attaches to GxDevCreate and RenderWorld when `streamOn || capture || captureMirror` (Gx.Stream/Gx.Capture/Gx.CaptureMirror).
    bool Install(bool streamOn, bool capture, int captureFrames, bool captureMirror);

    /// The core's OnFrame (the frame's Present): writes the interval and follows live Gx.Capture / Gx.CaptureMirror settings.
    void OnFrame(int intervalSeconds, bool capture, int captureFrames, bool captureMirror);

    void WorldEnter(uint32_t mapId);
    void WorldLeave(uint32_t mapId);

    /// The extension stops: the last interval written, the stock vtable back on the device if it is still alive.
    void Stop();
}
