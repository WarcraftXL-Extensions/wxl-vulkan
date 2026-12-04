// Settings of the GX observer and of the GX capture.
// Stream is read once at launch; Capture, CaptureFrames and CaptureMirror are followed live.

#pragma once

#include <wxl/Annotate.hpp>

struct WXL_SETTINGS("Gx") GxSettings
{
    /// Observes the CGxDevice vtable (84 slots) without changing the rendering.
    WXL_SETTING() bool Stream = true;

    /// Seconds between two "gx stream (periodic, ...)" lines.
    WXL_SETTING(range(5, 3600)) int StreamInterval = 60;

    /// Arms a GX capture (.gxcap + D3D9 PNG) on the next frames (the on/off switch is followed live).
    WXL_SETTING() bool Capture = false;

    /// Number of consecutive frames captured per session.
    WXL_SETTING(range(1, 30)) int CaptureFrames = 1;

    /// Mirrors the dynamic and stream pools from the launch on, to get complete captures.
    WXL_SETTING() bool CaptureMirror = false;

    /// Switch timers time one draw in this many and scale the figure (1: every draw); the log says the base. Read at
    /// the start.
    WXL_SETTING(range(1, 64)) int TimingSample = 8;
};
