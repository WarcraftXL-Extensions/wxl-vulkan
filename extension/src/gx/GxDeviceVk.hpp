// The client's CGxDevice without D3D9 (Render.VulkanBackend).
//
// Through the core's wxl.graphics.device service the extension answers GxDevCreate with the engine's own object
// (CGxDevice__NewD3d's size, its base constructor, pools and stream buffers) under a vtable of its own, where every
// slot CGxDeviceD3d gives a D3D9 call is replaced:
//   - DeviceCreate/DeviceSetFormat make the window as the client does, then start the switch (SwitchDisplay: the
//     engine's GPU, a D3D11 display device on it, two shared images with a keyed mutex, the GXST stream);
//   - the GX calls (draws, clears, targets, buffers, textures through their callbacks, shader constants) go into the
//     stream through the GX capture in its direct mode;
//   - ScenePresent ends the frame into the stream and shows the engine's image of that same frame.
// Nothing falls back: a missing floor, device or engine session stops the game with its reason.

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::extension
{
    class HostPort;
}

namespace wxl::vulkan::extension::gx::vkdevice
{
    using FatalFn = void (*)(const char* reason);

    /// The Vulkan plugin's answers (the plugin messages RenderGpuReply and GxSwitchStatus) handled, through @p host, which
    /// the display keeps: it outlives the display. Before the first frame.
    void RegisterMessages(HostPort& host);

    /// The factory registered with wxl.graphics.device (v2), before the client makes its device. @p onFatal stops the game.
    bool InstallFactory(FatalFn onFatal);

    /// The factory withdrawn and the display released if the device is still there.
    void Shutdown();

    /// The switch runs (its display started).
    bool Active();

    /// The next frame written alone as a .gxcap in Logs\captures\<time>\, with the engine's image of it beside
    /// (frame-000-switch.png): Gx.Capture while the switch runs.
    bool ArmKeyframe();

    /// Render.SwitchFramesInFlight (read by the engine when the switch starts) and Render.SwitchShadowAnisotropy (read at
    /// each frame), into the stream's control; a line when they change.
    void SetOptions(int framesInFlight, int shadowAnisotropy);
    /// Render.SwitchCaptureDeltas: what the capture sends of the state and of the pool bytes written; logged
    /// when it changes.
    void SetCaptureDeltas(bool on);

    /// Render.SwitchPipelineWarm (read by the engine when the switch starts), into the stream's control; a line when
    /// it changes.
    void SetPipelineWarm(bool on);

    /// Render.SwitchAlphaTestVariants (read by the engine at each frame), into the stream's control; a line when it
    /// changes.
    void SetAlphaTestVariants(bool on);

    /// Render.SwitchNativePasses: the native passes of wxl.gxnative offered, and the engine told so in the
    /// stream's control (read at each frame); a line when it changes.
    void SetNativePasses(bool on);

    /// Render.SwitchKeyedMutex (read when the switch starts): 1 a shared image with a keyed mutex, 0 a plain one, 2
    /// the keyed mutex except under Wine; a line when it changes.
    void SetKeyedMutex(int mode);

    /// What wxl.gxnative needs of the switch: whether it runs and the passes are on, the client's device, the
    /// back buffer's size and the frames presented.
    struct NativeTarget
    {
        bool     active  = false;  ///< the switch runs (Active) and Render.SwitchNativePasses is on
        void*    device  = nullptr;
        uint32_t width   = 0, height = 0;
        uint32_t presented = 0;
    };
    NativeTarget Native();

    /// Render.SwitchDisplayCheck: the display read at the first frames and at the world's entry; a line when
    /// it changes.
    void SetDisplayCheck(bool on);

    /// The line "gx switch (<when>): ..." since the last one; empty when nothing was shown.
    std::string Roll(const char* when);
}
