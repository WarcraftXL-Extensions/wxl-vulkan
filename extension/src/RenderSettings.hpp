// The host's renderer (wxl_docs: host/vulkan-design/overview.md), read by the wxl-vulkan extension. VulkanBackend, Adapter, Probe,
// Floor, SwitchTexelsInSystemMemory and SwitchGpuTrail go to the engine's Vulkan plugin (wxl-host-vulkan64.dll) as the settings
// of its load call: a change takes effect on the next launch. The extension loads the plugin only when VulkanBackend is on or
// Probe asks for the probe alone, so the engine starts nothing of Vulkan otherwise.
// Without the wxl.host service (the x64 host is not installed) the extension leaves the client's device alone, whatever these
// settings say: the game runs on the client's Direct3D 9.

#pragma once

#include <string>

#include <wxl/Annotate.hpp>

struct WXL_SETTINGS("Render") RenderSettings
{
    /// The host's GPU: its index in Vulkan's list, or vvvv:dddd (vendor and device, hexadecimal) as the engine's line
    /// "host: render: adapter ..." writes them. Empty: Windows' choice for Wow.exe, else the discrete GPU with the
    /// most memory, else the integrated one.
    WXL_SETTING() std::string Adapter = "";

    /// The renderer's probe at the engine's start while VulkanBackend is off, a diagnostic (the Vulkan 1.3 floor on
    /// every GPU, the GPU chosen, the line "host: render gpu ..."), on a thread of its own. Off: a Direct3D 9 game
    /// starts nothing of Vulkan. VulkanBackend always runs the probe, whatever this setting says.
    WXL_SETTING() bool Probe = false;

    /// Below the Vulkan 1.3 floor, when the probe runs: 0 the reason in the engine's log and the game goes on (D3D9 mode:
    /// nothing of the game is drawn by the host), 1 the game stops with the reason (the rule once the game is drawn by
    /// the host; forced by Render.VulkanBackend).
    WXL_SETTING(range(0, 1)) int Floor = 0;

    /// The game drawn by the host in Vulkan: Wow.exe makes no D3D9 device; every GX call goes to the host,
    /// which renders the frame into an image Wow.exe shows through a small D3D11 device (a shared image, same frame).
    /// Effects the extensions draw in D3D9 themselves (retail fog and water, colour grading, masked interface
    /// textures, scene depth) are not drawn. A missing GPU, floor or engine stops the game with its reason. Read at
    /// the start (restart the game). Lines: "gx switch (periodic, ...)" in wxl-core.log and wxl-host.log;
    /// Gx.Capture writes a keyframe of it (.gxcap and the image the host made) in Logs\captures.
    WXL_SETTING() bool VulkanBackend = false;

    /// With VulkanBackend: the frames the host may have on the GPU at once (its command buffers and rings). 3: the
    /// frames that draw the far shadow cascade (one in two, about 15 ms of GPU) and those that do not (about 3 ms) even
    /// out, as their mean stays under the client's frame; 2: the host waits for the GPU of the frame two back before
    /// each frame ("waiting for a frame slot" up to 28 ms at p99 with 2). The client still waits for its
    /// own frame (same frame). Read at the start (restart the game). Line "frames in flight" in the host's log.
    WXL_SETTING(range(2, 3)) int SwitchFramesInFlight = 3;

    /// With VulkanBackend: how the image the host renders reaches Wow.exe. 1: a shared image with a keyed mutex, the
    /// order with Wow.exe's GPU work kept on the GPU. 0: a plain shared image, the host's thread waiting for the
    /// frame's GPU work before it hands the image over. 2: 1, except under Wine (Proton included), whose keyed mutex
    /// does not reach the other process: 0 there. A GPU without VK_KHR_win32_keyed_mutex takes 0 whatever this says.
    /// Read at the start (restart the game). Lines "shared image" and "gx switch: started" (keyedMutex) in wxl-core.log.
    WXL_SETTING(range(0, 2)) int SwitchKeyedMutex = 2;

    /// With VulkanBackend: the anisotropy of the textures read in the passes whose depth target is a texture (the
    /// client's shadow maps, CShadowCache with PCF: their casters' alpha cut) at most this; 0 as the textures ask, as
    /// D3D9. 1 saved about 4.5 ms of GPU on a frame with the shadow cascades and moved 0.3 %
    /// of the image's pixels, on the shadows' cut edges. Followed live (/wxl set wxl-vulkan.SwitchShadowAnisotropy
    /// 1); line "shadow maps' textures" in the host's log.
    WXL_SETTING(range(0, 16)) int SwitchShadowAnisotropy = 0;

    /// With VulkanBackend: the client's GX stream sends only what changed: the device state and the render states by
    /// field, the pool bytes the client writes only where they differ from what the host holds. Off: the state by
    /// blocks of 64 bytes, every byte written. The image is the same either way (bench wxl-host-gx-capture-bench-x86,
    /// on two captures: 0 pixel apart); on, the stream is 0.7 to 0.8 MiB a frame instead of 2.7 and the capture 0.1 to
    /// 0.17 ms less of the main thread (the draws' caches, always on, give as much again). Followed live (/wxl set
    /// wxl-vulkan.SwitchCaptureDeltas 0); line "gx switch (periodic)": stream KiB/frame by kind and the capture's cost.
    WXL_SETTING() bool SwitchCaptureDeltas = true;

    /// With VulkanBackend: the pipelines of the last sessions (their descriptions and programs kept beside the host's
    /// pipeline cache, Cache\wxl-host\switch-pipelines.bin.warm) built again when the switch starts, on a thread of the
    /// host's own, so that the frame that first needs one (the world's entry) finds it made: the same description, the
    /// same pipeline and the same image. In one measurement, 172 pipelines took 78 ms of the world's entry frame, which
    /// the client's main thread waited for. Off: each is built in the frame that first needs it. Read at the start
    /// (restart the game). Line "pipelines' warm-up" in the host's log.
    WXL_SETTING() bool SwitchPipelineWarm = true;

    /// With VulkanBackend: a draw whose alpha test is off takes its pixel program translated without the alpha test. A
    /// translated pixel program that carries the alpha test may drop the pixel, and a program that may drop a pixel
    /// makes the GPU test and write depth after it, for every draw it serves; Direct3D 9's drivers build the test in
    /// only for the draws that have it on. The same pixels. Off: every draw takes the program with the test. Followed
    /// live (/wxl set wxl-vulkan.SwitchAlphaTestVariants 0); line "pixel programs' alpha test" in the host's log.
    WXL_SETTING() bool SwitchAlphaTestVariants = true;

    /// With VulkanBackend: a diagnostic for the login screen seen black in some sessions. The display is read at frames
    /// 1 to 600, every 600 frames up to 12000 and at the world's entry: the engine's image as published and the back
    /// buffer once copied (nine boxes of 16 x 16 texels), the presents' results, DXGI's presentation mode, the output
    /// and its GPU, the window (visible, minimised, foreground, what covers its centre, DWM's cloak) and the screen at
    /// the window (GDI); the window's state and the presentation mode once a frame, a line when they change. A few
    /// milliseconds at the checked frames only (an estimate). The image is the same. Followed live; lines "display
    /// check", "display watch" and "window" in wxl-core.log.
    WXL_SETTING() bool SwitchDisplayCheck = true;

    /// With VulkanBackend: the texels of the textures the client sends are written by the host into a ring in the
    /// system's memory, which the GPU copies into its images across the bus. Written into the GPU's own
    /// memory through the bus (ReBAR), they go at the PCIe link's rate, and the driver keeps the link at
    /// generation 1 while the GPU is not busy: 2.8 to 3.4 GB/s at a world's entry (gen 1 x16, P8), 16 to 18.7 GB/s once
    /// it is at generation 4 (bench wxl-host-gx-switch-x86, GPU idle 8 s before the frame). In the system's memory the
    /// host's copies go at 9 to 22 GB/s whatever the link: on two captures the host's
    /// work for a world's entry went from 113 to 56 ms and from 87 to 63 ms (medians); the GPU then reads the texels
    /// across the link itself. The same image (0 byte apart). Off: into the GPU's memory. Read at the start
    /// (restart the game). Lines "texels on their way to an image" and "frame N loading" (texels) in the
    /// host's log.
    WXL_SETTING() bool SwitchTexelsInSystemMemory = true;

    /// With VulkanBackend: the native passes: an extension asks the host, through the wxl.gxnative
    /// service, for a program by its name (the colour grading, the height fog...: a .spv file of the data chain or of
    /// the extension's shaders folder), which the host runs at that point of the frame, before the interface. Off:
    /// wxl.gxnative's Available() answers 0 and the extensions draw nothing of their own in the switch.
    /// Followed live (/wxl set wxl-vulkan.SwitchNativePasses 0); lines "native passes" and "gx native
    /// (periodic)" in wxl-core.log, "native pass ... received" and "native passes ... by program" in
    /// the host's log.
    WXL_SETTING() bool SwitchNativePasses = true;

    /// With VulkanBackend and SwitchNativePasses, a diagnostic: a test pass of the host's own run over the world after
    /// it is drawn, before the interface. 0: none (the default). 1: wxl-host/identity (red tint). 2:
    /// wxl-host/depth_tint (blue by raw depth). 3: wxl-host/scene_debug semantic 8-bit stencil categories overlay
    /// (Sky/Terrain/WMO/M2/Characters/Water/Transparent + indoor diagonal hatch). 4: linear depth perceptual
    /// logarithmic ramp. 5: projected sun reticle + top-left skyband/environment/lights HUD. The interface is never
    /// tinted. Followed live (/wxl set wxl-vulkan.SwitchNativePassTest 3).
    WXL_SETTING(range(0, 5)) int SwitchNativePassTest = 0;

    /// With VulkanBackend: how far the GPU got in each frame, kept so that a lost device (the game stopping on "device
    /// lost") says what was running: two buffer markers (VK_AMD_buffer_marker, which NVIDIA has) and an NVIDIA
    /// checkpoint at each marked point, read only once the device is lost, with VK_EXT_device_fault's report. 0: none
    /// (the report then has only the fault). 1 (the default): the frames, the render passes, the texel and pool copies,
    /// the copies into textures and the native passes, a few hundred points a frame: no cost seen (wxl-vulkan-gx-replay
    /// on a capture of 1836 draws: host 1203-1302 ns a draw p50 at 0, 1101-1217 at 1; GPU 0.94 ms both). 2: every draw
    /// too, with its programs and the register files' addresses it pushed: host +0.15 to 0.3 us a draw, GPU +0.08 ms a
    /// frame (1140-1215 ns against 887-1017 at 1; GPU 1.01 ms against 0.935). 3: as 2, and on NVIDIA the device
    /// diagnostics (VK_NV_device_diagnostics_config: shader debug info, resource tracking, automatic checkpoints,
    /// shader error reporting), so that the fault's vendor binary (an Nsight Aftermath dump, read by the host's
    /// tools/device_fault.py) also names the resource at the faulting address: host about +0.9 us a draw (1873-1958
    /// ns), GPU +0.2 ms a frame (1.10-1.16 ms). The image is the same (to the bit) at every level. Read at the start
    /// (restart the game). Line "GPU trail level" in the host's log; after a lost device, "device lost", "device fault"
    /// and "gpu trail" there.
    WXL_SETTING(range(0, 3)) int SwitchGpuTrail = 1;

    /// With VulkanBackend: bypasses DX9 DrawBatchDoodad for rigid static M2 world doodads
    /// (Opaque + AlphaKey) and renders them natively on the 64-bit Vulkan host via async M2AssetCache +
    /// SIMD frustum culling + vkCmdDrawIndexedIndirect over a compact delta ring-buffer protocol
    /// (M2MD/M2IN/M2DR/M2CL). Followed live (/wxl set wxl-vulkan.SwitchNativeM2 1|0).
    WXL_SETTING() bool SwitchNativeM2 = false;

    /// With VulkanBackend and SwitchNativeM2: live debug tint overlay on native Vulkan M2 models.
    /// 0: off (normal parity rendering). 1: violet overlay on all native Vulkan M2s to verify coverage. 2: diagnostic
    /// color-code (violet = static LOD 0, cyan = animated LOD 0, green = LOD 1, yellow = LOD 2, orange-red = LOD 3+).
    /// Followed live (/wxl set wxl-vulkan.SwitchNativeM2DebugTint 0|1|2).
    WXL_SETTING(range(0, 2)) int SwitchNativeM2DebugTint = 0;
};
