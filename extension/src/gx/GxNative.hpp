// The wxl.gxnative service: an extension asks for a
// native pass by the name of the host's program, with a parameter block and inputs; the extension writes it into the
// switch's GX stream at the point of the call (GxCapture NativePass, kChunkNativePass), and the engine runs it there
// (an engine without that pass skips it and says so). The public header is api/GxNativeApi.h (public extensions keep a
// copy, so it names no project).
//
// Published in both modes. With the client's D3D9 (Render.VulkanBackend off) Available() answers 0, as with
// Render.SwitchNativePasses off: an extension then keeps its IDirect3DDevice9 way unchanged.
//
// Log lines (wxl-core.log, under the extension's name):
//   gx native: wxl.gxnative v1 published (Available() <when>) | not published (<why>)
//   gx native (<when>): <n> passes written (<b> bytes) in <f> frames, <r> refused (first: <why>); by name: <name> <n>, ...

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::extension::gx::native
{
    /// Publishes the service; on the client's main thread (its render thread), from OnStart.
    bool Publish(bool vulkanBackend);

    /// The line "gx native (<when>): ..." since the last one; empty when no pass was asked for.
    std::string Roll(const char* when);

    /// Render.SwitchNativePassTest: the test pass of @p mode (0 none, 1 wxl-host/identity tinting
    /// the scene red, 2 wxl-host/depth_tint turning it blue by its depth), asked for like any extension's;
    /// from OnWorldRenderEnd (the world drawn, the interface not yet). A change of mode is said once
    /// ("gx native: test pass ..."), and the first reason a pass of a mode was not written.
    void TestPass(int mode);

    /// The world's frame block at its begin (wxl-core's OnWorldRender: CGWorldFrame::OnWorldRender is about to
    /// draw) and its end (OnWorldSceneEnd): kept for GetScene and, while the passes are available, written into the
    /// stream (kChunkNativeFrame) for the engine. On the render thread.
    void WorldBegin();
    void WorldEnd();
}
