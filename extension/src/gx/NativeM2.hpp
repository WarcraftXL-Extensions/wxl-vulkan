/// x86 bridge for the native Vulkan M2 renderer.
/// Hooks CM2SceneRender::DrawBatch and DrawBatchDoodad to route eligible M2 passes over the GXST ring.

#pragma once

#include <string>

namespace wxl::vulkan::extension::gx::nativem2
{
    /// Attaches DrawBatchDoodad (-20) and CM2Shared::~CM2Shared hooks; call once in VulkanBackend OnStart.
    void Install();

    /// Disables interception and releases tracked tables on extension stop.
    void Shutdown();

    /// Live toggle (Render.SwitchNativeM2); safe to flip at runtime via /wxl set.
    void SetEnabled(bool on);
    bool Enabled();

    /// Live diagnostic tint (Render.SwitchNativeM2DebugTint: 0 = off, 1 = violet overlay, 2 = LOD/animated color-code).
    void SetDebugTint(int mode);
    int  DebugTint();

    /// Begins and flushes the opaque/AlphaKey M2 pass on CM2Scene::Draw(0) enter and exit.
    void BeginPass0();
    void FlushDraw(bool isIndoor);

    /// Begins and flushes the sorted transparent M2 pass on CM2Scene::Draw(1) enter and exit.
    void BeginPass1(bool isIndoor = false);
    void FlushDrawTransparent(bool isIndoor);

    /// Flushes pending pass-1 transparent M2 batches ahead of an interleaved DX9 draw while keeping pass 1 active.
    void FlushPass1BeforeDx9Draw();

    /// Clears the extension's caches and queues/emits kChunkNativeM2Clear on WorldLeave.
    void Reset();

    /// Periodic summary line for wxl-core.log; empty when no native M2 activity occurred.
    std::string Roll(const char* when);
} // namespace wxl::vulkan::extension::gx::nativem2
