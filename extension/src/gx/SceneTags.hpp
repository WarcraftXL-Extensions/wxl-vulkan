// Lightweight WoW 3.3.5a render-phase hooks that emit semantic 8-bit stencil
// tags (kChunkSceneTag) only when the active category changes, installed exclusively in Render.VulkanBackend mode.

#pragma once

namespace wxl::vulkan::extension::gx::scenetags
{
    /// Attaches the render-phase detours; call once from OnStart when Render.VulkanBackend is active.
    void Install();

    /// Disables tag emission cleanly on extension stop.
    void Shutdown();

    /// Marks the world render boundaries (called from GxNative::WorldBegin / WorldEnd on the render thread).
    void WorldBegin();
    void WorldEnd();
} // namespace wxl::vulkan::extension::gx::scenetags
