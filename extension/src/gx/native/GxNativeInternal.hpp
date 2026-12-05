// Shared state and internal declarations of the wxl.gxnative service (GxNative.cpp and native/*.cpp).

#pragma once

#include "wxl/host/capture/NativePass.hpp"

#include <windows.h>

#include <cstdint>
#include <map>
#include <string>

namespace wxl::vulkan::extension::gx::native::detail
{
    namespace cap = wxl::host::capture;

    struct State
    {
        bool     vulkanBackend = false;
        uint32_t mainThread    = 0;
        /// The passes written in the frame under way: counted again when the frames presented move on.
        uint32_t framePresented = UINT32_MAX, framePasses = 0;
        // The periodic line.
        uint32_t                        written = 0, refused = 0, frames = 0;
        uint64_t                        bytes = 0;
        std::string                     firstRefusal;
        std::map<std::string, uint32_t> byName;  ///< 16 names at most, the others under "other"
        // The world's frame block (the last world's), the clock's origin, the worlds begun, the blocks written.
        cap::NativeFrameRecord scene = {};
        bool                   hasScene = false;
        uint32_t               scenePresented = UINT32_MAX;  ///< vk::Native().presented at its begin
        uint32_t               worldsBegun = 0, framesWritten = 0, framesRefused = 0;
        LARGE_INTEGER          clockOrigin = {}, clockFrequency = {};
        double                 lastBegin = -1.0;
        std::string            firstFrameRefusal;
        bool                   sceneSaid = false;
    };

    /// The service's state, allocated once and left to the process' exit.
    State& S();

    /// True on the client's main thread (its render thread).
    bool OnRenderThread();

    /// The table's Available(): 1 while the passes can be written now.
    uint32_t __cdecl Available();

    /// The environment block for the engine (kChunkNativeEnv), read at the world's begin.
    void ReadEnv(cap::NativeEnvRecord& env);
} // namespace wxl::vulkan::extension::gx::native::detail
