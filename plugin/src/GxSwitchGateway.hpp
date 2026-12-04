// The Vulkan plugin's side of the primary Vulkan switch (Render.VulkanBackend of the terminal):
// the game has no Direct3D 9 device, its capture streams each frame's GX calls to the plugin, which renders them into the
// shared images the terminal shows.
//
// Plugin messages 520 to 525 (protocol/VulkanOpcodes.hpp: RenderGpuQuery/Reply, GxSwitchStart, GxSwitchResize,
// GxSwitchStatus, GxSwitchStop), registered with the host's RegisterMessage:
//   - RenderGpuQuery is answered with the Vulkan GPU chosen by the probe (LUID, keyed mutex support, or why none meets
//     the floor);
//   - GxSwitchStart opens a session: the SPSC stream section ("GXST") and its events, the two shared D3D11 images
//     (duplicated NT handles), and a GxSession that renders the stream frame by frame, without any CPU wait on
//     the GPU when VK_KHR_win32_keyed_mutex is there; `-done` is set once a frame is published;
//   - GxSwitchResize (between two frames) re-imports the shared images and keeps the shaders, textures and pools;
//   - GxSwitchStop, or a new GxSwitchStart, ends the session.
// No silent fallback to D3D9: when Vulkan, an import or a resize fails, the session sends GxSwitchStatus
// state 2 with the reason, then state 3, and stops.
//
// Where the work is (plugin/src):
//   GxSwitchGateway.cpp     the terminal's messages, the gateway's thread, the GPU reply, the periodic call
//   switch/SwitchSession.cpp  one session: opening it, the stream loop frame by frame, the frame's end
//   switch/SwitchRing.*     the stream's chunks read out of the ring
//   switch/SwitchStats.*    the statistics, the frame lines and the periodic lines
//   switch/SwitchStatus.*   GxSwitchStatus, and the lines of a refusal or a failure
//
// Log lines of this file (the host's log, under the plugin's prefix); the others are listed in the files above:
//   gx switch: RenderGpuReply floorMet=<0|1> keyedMutex=<0|1> LUID=<high>:<low> (<the probe's line or reason>)
//   gx switch: started (<w>x<h>, stream <n> MiB, keyedMutex=<0|1>, frames in flight <n> from
//       Render.SwitchFramesInFlight) on <GPU>; Vulkan up in <ms> ms
//   gx switch: resized to <w>x<h> (shaders/textures/pools kept)
//   gx switch: shadow maps' textures (...): ... (Render.SwitchShadowAnisotropy)
//   gx switch: pixel programs' alpha test (Render.SwitchAlphaTestVariants)...: ...
//   gx switch: stopped after <n> frames; Vulkan released
//   gx switch vk: <a warning or an error of the renderer>

#pragma once

#include "wxl/HostPluginApi.h"
#include "wxl/vulkan/render/Probe.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace wxl::host::protocol::gxsession
{
    struct StreamControl;
}

namespace wxl::vulkan::render::legacy
{
    class Dx9ShaderLibrary;
}

namespace wxl::vulkan::render::native
{
    class Registry;
}

namespace wxl::vulkan::plugin
{
    namespace api
    {
        class VulkanApis;
    }

    namespace sw
    {
        class SwitchStats;
        class SwitchStatus;
        struct StreamFrame;
    }

    struct GxSwitchOptions
    {
        wxl::vulkan::render::ProbeOptions       probe;
        std::shared_future<void>   probeDone;
        const wxl::vulkan::render::ProbeResult* probeResult = nullptr;  ///< published before probeDone is set
        std::string                pipelineCacheFile;      ///< kept across sessions (empty: none)
        /// The engine's translated programs, shared by its sessions and the background build. Null: none.
        std::shared_ptr<wxl::vulkan::render::legacy::Dx9ShaderLibrary> shaders;
        /// The native programs the stream's native passes run (wxl::vulkan::render::GxSessionDesc::nativePrograms). Null: none.
        std::shared_ptr<wxl::vulkan::render::native::Registry> nativePrograms;
        /// Render.SwitchTexelStaging "system" (the terminal's setting): the texels go through a ring in
        /// the system's memory (wxl::vulkan::render::GxSessionDesc::systemTexelStaging).
        bool systemTexelStaging = false;
        /// Render.SwitchGpuTrail 0|1|2|3 (the terminal's setting): how far the GPU got, kept for a lost
        /// device's report (wxl::vulkan::render::GxSessionDesc::gpuTrail).
        uint32_t gpuTrail = 1;
        /// The host's scheduler service: the render session runs its parallel work (M2 model animation, culling)
        /// through its task sets, and the switch thread is registered with it on its first use. Null: that work runs on
        /// the switch thread.
        const WXL_HostSchedulerApi* scheduler = nullptr;
        /// The plugin's C services for other plugins (api/VulkanApis.hpp), attached to each session's Vulkan context and
        /// called by its frames. Null: none. It outlives the gateway.
        api::VulkanApis* apis = nullptr;
    };

    class GxSwitchGateway
    {
    public:
        explicit GxSwitchGateway(GxSwitchOptions options);
        ~GxSwitchGateway();
        GxSwitchGateway(const GxSwitchGateway&)            = delete;
        GxSwitchGateway& operator=(const GxSwitchGateway&) = delete;

        /// The message handlers registered with the host, and the gateway's thread started. False when the host refuses a
        /// handler (nothing runs then).
        bool Register();
        /// The periodic lines (from the periodic thread), then the period starts again.
        void LogPeriodic();
        /// Ends the session and the gateway's thread.
        void Stop();

    private:
        /// The terminal's requests not yet taken by the gateway's thread (guarded by m_lock).
        struct Pending
        {
            bool         gpuQuery    = false;
            bool         start       = false;
            bool         resize      = false;
            bool         stop        = false;
            std::wstring streamName;
            uint64_t     streamBytes = 0;
            uint32_t     width       = 0;
            uint32_t     height      = 0;
            uint32_t     keyedMutex  = 1;
            uint32_t     flags       = 0;
            uint32_t     handle0     = 0;  ///< the shared images' NT handles, owned until imported or closed
            uint32_t     handle1     = 0;

            /// Closes the two handles still owned, and forgets them.
            void CloseHandles();
        };

        struct Session;  // switch/SwitchSession.cpp

        // GxSwitchGateway.cpp
        void Loop(std::stop_token stop);
        void HandleGpuQuery();
        void SignalCloseLocked();

        // The terminal's messages, called by the host on its ingest thread (HostPluginApi.h, RegisterMessage).
        static void __cdecl OnGpuQueryMessage(void* user, uint16_t id, const void* payload, uint32_t bytes);
        static void __cdecl OnStartMessage(void* user, uint16_t id, const void* payload, uint32_t bytes);
        static void __cdecl OnResizeMessage(void* user, uint16_t id, const void* payload, uint32_t bytes);
        static void __cdecl OnStopMessage(void* user, uint16_t id, const void* payload, uint32_t bytes);

        // switch/SwitchSession.cpp
        void                     RunSession(std::stop_token stop, Pending req);
        std::unique_ptr<Session> OpenSession(Pending& req);
        void                     StreamFrames(std::stop_token stop, Session& session);
        bool                     WaitBetweenFrames(std::stop_token stop, Session& session);
        bool                     EndFrame(Session& session, const sw::StreamFrame& frame);

        GxSwitchOptions                    m_options;
        std::unique_ptr<sw::SwitchStatus>  m_status;
        std::unique_ptr<sw::SwitchStats>   m_stats;
        std::mutex                         m_lock;
        std::condition_variable            m_wake;
        Pending                            m_pending;
        host::protocol::gxsession::StreamControl* m_activeCtrl      = nullptr;  ///< the running session's stream (m_lock)
        void*                              m_activeDataEvent = nullptr;  ///< its data event, set to wake its reads (m_lock)
        std::atomic<bool>                  m_active{ false };            ///< a session runs
        std::jthread                       m_thread;
    };
}
