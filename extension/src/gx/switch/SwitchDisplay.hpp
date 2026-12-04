// The extension's side of the Vulkan switch, without the SDK: the display device and the session with the engine.
// The extension (GxDeviceVk.cpp) and its test without Wow.exe (tests/extension/GxSwitchTest.cpp) share it.
//
//   - asks the engine's Vulkan plugin which GPU it renders on (RenderGpuQuery: the floor, the LUID, the keyed mutex);
//   - makes a D3D11 device on that very adapter (the condition of the sharing) and, with a window, a flip swap chain;
//   - makes two D3D11 textures shared by NT handles with a keyed mutex, duplicated into the engine;
//   - makes the GXST stream section the GX stream is written into, and starts the plugin's session (GxSwitchStart);
//   - shows a frame: waits until the engine published it (the same frame), acquires key 1, copies the image
//     into the back buffer, releases key 0, presents.
// Nothing falls back: every failure is returned with its reason, and the caller stops the game.

#pragma once

#include "gx/switch/SwitchLatency.hpp"
#include "wxl/host/protocol/GxSession.hpp"

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct ID3D11Device1;
struct ID3D11DeviceContext;
struct ID3D11DeviceContext4;
struct ID3D11Fence;
struct ID3D11Texture2D;
struct IDXGIAdapter1;
struct IDXGIFactory2;
struct IDXGIKeyedMutex;
struct IDXGISwapChain1;
struct IDXGISwapChainMedia;

namespace wxl::vulkan::extension
{
    class HostPort;
}

namespace wxl::vulkan::extension::gx::sw
{
    /// What the engine answered to RenderGpuQuery.
    struct GpuAnswer
    {
        bool        floorMet   = false;
        bool        keyedMutex = false;
        uint32_t    luidLow    = 0;
        int32_t     luidHigh   = 0;
        std::string line;  ///< the GPU's line, or the reason it is refused
    };

    /// What showing one frame cost the calling thread, in microseconds.
    struct ShowTimes
    {
        double waitHostUs = 0;  ///< waiting for the engine to publish the frame (completedFrame)
        double acquireUs  = 0;  ///< AcquireSync(1): the GPU work the engine still had queued for the image
        double copyUs     = 0;  ///< CopyResource into the back buffer and ReleaseSync(0)
        double presentUs  = 0;  ///< IDXGISwapChain::Present
        HRESULT present   = S_OK;
        int64_t presentCallQpc = 0;  ///< the QPC right before IDXGISwapChain::Present (0: no present)
        uint64_t fence    = 0;       ///< the fence value signalled after the copy (0: no fence)
        uint64_t fenceKey = 0;       ///< the one signalled after the image's key, before the copy (0: none)
    };

    /// A few texels of an image: nine 16 x 16 boxes on a 3 x 3 grid, their mean and how many are lit.
    struct ImageSample
    {
        bool     valid = false;
        double   mean  = 0;  ///< mean of (r + g + b) / 3, 0 to 255
        uint32_t max   = 0;  ///< the largest (r + g + b) / 3
        uint32_t lit   = 0;  ///< texels whose r + g + b is above 15 (a guess at what reads as black on screen)
        uint32_t count = 0;
    };

    /// What one shown frame looked like on its way to the screen, filled by Show when it is asked for.
    struct DisplayProbe
    {
        ImageSample shared;  ///< the engine's published image, as it was copied
        ImageSample back;    ///< the swap chain's back buffer right after the copy, before Present
        std::string error;   ///< why a sample is missing
    };

    /// The swap chain as DXGI places it.
    struct SwapChainState
    {
        bool     media          = false;  ///< IDXGISwapChainMedia answered
        HRESULT  mediaHr        = S_OK;
        uint32_t composition    = 0;      ///< DXGI_FRAME_PRESENTATION_MODE (0 composed, 1 overlay, 2 none, 3 composition failure)
        uint32_t presentCount   = 0;      ///< DXGI_FRAME_STATISTICS(_MEDIA)::PresentCount: the last present put on screen
        uint32_t lastPresent    = 0;      ///< GetLastPresentCount
        std::string output;               ///< the output holding the window: its name and whether it is the engine's adapter's
    };

    class SwitchDisplay
    {
    public:
        explicit SwitchDisplay(HostPort& host) : m_host(host) {}
        ~SwitchDisplay() { Stop(); }
        SwitchDisplay(const SwitchDisplay&)            = delete;
        SwitchDisplay& operator=(const SwitchDisplay&) = delete;

        /// RenderGpuReply and GxSwitchStatus handlers, registered as plugin messages (the Vulkan plugin's, VulkanOpcodes.hpp),
        /// before Start. The plugin itself is loaded by LoadVulkanPlugin (VulkanPlugin.hpp) once the engine is up and before
        /// Start.
        void Register();

        /// The whole start, in its order; `hwnd` may be null (no swap chain: the images are only read back, tests).
        bool Start(HWND hwnd, uint32_t width, uint32_t height, std::string& error);

        /// New size: the swap chain's buffers, two new shared textures, the engine's images (GxSwitchResize). The
        /// engine keeps its shaders, textures and pools. No-op at the same size.
        bool Resize(uint32_t width, uint32_t height, std::string& error);

        /// The swap chain released before its window is destroyed (DeviceSetFormat makes a new window), then made on
        /// the new one.
        void DetachWindow();
        bool AttachWindow(HWND hwnd, uint32_t width, uint32_t height, std::string& error);

        /// Writes bytes of the GX stream into the section (blocks while the ring is full, 10 s at most).
        bool Write(const void* data, uint32_t size);

        /// The frame the stream just ended (its kChunkMirrorFrame number).
        void Submitted(uint32_t frame);

        /// The switch's options in the stream's control (StreamControl): set before Start for the frames in flight,
        /// at any time for the shadow maps' anisotropy (the engine reads it at each frame).
        void SetOptions(uint32_t framesInFlight, uint32_t shadowAnisotropy);
        /// Render.SwitchPipelineWarm into the stream's control, read by the engine when the session starts.
        void SetPipelineWarm(bool on);
        /// Render.SwitchAlphaTestVariants into the stream's control, read by the engine at each frame.
        void SetAlphaTestVariants(bool on);
        /// Render.SwitchNativePasses into the stream's control, read by the engine at each frame for its line.
        void SetNativePasses(bool on);
        /// Render.SwitchKeyedMutex, before Start: 1 the keyed mutex when the GPU has it, 0 never, 2 not under Wine.
        void SetKeyedMutexMode(int mode) { m_keyedMutexMode = mode; }

        /// The stream ring when the client ended its frame (where the host falls behind the client).
        struct RingAtPresent
        {
            bool     valid      = false;
            uint32_t frameBytes = 0;  ///< the frame's bytes written into the ring
            uint32_t backlog    = 0;  ///< of the ring, bytes the host had not read yet once the frame's end was written
            uint32_t behindFrom = 0;  ///< the frame's byte from which every write found the one before still unread
                                      ///< (frameBytes: never)
        };
        RingAtPresent TakeRingAtPresent()
        {
            RingAtPresent r = m_ringAtPresent;
            m_ringAtPresent = {};
            return r;
        }

        /// Shows `frame`, which the engine renders into image `slot`; `interval` the swap chain's sync interval.
        /// `readBack`: the image also copied out while it is held (the switch's capture of a keyframe).
        /// `probe`: the shared image and the back buffer sampled after the copy.
        bool Show(uint32_t frame, uint32_t slot, uint32_t interval, ShowTimes& times, std::string& error,
                  std::vector<uint32_t>* readBack = nullptr, DisplayProbe* probe = nullptr);

        /// The D3D11 side at a stall or a stop: the device's removed reason (DXGI_ERROR_DEVICE_HUNG: its own
        /// commands hung the GPU; DXGI_ERROR_DEVICE_RESET: another's did) and the fence against the last frame's two
        /// values (its key taken on the GPU, i.e. the engine's Vulkan work done; its copy done). Cheap: two calls.
        std::string GpuState() const;

        /// The presentation mode DXGI gives the swap chain (cheap: once a frame); `withOutput` adds the output
        /// holding the window (a DXGI query: at the display checks only). False without a swap chain.
        bool QuerySwapChain(SwapChainState& state, bool withOutput);

        /// The presents' results since the last call, by HRESULT ("S_OK 600, 0x087A0001 2").
        std::string TakePresentResults();

        /// How the swap chain was made: its swap effect and flags.
        const std::string& SwapChainNote() const { return m_swapChainNote; }
        HWND Window() const { return m_hwnd; }

        /// The swap chain's presents: the number of the last one made, and the last one Windows put on screen
        /// with the QPC of that vblank (IDXGISwapChain::GetFrameStatistics). False with the reason in @p hr.
        bool PresentStatistics(uint32_t& lastPresent, uint32_t& shownPresent, int64_t& shownQpc, long& hr) const;

        /// The frame statistics with their vblanks and presentation mode (IDXGISwapChainMedia when it
        /// answers, else IDXGISwapChain::GetFrameStatistics without the mode). False without a swap chain.
        bool ReadFrameStats(FrameStats& stats) const;

        /// The QPC at which the fence value signalled after a frame's copy was seen completed on the GPU
        /// (a thread of the display waits on the fence); false while it is not, or without a fence.
        bool GpuDoneQpc(uint64_t fence, int64_t& qpc) const;

        /// The way to the screen, once at the start: the swap chain, the D3D11 device's frame latency, the
        /// output and its current mode, the fence.
        std::string DescribePresentPath() const;

        /// Where the swap chain's Present and Present1 lead (their module, and the module an entry patched
        /// with a jump leads to): an overlay that injects itself into the game hooks them. "-" without a swap chain.
        std::string PresentHooks() const;

        /// The image `slot` read back once the engine published `frame` (tests and the switch's capture).
        bool ReadBack(uint32_t frame, uint32_t slot, std::vector<uint32_t>& bgra, std::string& error);

        /// GxSwitchStop, then everything released; safe twice.
        void Stop();

        bool               Started() const { return m_started; }
        uint32_t           Width() const { return m_width; }
        uint32_t           Height() const { return m_height; }
        bool               KeyedMutex() const { return m_keyedMutex; }
        bool               Tearing() const { return m_tearing; }  ///< presents of interval 0 go out unsynchronised
        const GpuAnswer&   Gpu() const { return m_gpu; }
        uint32_t           Completed() const;
        double             StartMs() const { return m_startMs; }

    private:
        // The plugin's messages, called on the host's receiver thread.
        static void __cdecl OnGpuReply(void* user, uint16_t id, const void* payload, uint32_t bytes);
        static void __cdecl OnStatus(void* user, uint16_t id, const void* payload, uint32_t bytes);

        bool QueryGpu(std::string& error);
        bool MakeDevice(std::string& error);
        bool MakeSwapChain(HWND hwnd, uint32_t width, uint32_t height, std::string& error);
        bool MakeStream(std::string& error);
        bool MakeSharedPair(uint32_t width, uint32_t height, uint32_t& handle0, uint32_t& handle1, std::string& error);
        void ReleaseSharedPair();
        bool WaitStatus(const char* what, std::string& error);
        bool WaitPublished(uint32_t frame, std::string& error);
        /// True when the engine closed the stream, @p error then gives its reason (its last status).
        bool Closed(uint32_t frame, std::string& error);
        /// The shared image's key 1 waited for in steps, the wait ended at once by a stream the engine
        /// closed; S_OK, or the failure with its reason in @p error.
        HRESULT AcquireImage(uint32_t slot, uint32_t frame, std::string& error);
        std::string StatusText();
        bool CopyOut(uint32_t slot, std::vector<uint32_t>& bgra, std::string& error);
        bool Sample(ID3D11Texture2D* source, ImageSample& sample, std::string& error);
        void StartFence();
        void StopFence();
        void FenceThread();

        HostPort& m_host;

        std::mutex  m_replyLock;
        HANDLE      m_gpuEvent    = nullptr;
        HANDLE      m_statusEvent = nullptr;
        GpuAnswer   m_gpu;
        uint32_t    m_statusState = 0;
        std::string m_statusText;

        bool     m_started    = false;
        bool     m_keyedMutex = true;
        int      m_keyedMutexMode = 2;
        bool     m_tearing    = false;  ///< DXGI_FEATURE_PRESENT_ALLOW_TEARING (Windows 10 1607 and later)
        uint32_t m_width      = 0;
        uint32_t m_height     = 0;
        uint32_t m_submitted  = 0;
        uint32_t m_frameBytes = 0, m_behindFrom = 0;
        uint32_t m_framesInFlight = 3, m_shadowAnisotropy = 0;
        uint32_t m_alphaTestVariantsOff = 0;
        uint32_t m_pipelineWarm = 1;
        uint32_t m_nativePasses = 1;
        bool     m_behind     = false;
        RingAtPresent m_ringAtPresent;
        double   m_startMs    = 0;
        HANDLE   m_engine     = nullptr;  ///< the engine's process, PROCESS_DUP_HANDLE

        IDXGIFactory2*       m_factory   = nullptr;
        IDXGIAdapter1*       m_adapter   = nullptr;
        ID3D11Device1*       m_device    = nullptr;
        ID3D11DeviceContext* m_context   = nullptr;
        IDXGISwapChain1*     m_swapChain = nullptr;
        HWND                 m_hwnd      = nullptr;
        ID3D11Texture2D*     m_shared[2] = {};
        IDXGIKeyedMutex*     m_mutex[2]  = {};
        ID3D11Texture2D*     m_staging   = nullptr;
        ID3D11Texture2D*     m_probe     = nullptr;  ///< 48 x 48 staging for the samples
        IDXGISwapChainMedia* m_media     = nullptr;

        /// A fence signalled after each frame's copy, waited for by a thread that stamps its completion.
        ID3D11DeviceContext4* m_context4   = nullptr;
        ID3D11Fence*          m_fence      = nullptr;
        uint64_t              m_fenceValue = 0;  ///< the last value signalled (main thread)
        uint64_t              m_lastFenceKey = 0, m_lastFenceCopy = 0;  ///< the last shown frame's two values
        uint32_t              m_lastFenceFrame = 0;
        std::atomic<uint64_t> m_fenceSignalled{ 0 };
        HANDLE                m_fenceEvent = nullptr, m_fenceStop = nullptr;
        std::thread           m_fenceThread;
        std::string           m_fenceNote;
        static constexpr uint32_t kFenceHistory = 64;
        std::atomic<uint64_t> m_fenceDone[kFenceHistory]{};     ///< the value whose QPC is in the same slot
        std::atomic<int64_t>  m_fenceDoneQpc[kFenceHistory]{};
        std::string          m_swapChainNote;
        /// Presents by result since TakePresentResults: a few distinct HRESULTs and their counts.
        std::vector<std::pair<HRESULT, uint32_t>> m_presentResults;

        std::wstring                       m_streamName;
        HANDLE                             m_mapping    = nullptr;
        void*                              m_view       = nullptr;
        wxl::host::protocol::gxsession::StreamControl* m_control = nullptr;
        uint8_t*                           m_ring       = nullptr;
        HANDLE                             m_dataEvent  = nullptr;
        HANDLE                             m_spaceEvent = nullptr;
        HANDLE                             m_doneEvent  = nullptr;
    };
}
