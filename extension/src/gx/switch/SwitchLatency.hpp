// Where a frame of the Vulkan switch waits between the client's present and the screen.
//
// The main periodic line has "from the client's present to the image on the screen (DXGI frame
// statistics)": the QPC of the client's present (the capture's frame chunk) taken from DXGI_FRAME_STATISTICS::SyncQPCTime
// of the first statistics read that names the present as the last one on screen. That figure has two blind spots:
//   - SyncQPCTime is the QPC of vblank SyncRefreshCount, which DXGI may sample after the vblank the present went on
//     screen at (PresentRefreshCount): the figure is then late by (SyncRefreshCount - PresentRefreshCount) refreshes;
//   - a present put on screen before the vblank DXGI timed (a flip with tearing) gives a negative time, which the
//     figure drops: only the late ones are kept.
// This class keeps the presents by number and splits the time of each one seen on screen:
//   client's present -> the D3D11 Present call (the host, the image's key, the copy)
//                    -> the D3D11 copy done on the GPU (an ID3D11Fence signalled after the copy; the copy waits on the
//                       GPU for the engine's Vulkan work through the keyed mutex)
//                    -> on screen (the vblank of PresentRefreshCount: SyncQPCTime moved back by the refreshes between)
// by DXGI's presentation mode (IDXGISwapChainMedia: composed by DWM, overlay plane, independent flip), with the presents
// made and not yet on screen at each present (the queue between Present and the scan-out).
// No D3D here: the display reads the statistics and the fence, the extension feeds them (tests/extension/SwitchLatencyTest).

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace wxl::vulkan::extension::gx::sw
{
    /// One read of the swap chain's frame statistics (DXGI_FRAME_STATISTICS(_MEDIA)), taken right after a present.
    struct FrameStats
    {
        bool     valid               = false;  ///< the read succeeded (hr)
        long     hr                  = 0;
        uint32_t lastPresent         = 0;      ///< GetLastPresentCount: the present just made
        uint32_t presentCount        = 0;      ///< the last present on screen
        uint32_t presentRefreshCount = 0;      ///< the vblank it went on screen at
        uint32_t syncRefreshCount    = 0;      ///< the vblank whose QPC is syncQpc
        int64_t  syncQpc             = 0;
        uint32_t mode                = 0xFFu;  ///< DXGI_FRAME_PRESENTATION_MODE (0 composed, 1 overlay, 2 none, 3 failure); 0xFF unknown
        double   readUs              = 0;      ///< what the read cost the main thread
    };

    /// A distribution kept for the periodic line, signed (a time before the vblank DXGI timed is negative).
    struct Dist
    {
        std::vector<float> values;
        void               Add(double v) { values.push_back(static_cast<float>(v)); }
        /// "p1/p50/p99/max" (or "-"), then emptied.
        std::string        Text();
    };

    class PresentLatency
    {
    public:
        static constexpr uint32_t kModes   = 5;  ///< composed, overlay, independent flip, composition failure, unknown
        static constexpr uint32_t kHistory = 64;

        explicit PresentLatency(int64_t qpcPerSecond) : m_qpcPerUs(static_cast<double>(qpcPerSecond) / 1e6) {}

        /// The present just made: its number (GetLastPresentCount after it), the client's present QPC (its frame
        /// chunk), the QPC right before IDXGISwapChain::Present, the fence value signalled after its copy (0: none)
        /// and the one signalled after the image's key, before the copy (0: none).
        void Presented(uint32_t number, int64_t clientQpc, int64_t callQpc, uint64_t fence, uint64_t fenceKey = 0);

        /// A new swap chain (a new window): its presents are numbered again.
        void NewSwapChain()
        {
            m_records   = {};
            m_haveShown = false;
            m_haveSync  = false;
        }

        /// The statistics read after that present. `gpuDone(fence, qpc)` gives the QPC at which the fence value was
        /// seen completed (false: not known). True when the presentation mode of the frame on screen changed (the
        /// previous one in `previousMode`).
        using GpuDone = std::function<bool(uint64_t fence, int64_t& qpc)>;
        bool Observed(const FrameStats& s, const GpuDone& gpuDone, uint32_t& previousMode);

        /// Two periodic texts (each under wxl-core's 1024 bytes): counts, then times; the counters start again.
        std::string CountsText();
        std::string TimesText();

        static const char* ModeName(uint32_t mode);
        uint32_t           Mode() const { return m_mode; }
        uint32_t           PresentsInMode() const { return m_presentsInMode; }
        double             RefreshHz() const { return m_periodQpc > 0 ? m_qpcPerUs * 1e6 / m_periodQpc : 0.0; }

    private:
        struct Record
        {
            uint32_t number = 0;
            int64_t  client = 0, call = 0;
            uint64_t fence  = 0, fenceKey = 0;
            bool     used   = false;
        };
        static uint32_t ModeIndex(uint32_t mode) { return mode < 4 ? mode : 4; }
        void            Shown(const FrameStats& s, const GpuDone& gpuDone);

        double m_qpcPerUs;
        std::array<Record, kHistory> m_records{};

        // Refresh period, measured from the statistics' (SyncRefreshCount, SyncQPCTime) pairs.
        bool     m_haveSync = false;
        uint32_t m_lastSyncRefresh = 0;
        int64_t  m_lastSyncQpc     = 0;
        double   m_periodQpc       = 0;  ///< the last period measured, kept across lines
        double   m_sumDq = 0, m_sumDr = 0;

        bool     m_haveShown = false;
        uint32_t m_lastShown = 0;
        uint32_t m_mode = 0xFFu, m_presentsInMode = 0;

        // Since the last line.
        uint32_t m_presents = 0, m_reads = 0, m_readFailures = 0, m_seen = 0, m_unseen = 0, m_unmatched = 0, m_uncorrected = 0;
        uint32_t m_noGpu = 0;
        long     m_lastFailure = 0;
        uint32_t m_readsByMode[kModes]  = {};
        uint32_t m_shownByMode[kModes]  = {};
        uint32_t m_lag[4]               = {};  ///< SyncRefreshCount - PresentRefreshCount: 0, 1, 2, 3+ (or below 0)
        Dist     m_queue, m_readUs;
        Dist     m_clientToCall, m_clientToGpu, m_gpuToScreen, m_callToScreen, m_clientToScreen;
        Dist     m_clientToKey, m_keyToCopy;  ///< the image's key taken on the GPU, then the copy done
        Dist     m_clientToScreenByMode[kModes];
    };
}
