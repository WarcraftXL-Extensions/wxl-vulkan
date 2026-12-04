// Where a frame of the Vulkan switch waits between the client's present and the screen (SwitchLatency.hpp).

#include "gx/switch/SwitchLatency.hpp"

#include <algorithm>
#include <format>

namespace wxl::vulkan::extension::gx::sw
{
    std::string Dist::Text()
    {
        if (values.empty()) return "-";
        std::sort(values.begin(), values.end());
        const size_t n   = values.size();
        const float  p1  = values[(n * 1) / 100];
        const float  p50 = values[n / 2];
        const float  p99 = values[(n * 99) / 100];
        const float  max = values.back();
        values.clear();
        return std::format("{:.0f}/{:.0f}/{:.0f}/{:.0f}", p1, p50, p99, max);
    }

    const char* PresentLatency::ModeName(uint32_t mode)
    {
        switch (mode)
        {
            case 0: return "composed";
            case 1: return "overlay";
            case 2: return "independent flip";
            case 3: return "composition failure";
            default: return "unknown";
        }
    }

    void PresentLatency::Presented(uint32_t number, int64_t clientQpc, int64_t callQpc, uint64_t fence, uint64_t fenceKey)
    {
        ++m_presents;
        Record& r = m_records[number % kHistory];
        r         = { number, clientQpc, callQpc, fence, fenceKey, false };
    }

    bool PresentLatency::Observed(const FrameStats& s, const GpuDone& gpuDone, uint32_t& previousMode)
    {
        ++m_reads;
        m_readUs.Add(s.readUs);
        if (!s.valid)
        {
            ++m_readFailures;
            m_lastFailure = s.hr;
            return false;
        }
        // The presents made and not yet on screen, this one included.
        if (s.lastPresent >= s.presentCount) m_queue.Add(static_cast<double>(s.lastPresent - s.presentCount));
        ++m_readsByMode[ModeIndex(s.mode)];

        // The refresh period: the QPC between two sampled vblanks over their count (a run of more than 1000 vblanks
        // without a read is left out: a pause, a minimised window).
        if (m_haveSync && s.syncRefreshCount > m_lastSyncRefresh && s.syncQpc > m_lastSyncQpc &&
            s.syncRefreshCount - m_lastSyncRefresh <= 1000)
        {
            m_sumDq += static_cast<double>(s.syncQpc - m_lastSyncQpc);
            m_sumDr += static_cast<double>(s.syncRefreshCount - m_lastSyncRefresh);
            if (m_sumDr >= 8) m_periodQpc = m_sumDq / m_sumDr;
        }
        m_haveSync        = true;
        m_lastSyncRefresh = s.syncRefreshCount;
        m_lastSyncQpc     = s.syncQpc;

        if (m_haveShown && s.presentCount == m_lastShown) return false;
        Shown(s, gpuDone);
        previousMode = m_mode;
        if (s.mode == m_mode)
        {
            ++m_presentsInMode;
            return false;
        }
        m_mode           = s.mode;
        m_presentsInMode = 1;
        return true;
    }

    void PresentLatency::Shown(const FrameStats& s, const GpuDone& gpuDone)
    {
        // Presents the statistics never named as the last one on screen: replaced before a vblank (interval 0), or
        // shown and replaced between two reads (one read a present, at a rate below the refresh).
        if (m_haveShown && s.presentCount > m_lastShown + 1) m_unseen += s.presentCount - m_lastShown - 1;
        m_haveShown = true;
        m_lastShown = s.presentCount;
        ++m_seen;
        ++m_shownByMode[ModeIndex(s.mode)];

        const int64_t lag = static_cast<int64_t>(s.syncRefreshCount) - static_cast<int64_t>(s.presentRefreshCount);
        ++m_lag[lag < 0 || lag >= 3 ? 3 : static_cast<uint32_t>(lag)];
        int64_t shownQpc = s.syncQpc;
        if (lag != 0)
        {
            if (m_periodQpc > 0 && lag > 0 && lag < 1000) shownQpc -= static_cast<int64_t>(static_cast<double>(lag) * m_periodQpc);
            else ++m_uncorrected;
        }

        Record& r = m_records[s.presentCount % kHistory];
        if (r.number != s.presentCount || r.used || !r.client)
        {
            ++m_unmatched;
            return;
        }
        r.used        = true;
        const auto us = [&](int64_t qpc) { return static_cast<double>(qpc) / m_qpcPerUs; };
        m_clientToCall.Add(us(r.call - r.client));
        m_callToScreen.Add(us(shownQpc - r.call));
        m_clientToScreen.Add(us(shownQpc - r.client));
        m_clientToScreenByMode[ModeIndex(s.mode)].Add(us(shownQpc - r.client));
        int64_t gpu = 0, key = 0;
        if (r.fence && gpuDone && gpuDone(r.fence, gpu))
        {
            m_clientToGpu.Add(us(gpu - r.client));
            m_gpuToScreen.Add(us(shownQpc - gpu));
            if (r.fenceKey && gpuDone(r.fenceKey, key))
            {
                m_clientToKey.Add(us(key - r.client));
                m_keyToCopy.Add(us(gpu - key));
            }
        }
        else
        {
            ++m_noGpu;
        }
    }

    std::string PresentLatency::CountsText()
    {
        std::string modes;
        for (uint32_t i = 0; i < kModes; ++i)
            modes += std::format("{}{} {}/{}", i ? ", " : "", ModeName(i == 4 ? 0xFFu : i), m_shownByMode[i], m_readsByMode[i]);
        const std::string text = std::format(
            "{} presents, {} seen on screen by the statistics ({} never named: replaced before a vblank or between two reads; {} not "
            "matched to a present), {} reads failed{}; refresh {:.2f} Hz (measured on the statistics' vblanks); DXGI presentation "
            "(frames seen/reads): {}; at each present, presents made and not yet on screen (p1/p50/p99/max) {}; the statistics' vblank "
            "after the frame's own (SyncRefreshCount - PresentRefreshCount) 0: {}, 1: {}, 2: {}, 3+ or below: {} ({} not corrected); "
            "a read of the statistics {} us",
            m_presents, m_seen, m_unseen, m_unmatched, m_readFailures,
            m_readFailures ? std::format(" (last hr 0x{:08X})", static_cast<uint32_t>(m_lastFailure)) : std::string(), RefreshHz(), modes,
            m_queue.Text(), m_lag[0], m_lag[1], m_lag[2], m_lag[3], m_uncorrected, m_readUs.Text());
        m_presents = m_reads = m_readFailures = m_seen = m_unseen = m_unmatched = m_uncorrected = 0;
        for (auto& v : m_readsByMode) v = 0;
        for (auto& v : m_shownByMode) v = 0;
        for (auto& v : m_lag) v = 0;
        m_sumDq = m_sumDr = 0;
        return text;
    }

    std::string PresentLatency::TimesText()
    {
        std::string byMode;
        for (uint32_t i = 0; i < kModes; ++i)
            if (!m_clientToScreenByMode[i].values.empty())
                byMode += std::format("{}{} {}", byMode.empty() ? "" : ", ", ModeName(i == 4 ? 0xFFu : i), m_clientToScreenByMode[i].Text());
        const std::string text = std::format(
            "us p1/p50/p99/max over the frames seen on screen: client's present -> D3D11 Present call {} -> D3D11 copy done on the GPU "
            "{} ({} without the fence's time; of it, client's present -> the image's key taken on the GPU (the engine's Vulkan work "
            "done) {}, then -> the copy done {}); D3D11 copy done -> on screen {}; D3D11 Present call -> on screen {}; client's present -> "
            "on screen {} (by presentation: {})",
            m_clientToCall.Text(), m_clientToGpu.Text(), m_noGpu, m_clientToKey.Text(), m_keyToCopy.Text(), m_gpuToScreen.Text(),
            m_callToScreen.Text(), m_clientToScreen.Text(),
            byMode.empty() ? std::string("-") : byMode);
        m_noGpu = 0;
        return text;
    }
}
