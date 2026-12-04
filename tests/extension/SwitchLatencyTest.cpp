// wxl-vulkan-switch-latency-x86: the accounting of a present's way to the screen, on statistics made up here: the
// vblank DXGI timed after the frame's own is taken back, a frame put on screen before the vblank DXGI timed stays
// (negative), the presentation modes and their changes, the queue, the presents never named.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "gx/switch/SwitchLatency.hpp"

#include <cstdint>
#include <string>

namespace sw = wxl::vulkan::extension::gx::sw;

namespace
{
    constexpr int64_t kQpcPerSecond = 10'000'000;  // 0.1 us
    constexpr int64_t kPeriod       = 100'000;     // 100 Hz

    sw::FrameStats Stats(uint32_t last, uint32_t shown, uint32_t shownAt, uint32_t sync, uint32_t mode)
    {
        sw::FrameStats s;
        s.valid               = true;
        s.lastPresent         = last;
        s.presentCount        = shown;
        s.presentRefreshCount = shownAt;
        s.syncRefreshCount    = sync;
        s.syncQpc             = static_cast<int64_t>(sync) * kPeriod;
        s.mode                = mode;
        return s;
    }

    const sw::PresentLatency::GpuDone kNoGpu = [](uint64_t, int64_t&) { return false; };
}

TEST_CASE("the vblank DXGI timed after the frame's own is taken back")
{
    sw::PresentLatency l(kQpcPerSecond);
    uint32_t           previous = 0;
    // Refresh period learnt from 10 reads one vblank apart, each naming a new present shown at its own vblank.
    for (uint32_t i = 1; i <= 10; ++i)
    {
        l.Presented(i, static_cast<int64_t>(i) * kPeriod - 30'000, static_cast<int64_t>(i) * kPeriod - 20'000, 0);
        l.Observed(Stats(i, i, i, i, 0), kNoGpu, previous);
    }
    CHECK(l.RefreshHz() == doctest::Approx(100.0));
    l.CountsText();
    l.TimesText();
    // Present 11 made 3 ms before vblank 11, shown at vblank 11, but DXGI sampled vblank 13: 3 ms, not 23.
    l.Presented(11, 11 * kPeriod - 30'000, 11 * kPeriod - 20'000, 0);
    l.Observed(Stats(11, 11, 11, 13, 0), kNoGpu, previous);
    const std::string counts = l.CountsText();
    CHECK(counts.find("0: 0, 1: 0, 2: 1") != std::string::npos);
    const std::string times = l.TimesText();
    CHECK(times.find("client's present -> on screen 3000/3000/3000/3000") != std::string::npos);
}

TEST_CASE("a frame on screen before the vblank DXGI timed stays, negative")
{
    sw::PresentLatency l(kQpcPerSecond);
    uint32_t           previous = 0;
    // Tearing: the present at vblank 5 + 4 ms is on screen at once; DXGI names vblank 5 for it.
    l.Presented(1, 5 * kPeriod + 40'000, 5 * kPeriod + 41'000, 0);
    l.Observed(Stats(1, 1, 5, 5, 2), kNoGpu, previous);
    l.CountsText();
    CHECK(l.TimesText().find("D3D11 Present call -> on screen -4100/-4100/-4100/-4100") != std::string::npos);
}

TEST_CASE("modes, their changes, the queue and the presents never named")
{
    sw::PresentLatency l(kQpcPerSecond);
    uint32_t           previous = 7;
    l.Presented(1, 1, 2, 0);
    CHECK(l.Observed(Stats(1, 1, 1, 1, 0), kNoGpu, previous));  // unknown -> composed
    CHECK(previous == 0xFFu);
    l.Presented(2, 1, 2, 0);
    CHECK_FALSE(l.Observed(Stats(2, 1, 1, 2, 0), kNoGpu, previous));  // present 1 still on screen: 1 waiting
    l.Presented(3, 1, 2, 0);
    l.Presented(4, 1, 2, 0);
    CHECK(l.Observed(Stats(4, 4, 4, 4, 2), kNoGpu, previous));  // composed -> independent flip; 2 and 3 never named
    CHECK(previous == 0u);
    CHECK(l.Mode() == 2u);
    const std::string counts = l.CountsText();
    CHECK(counts.find("2 seen on screen by the statistics (2 never named") != std::string::npos);
    CHECK(counts.find("composed 1/2") != std::string::npos);
    CHECK(counts.find("independent flip 1/1") != std::string::npos);
    CHECK(counts.size() < 1000);
}

TEST_CASE("the GPU's time splits the way")
{
    sw::PresentLatency l(kQpcPerSecond);
    uint32_t           previous = 0;
    l.Presented(1, 1'000'000, 1'010'000, 9, 8);
    const sw::PresentLatency::GpuDone gpu = [](uint64_t fence, int64_t& qpc) {
        if (fence != 9 && fence != 8) return false;
        qpc = fence == 9 ? 1'030'000 : 1'028'000;
        return true;
    };
    l.Observed(Stats(1, 1, 11, 11, 0), gpu, previous);  // on screen at 1 100 000
    l.CountsText();
    const std::string times = l.TimesText();
    CHECK(times.find("D3D11 Present call 1000/1000/1000/1000 -> D3D11 copy done on the GPU 3000/3000/3000/3000 (0 without") !=
          std::string::npos);
    CHECK(times.find("D3D11 copy done -> on screen 7000/7000/7000/7000") != std::string::npos);
    CHECK(times.find("(the engine's Vulkan work done) 2800/2800/2800/2800, then -> the copy done 200/200/200/200") != std::string::npos);
    CHECK(times.size() < 1000);
}
