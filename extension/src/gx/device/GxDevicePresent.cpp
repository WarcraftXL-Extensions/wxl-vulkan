// Frame presentation, scene clear, pixel readback, and live stream callbacks for GxDeviceVk.

#include "gx/device/GxDeviceInternal.hpp"

#include "wxl/host/capture/Png.hpp"

#include <chrono>

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    namespace
    {
        std::string KeyframePng()
        {
            const std::string& file = cap::LastCaptureFile();
            const size_t       dot  = file.rfind(".gxcap");
            return dot == std::string::npos ? file + "-switch.png" : file.substr(0, dot) + "-switch.png";
        }
    }

    bool LiveWrite(void*, const void* data, uint32_t size) { return B().display && B().display->Write(data, size); }

    void LiveEnd(void*, uint32_t frame, uint32_t, uint32_t, uint64_t requestQpc, uint64_t captureMicros, uint64_t bytes)
    {
        Backend& b = B();
        b.submitted      = frame;
        b.lastRequestQpc = requestQpc;
        b.streamBytes += bytes;
        b.captureUs.Add(static_cast<double>(captureMicros));
        if (b.display)
        {
            b.display->Submitted(frame);
            const auto ring = b.display->TakeRingAtPresent();
            if (ring.valid && ring.frameBytes)
            {
                b.backlogKiB.Add(ring.backlog / 1024.0);
                b.frameKiB.Add(ring.frameBytes / 1024.0);
                b.behindFromPct.Add(100.0 * ring.behindFrom / ring.frameBytes);
            }
        }
    }

    void __fastcall VkDeviceReadPixels(void* self, void*, int32_t* rect, void* pixels)
    {
        reinterpret_cast<void(__fastcall*)(void*, void*, int32_t*)>(kClampRectToWindow)(self, nullptr, rect);
        const uint32_t height = static_cast<uint32_t>(rect[2] - rect[0]);
        const uint32_t width  = static_cast<uint32_t>(rect[3] - rect[1]);
        reinterpret_cast<void(__fastcall*)(void*, void*, uint32_t)>(kPixelsSetCount)(pixels, nullptr, width * height);
        auto* out = *reinterpret_cast<uint32_t**>(static_cast<uint8_t*>(pixels) + 8);
        if (!width || !height || !out) return;

        Backend&              b     = B();
        const uint32_t        slot  = b.presentFrame & 1u;
        std::string           error = "the display is not started or no frame is under way";
        std::vector<uint32_t> image;
        const auto            t0 = std::chrono::steady_clock::now();
        bool                  ok = false;
        uint32_t              frame = 0;
        if (b.display && b.display->Started() && cap::InFrame())
        {
            FlushShadowConstants();
            cap::Present(self, slot);
            frame = b.submitted;
            ok    = b.display->ReadBack(frame, slot, image, error);
            cap::ContinueFrame(self);
        }
        const uint32_t imageW = ok ? b.display->Width() : 0;
        const uint32_t imageH = ok ? b.display->Height() : 0;
        if (ok && width <= imageW && height <= imageH && image.size() >= static_cast<size_t>(imageW) * imageH)
        {
            for (uint32_t y = 0; y < height; ++y) std::memcpy(out + y * width, &image[static_cast<size_t>(y) * imageW], width * 4u);
        }
        else
        {
            std::memset(out, 0xFF, static_cast<size_t>(width) * height * 4u);
            ok = false;
        }
        ++b.readPixels;
        uint32_t clear = 0;
        for (size_t i = 0, n = static_cast<size_t>(width) * height; i < n; ++i) clear += (out[i] >> 24) != 0xFFu;
        if (b.readPixels <= 20 || b.readPixels % 100 == 0)
            wxl::Log::Info("gx switch: DeviceReadPixels {}x{} (call {}): {} in {:.1f} ms, {} texel(s) with an alpha under 0xFF{}{}", width, height, b.readPixels,
                           ok ? std::format("frame {} read back from image {}", frame, slot) : std::string("white, as the client for an unread format"),
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), clear,
                           ok ? "" : ": ", ok ? "" : error);
    }

    int32_t __fastcall VkDeviceReadDepths(void*, void*, void*, void*) { return 0; }

    void __fastcall VkScenePresent(void* self, void*)
    {
        if (!gxd::HasContext(self)) return;
        Backend& b = B();
        void* const* vtable = *reinterpret_cast<void* const* const*>(self);
        reinterpret_cast<void(__fastcall*)(void*, void*)>(vtable[4])(self, nullptr);
        HardwareCursor::Update(self);
        reinterpret_cast<void(__fastcall*)(void*, void*)>(kBaseScenePresent)(self, nullptr);
        gxd::WaitForFpsCap(self);
        FlushShadowConstants();

        const uint32_t slot = (b.presentFrame++) & 1u;
        cap::Present(self, slot);
        {
            const cap::FrameCosts costs = cap::TakeFrameCosts();
            b.drawUs.Add(costs.drawUs);
            b.dataUs.Add(costs.dataUs);
            b.uploadUs.Add(costs.uploadUs);
            b.streamUs.Add(costs.streamUs);
            b.constantsUs.Add(costs.constantsUs);
            b.uploads += costs.uploads;
            const uint64_t kinds[7] = { costs.stateBytes, costs.renderStateBytes, costs.constantBytes, costs.dataBytes,
                                        costs.textureBytes, costs.drawBytes, costs.otherBytes };
            for (int i = 0; i < 7; ++i) b.kindBytes[i] += kinds[i];
            b.dataSkippedBytes += costs.dataSkippedBytes;
        }

        if (b.display && b.display->Started() && b.submitted)
        {
            const uint32_t interval = gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_format + off::CGxFormat::fields::m_vsync) ? 1u : 0u;
            const bool     keyframe = cap::LastKeyframe() == b.submitted && b.keyframeShown != b.submitted;
            const bool     check    = b.displayCheck && (DisplayCheck::Due(b.submitted) || b.worldEnterChecks > 0);
            std::vector<uint32_t> image;
            sw::ShowTimes         times;
            sw::DisplayProbe      probe;
            std::string           error;
            if (!b.display->Show(b.submitted, slot, interval, times, error, keyframe ? &image : nullptr, check ? &probe : nullptr))
                FailGame(error);
            constexpr double kStallUs = 250000.0;
            if (times.waitHostUs > kStallUs || times.acquireUs > kStallUs || times.copyUs > kStallUs || times.presentUs > kStallUs)
                wxl::Log::Warn("gx switch: frame {}: the way to the screen held the main thread: waiting for the engine {:.1f} ms, "
                               "AcquireSync {:.1f} ms, copy {:.1f} ms, Present {:.1f} ms (hr=0x{:08X}); {}",
                               b.submitted, times.waitHostUs / 1000.0, times.acquireUs / 1000.0, times.copyUs / 1000.0, times.presentUs / 1000.0,
                               static_cast<uint32_t>(times.present), b.display->GpuState());
            if (b.displayCheck)
            {
                const HWND hwnd = gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd);
                DisplayCheck::Watch(b.submitted, hwnd);
                if (check)
                {
                    if (b.worldEnterChecks > 0) --b.worldEnterChecks;
                    DisplayCheck::Full(b.submitted, hwnd, probe, times);
                }
            }
            if (keyframe)
            {
                b.keyframeShown       = b.submitted;
                const std::string png = KeyframePng();
                const bool        ok  = !image.empty() && wxl::host::capture::WritePngBgra(png, b.display->Width(), b.display->Height(), image.data());
                wxl::Log::Info("gx switch: the image of keyframe {} as the engine rendered it -> {}{}", b.submitted, png, ok ? "" : " (NOT written)");
            }
            ++b.frames;
            b.occluded += times.present == DXGI_STATUS_OCCLUDED;
            {
                uint32_t lastPresent = 0, shownPresent = 0;
                int64_t  shownQpc = 0;
                long     hr = 0;
                if (b.display->PresentStatistics(lastPresent, shownPresent, shownQpc, hr))
                {
                    b.presentQpcs[lastPresent % b.presentQpcs.size()] = { lastPresent, b.lastRequestQpc };
                    if (shownPresent != b.lastShownPresent)
                    {
                        b.lastShownPresent = shownPresent;
                        const auto& known  = b.presentQpcs[shownPresent % b.presentQpcs.size()];
                        if (known.first == shownPresent && known.second && shownQpc > static_cast<int64_t>(known.second))
                        {
                            LARGE_INTEGER freq{};
                            QueryPerformanceFrequency(&freq);
                            b.onScreenUs.Add(static_cast<double>(shownQpc - static_cast<int64_t>(known.second)) * 1e6 / static_cast<double>(freq.QuadPart));
                            ++b.presentsMatched;
                        }
                    }
                }
                else
                {
                    ++b.statsFailures;
                    b.statsError = hr;
                }
            }
            if (b.latency && times.presentCallQpc)
            {
                sw::FrameStats stats;
                if (b.display->ReadFrameStats(stats))
                {
                    if (stats.valid && stats.lastPresent != b.latencyLastPresent)
                    {
                        b.latencyLastPresent = stats.lastPresent;
                        b.latency->Presented(stats.lastPresent, static_cast<int64_t>(b.lastRequestQpc), times.presentCallQpc, times.fence,
                                             times.fenceKey);
                    }
                    const uint32_t inPrevious = b.latency->PresentsInMode();
                    uint32_t       previous   = 0xFFu;
                    const bool     changed    = b.latency->Observed(
                        stats, [&](uint64_t fence, int64_t& qpc) { return b.display->GpuDoneQpc(fence, qpc); }, previous);
                    if (changed)
                    {
                        ++b.modeChanges;
                        constexpr uint32_t kModeLines = 60;
                        if (b.modeLines < kModeLines)
                        {
                            ++b.modeLines;
                            wxl::Log::Info("gx switch: DXGI presentation {} -> {} at frame {} (present {} on screen, {} made) after {} frames "
                                           "seen {}{}; {}",
                                           sw::PresentLatency::ModeName(previous), sw::PresentLatency::ModeName(stats.mode), b.submitted,
                                           stats.presentCount, stats.lastPresent, inPrevious, sw::PresentLatency::ModeName(previous),
                                           b.modeLines == kModeLines ? " (the last such line)" : "",
                                           Cover(gxd::Field<HWND>(self, off::CGxDeviceD3d::fields::m_hwnd)));
                        }
                    }
                }
            }
            b.waitHostUs.Add(times.waitHostUs);
            b.acquireUs.Add(times.acquireUs);
            b.copyUs.Add(times.copyUs);
            b.presentUs.Add(times.presentUs);
            b.ageUs.Add(times.waitHostUs + times.acquireUs + times.copyUs);
        }

        gxd::Field<int32_t>(self, off::CGxDevice::fields::m_context) = 1;
        gxd::Field<int32_t>(self, off::CGxDevice::fields::m_intF5C)  = 0;
        cap::SceneBegin(self);
    }

    void __fastcall VkSceneClear(void* self, void*, uint32_t mask, uint32_t argb)
    {
        if (!gxd::HasContext(self) || gxd::Field<int32_t>(self, off::CGxDevice::fields::m_intF5C)) return;
        gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_hwMasterEnables) =
            gxd::Field<uint32_t>(self, off::CGxDevice::fields::m_appMasterEnables);
        cap::Clear(self, mask, argb);
    }
}
