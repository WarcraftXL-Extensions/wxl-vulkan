// Runtime options (Render.Switch*) and periodic telemetry roll for GxDeviceVk.

#include "gx/device/GxDeviceInternal.hpp"

namespace wxl::vulkan::extension::gx::vkdevice
{
    using namespace internal;

    bool Active() { return B().display && B().display->Started(); }

    bool ArmKeyframe() { return cap::ArmLiveKeyframe(); }

    void SetCaptureDeltas(bool on)
    {
        static int last = -1;
        if (last == static_cast<int>(on)) return;
        last = on;
        cap::SetDeltas(on);
        wxl::Log::Info("gx switch: the capture sends {} (Render.SwitchCaptureDeltas {})",
                       on ? "only what changed: the device state and the render states by field, the pool bytes written where they "
                            "differ from the host's"
                          : "as before: the device state and the render states by blocks of 64 bytes, every pool byte written",
                       on ? 1 : 0);
    }

    void SetOptions(int framesInFlight, int shadowAnisotropy)
    {
        Backend& b = B();
        framesInFlight   = std::clamp(framesInFlight, 2, 3);
        shadowAnisotropy = std::clamp(shadowAnisotropy, 0, 16);
        if (framesInFlight == b.framesInFlight && shadowAnisotropy == b.shadowAnisotropy) return;
        const bool started = b.display && b.display->Started();
        if (framesInFlight != b.framesInFlight)
            wxl::Log::Info("gx switch: frames in flight on the host {} (Render.SwitchFramesInFlight){}", framesInFlight,
                           started ? ": read when the switch starts, from the next launch" : "");
        if (shadowAnisotropy != b.shadowAnisotropy)
            wxl::Log::Info("gx switch: textures read in the passes whose depth target is a texture (the shadow maps): {} "
                           "(Render.SwitchShadowAnisotropy)",
                           shadowAnisotropy ? std::format("anisotropy at most {}", shadowAnisotropy)
                                            : std::string("anisotropy as the textures ask, as D3D9"));
        if (b.framesInFlight < 0 || !started) b.framesInFlightSent = framesInFlight;
        b.framesInFlight   = framesInFlight;
        b.shadowAnisotropy = shadowAnisotropy;
        if (b.display) b.display->SetOptions(static_cast<uint32_t>(b.framesInFlightSent), static_cast<uint32_t>(shadowAnisotropy));
    }

    std::string KindsText(const Backend& b)
    {
        const double n = b.frames ? static_cast<double>(b.frames) * 1024.0 : 1024.0;
        return std::format("state {:.0f}, render states {:.0f}, constants {:.0f}, pool data {:.0f} (not sent, the host held them: {:.0f}), "
                           "textures {:.0f}, draws {:.0f}, the rest {:.0f}",
                           b.kindBytes[0] / n, b.kindBytes[1] / n, b.kindBytes[2] / n, b.kindBytes[3] / n, b.dataSkippedBytes / n,
                           b.kindBytes[4] / n, b.kindBytes[5] / n, b.kindBytes[6] / n);
    }

    void SetPipelineWarm(bool on)
    {
        Backend& b = B();
        if (b.pipelineWarm == (on ? 1 : 0)) return;
        const bool started = b.display && b.display->Started();
        wxl::Log::Info("gx switch: pipelines {} (Render.SwitchPipelineWarm){}",
                       on ? "of the last sessions built again at the start, on a thread of the host's own (the frames that need them find them made)"
                          : "built in the frame that first needs them",
                       started ? ": read when the switch starts, from the next launch" : "");
        b.pipelineWarm = on ? 1 : 0;
        if (b.display && !started) b.display->SetPipelineWarm(on);
    }

    void SetDisplayCheck(bool on)
    {
        Backend&   b    = B();
        static int last = -1;
        if (last == static_cast<int>(on)) return;
        last           = on;
        b.displayCheck = on;
        wxl::Log::Info("gx switch: display check (Render.SwitchDisplayCheck): {}",
                       on ? "the window, the swap chain, the image published, the back buffer and the screen read at frames 1 to 600, every 600 "
                            "up to 12000 and at the world's entry (lines \"display check\", \"display watch\", \"window\")"
                          : "off");
    }

    void SetAlphaTestVariants(bool on)
    {
        Backend& b = B();
        if (b.alphaTestVariants == (on ? 1 : 0)) return;
        wxl::Log::Info("gx switch: pixel programs' alpha test (Render.SwitchAlphaTestVariants): {}",
                       on ? "only in the draws that have it on (a draw whose test is off takes its program without it, the "
                            "GPU testing depth before the program)"
                          : "in every draw, also when it is off (the GPU testing depth after the program)");
        b.alphaTestVariants = on ? 1 : 0;
        if (b.display) b.display->SetAlphaTestVariants(on);
    }

    void SetNativePasses(bool on)
    {
        Backend& b = B();
        if (b.nativePasses == (on ? 1 : 0)) return;
        wxl::Log::Info("gx switch: native passes (wxl.gxnative v1): {} (Render.SwitchNativePasses)",
                       on ? "offered: an extension's pass goes into the stream where it is asked for (the host runs it; without a "
                            "runner yet it is skipped and said in the host's log)"
                          : "off: Available() answers 0, the extensions draw nothing of their own in the switch, as before");
        b.nativePasses = on ? 1 : 0;
        if (b.display) b.display->SetNativePasses(on);
    }

    void SetKeyedMutex(int mode)
    {
        Backend& b = B();
        if (b.keyedMutex == mode) return;
        const bool started = b.display && b.display->Started();
        wxl::Log::Info("gx switch: shared image (Render.SwitchKeyedMutex {}): {}{}", mode,
                       mode == 1   ? "with a keyed mutex when the GPU has one"
                       : mode == 0 ? "plain, the host waiting for each frame's GPU work before handing it over"
                                   : "with a keyed mutex when the GPU has one, plain under Wine",
                       started ? ": read when the switch starts, from the next launch" : "");
        b.keyedMutex = mode;
        if (b.display && !started) b.display->SetKeyedMutexMode(mode);
    }

    NativeTarget Native()
    {
        Backend&     b = B();
        NativeTarget t;
        t.active    = b.nativePasses == 1 && b.display && b.display->Started();
        t.device    = b.device;
        t.width     = b.display ? b.display->Width() : 0;
        t.height    = b.display ? b.display->Height() : 0;
        t.presented = b.presentFrame;
        return t;
    }

    std::string Roll(const char* when)
    {
        Backend& b = B();
        if (b.displayCheck && std::strcmp(when, "world enter") == 0) b.worldEnterChecks = 3;
        if (!b.frames) return {};
        if (b.latency)
        {
            wxl::Log::Info("gx switch present path ({}): {} presentation changes; {}", when, b.modeChanges, b.latency->CountsText());
            wxl::Log::Info("gx switch present path times ({}): {}", when, b.latency->TimesText());
            LogHooks(when);
            b.modeChanges = 0;
        }
        const std::string line = std::format(
            "gx switch ({}): {} frames shown ({} occluded), stream {} KiB/frame ({}), {}x{}, keyed mutex {}; the main thread per frame "
            "(us p50/p99/max): capture {} (draws {} and constants {} timed one call in {}, scaled; pool data {}, texture uploads {} for {} textures, stream writes {}), waiting "
            "for the host {}, acquire {}, copy {}, present {}; image age {}; from the client's present to the image on the screen "
            "(DXGI frame statistics) {} us over {} presents{}; the stream ring at the client's present (p50/p99/max): "
            "unread by the host {} KiB of a frame of {} KiB, the host behind the client from {} % of the frame's bytes (100: never); "
            "texture uploads by callback: {}",
            when, b.frames, b.occluded, b.frames ? (b.streamBytes / b.frames) >> 10 : 0, KindsText(b), b.display ? b.display->Width() : 0,
            b.display ? b.display->Height() : 0, b.display && b.display->KeyedMutex() ? 1 : 0, b.captureUs.Text(), b.drawUs.Text(),
            b.constantsUs.Text(), cap::CostSample(), b.dataUs.Text(), b.uploadUs.Text(), b.uploads, b.streamUs.Text(), b.waitHostUs.Text(),
            b.acquireUs.Text(), b.copyUs.Text(), b.presentUs.Text(), b.ageUs.Text(), b.onScreenUs.Text(), b.presentsMatched,
            b.statsFailures ? std::format(" ({} without statistics, last hr 0x{:08X})", b.statsFailures, static_cast<uint32_t>(b.statsError)) : std::string(),
            b.backlogKiB.Text(), b.frameKiB.Text(),
            b.behindFromPct.Text(), cap::TakeUploadsByCallback());
        b.frames          = 0;
        b.occluded        = 0;
        b.presentsMatched = 0;
        b.statsFailures   = 0;
        b.streamBytes     = 0;
        b.uploads         = 0;
        for (auto& k : b.kindBytes) k = 0;
        b.dataSkippedBytes = 0;
        return line;
    }
}
