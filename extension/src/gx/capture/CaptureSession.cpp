// The capture's public API, session control: the log, the root folder, the mirror, a recorded session (Start, Stop), the
// live mirror of the switch (StartLiveMirror, StopLiveMirror, the keyframe, direct mode) and the delta switch. It writes
// no chunk: the per-frame files do (CaptureFrame, CaptureDraws, CaptureEvents).

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/FrameStream.hpp"
#include "gx/capture/Textures.hpp"
#include "gx/capture/StateDeltas.hpp"

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    void SetLogger(LogFn fn) { g_logger = fn; }
    void SetCaptureRoot(const std::wstring& folder) { g_rootFolder = folder; }
    void SetFormatTables(const FormatTables* tables) { g_customTables = tables; }
    bool Mirror() { return g_mirror; }
    bool Active() { return g_active; }
    bool ActiveOrMirror() { return g_active || g_mirror; }
    uint32_t CompletedFrames() { return s_completedFrames; }
    const std::string& LastFolder() { return s_lastFolder; }
    const std::string& LastCaptureFile() { return s_lastCaptureFile; }
    const std::string& LastPngFile() { return s_lastPngFile; }

    void SetMirror(bool on)
    {
        if (on == g_mirror) return;
        LogLine("gx capture: mirror %d -> %d (%s)", g_mirror ? 1 : 0, on ? 1 : 0,
                on ? "dynamic/stream pools mirrored" : "mirror released");
        g_mirror = on;
        if (!on)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_mirror.clear();
            if (!g_active) s_locked.clear();
        }
    }

    bool Start(uint32_t frames)
    {
        if (!frames || s_state != State::Idle) return false;
        s_sessionFrames = frames;
        s_sessionFrame  = 0;
        s_state         = State::Armed;
        g_active        = true;
        LogLine("gx capture: armed for %u frame(s) (mirror %s)", frames, g_mirror ? "on" : "off");
        return true;
    }

    void Stop()
    {
        if (s_state == State::LiveMirror) return;
        s_state   = State::Idle;
        s_inFrame = false;
        g_active  = false;
        ResetFrame();
        if (!g_mirror)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_locked.clear();
        }
    }


    bool StartLiveMirror(LiveWriteFn writeFn, LiveEndFrameFn endFn, void* user)
    {
        if (!writeFn) return false;
        if (s_state == State::Armed || s_state == State::Recording) Stop();
        if (s_state == State::LiveMirror) StopLiveMirror();

        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        s_qpcFreq = freq.QuadPart ? static_cast<uint64_t>(freq.QuadPart) : 1;

        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_liveDestroyedPools.clear();
            s_liveDestroyedTex.clear();
            s_livePreFrameDirtyPools.clear();
            s_livePreFrameUpdatedTex.clear();
        }
        ResetFrame(false);
        s_liveHeaderSent   = false;
        s_liveFrameCounter = 0;
        s_frameCpuQpc      = 0;
        s_liveWriteFn      = writeFn;
        s_liveEndFn        = endFn;
        s_liveUser         = user;
        s_state            = State::LiveMirror;
        g_active           = true;
        SetMirror(true);
        LogLine("gx capture: live mirror active (persistent caches between frames)");
        return true;
    }

    void StopLiveMirror()
    {
        if (s_state != State::LiveMirror) return;
        s_state            = State::Idle;
        s_inFrame          = false;
        g_active           = false;
        s_liveWriteFn      = nullptr;
        s_liveEndFn        = nullptr;
        s_liveUser         = nullptr;
        s_liveHeaderSent   = false;
        s_liveFrameCounter = 0;
        if (s_keyFrame) KeyAbandon();
        ResetFrame(false);
        TrimBlockPool();
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_liveDestroyedPools.clear();
            s_liveDestroyedTex.clear();
            s_livePreFrameDirtyPools.clear();
            s_livePreFrameUpdatedTex.clear();
        }
        LogLine("gx capture: live mirror stopped");
    }

    bool LiveMirrorActive() { return s_state == State::LiveMirror; }


    void SetDeltas(bool on)
    {
        if (on == s_fineDeltas) return;
        s_fineDeltas = on;
        // The state's copies are rebuilt whole at the next sync in either way (their runs differ).
        s_lastState.clear();
        s_lastStates.clear();
    }

    bool Deltas() { return s_fineDeltas; }


    bool ArmLiveKeyframe()
    {
        if (s_state != State::LiveMirror) return false;
        s_keyArmed = true;
        return true;
    }

    uint32_t LastKeyframe() { return s_keyWritten; }

    void SetDirectMode(bool on)
    {
        g_directMode = on;
        if (!on)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_directTextures.clear();
        }
    }

    bool DirectMode() { return g_directMode; }

    bool InFrame() { return s_inFrame; }
} // namespace wxl::vulkan::extension::gx::capture
