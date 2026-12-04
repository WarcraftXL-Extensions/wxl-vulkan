// The capture's instruments: where a frame's time goes by kind of work and by step of a
// draw, the bytes written into the stream by kind of chunk, the texels read through the client's callbacks, and the
// CpuTimer that measures a call (one in Gx.TimingSample for the draws and the constants writes, every call otherwise).
// It does not decide what to time or write a log line of its own beyond LogLine: the files that do the work take the
// timers; TakeFrameCosts and TakeUploadsByCallback (CaptureCosts.cpp) hand the figures out.

#pragma once

#include "gx/capture/CaptureState.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    inline uint64_t QpcNow()
    {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        return static_cast<uint64_t>(now.QuadPart);
    }

    /// Where the capture's time goes in a frame, live only: the draws (state, buffers, textures sent with
    /// them), the pool data, the texture uploads (texels read through the client's callbacks), the stream writes, the
    /// rest (scene begin, clears, targets, Present).
    enum CostKind : uint32_t { kCostDraw, kCostData, kCostUpload, kCostStream, kCostOther, kCostConstants, kCostKinds };
    inline uint64_t s_costQpc[kCostKinds] = {};

    /// With SetCostDetail (a bench), the steps of a draw.
    enum DrawStep : uint32_t { kStepShaders, kStepTextures, kStepBuffers, kStepState, kStepRenderStates, kStepRecord, kStepRest, kDrawSteps };
    inline bool     s_costDetail = false;
    inline uint64_t s_stepQpc[kDrawSteps] = {};

    /// The bytes written into the stream by chunk kind since the last TakeFrameCosts.
    enum ByteKind : uint32_t { kBytesState, kBytesRenderStates, kBytesConstants, kBytesData, kBytesTexture, kBytesDraw, kBytesOther, kByteKinds };
    inline uint64_t s_bytes[kByteKinds] = {};
    inline uint64_t s_dataSkipped        = 0;


    /// Counts the chunks of @p size bytes written into the stream (whole chunks: the writer flushes only between them).
    void TallyChunks(const uint8_t* data, size_t size);

    inline uint64_t StepNow() { return s_costDetail ? QpcNow() : 0; }
    inline void     StepEnd(DrawStep step, uint64_t& t)
    {
        if (!s_costDetail) return;
        const uint64_t now = QpcNow();
        s_stepQpc[step] += now - t;
        t = now;
    }
    inline uint32_t s_frameUploads        = 0;
    inline std::unordered_map<uintptr_t, uint32_t> s_uploadsByCallback;  ///< texture uploads by callback, since the last read

    /// The texels the capture reads through the client's callbacks (at an update, slot 0, or at a bind),
    /// since the last read: the slowest read, the time of its callback (Lock, Latch per level, Unlock: the client's
    /// own work, as D3D9's ITexUpload calls it) and of the extension's copies; the frame that read the most bytes.
    struct TexelRead
    {
        uintptr_t callback = 0;
        uint32_t  width = 0, height = 0, format = 0, levels = 0;
        uint64_t  bytes = 0, totalQpc = 0, callbackQpc = 0;
        bool      updating = false;
    };
    inline TexelRead s_slowestRead;
    inline uint64_t  s_readBytesTotal = 0, s_readQpcTotal = 0, s_readCallbackQpcTotal = 0;
    inline uint32_t  s_reads          = 0;
    inline uint64_t  s_frameReadBytes = 0, s_frameReadQpc = 0;  ///< this frame
    inline uint64_t  s_maxFrameReadBytes = 0, s_maxFrameReadQpc = 0;
    /// The texels sent at binds since the last read (their chunks written into the stream), and of them the
    /// bytes that went from their block straight into the stream.
    inline uint64_t  s_texSentBytes = 0, s_texSentQpc = 0, s_texDirectBytes = 0;

    /// A clock read costs 15 to 17 ns on a modern desktop CPU (QueryPerformanceCounter 15.5 ns, steady_clock 16.5 ns,
    /// rdtsc 7 ns), and a draw and a constants write are the two calls the client makes by the thousand a frame
    /// (1 700 draws, two reads each). Those two kinds time one call in s_costSample (Gx.TimingSample; 1 times every
    /// call) and the frame's figure is the timed calls' sum scaled by calls/timed (FoldSampledCosts, at Present). The
    /// other kinds (pool data, texture uploads, stream writes, the rest) are few a frame, and a long one (a 77 ms
    /// upload) must not be missed: they are timed every call, exactly.
    inline uint32_t s_costSample = 8;
    inline uint32_t s_costCalls[kCostKinds] = {};  ///< calls of a sampled kind since the frame began
    inline uint32_t s_costTimed[kCostKinds] = {};  ///< of them, the timed ones
    inline bool SampledKind(CostKind k) { return k == kCostDraw || k == kCostConstants; }

    struct CpuTimer
    {
        uint64_t t0 = 0;
        CostKind kind;
        explicit CpuTimer(CostKind k = kCostOther) : kind(k)
        {
            if (s_state != State::LiveMirror) return;
            if (SampledKind(k))
            {
                // The first call of a frame is timed, then every s_costSample-th (the draw bench times every call).
                const uint32_t n = s_costCalls[k]++;
                if (!s_costDetail && n % s_costSample != 0) return;
                ++s_costTimed[k];
            }
            t0 = QpcNow();
        }
        void Stop()
        {
            if (!t0) return;
            const uint64_t spent = QpcNow() - t0;
            if (!SampledKind(kind)) s_frameCpuQpc += spent;  // a sampled kind joins the frame's total once scaled
            s_costQpc[kind] += spent;
            t0 = 0;
        }
        ~CpuTimer() { Stop(); }
    };

    /// The sampled kinds' timed calls scaled to all their calls, into the frame's cost and the capture's total.
    void FoldSampledCosts();

    void LogLine(const char* fmt, ...);
} // namespace wxl::vulkan::extension::gx::capture_internal
