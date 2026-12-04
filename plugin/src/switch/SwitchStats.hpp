// The switch's statistics: what each frame cost the host and what it could not draw, written
// for some frames, and summed and spread over the periodic lines (every 10 s).
//
// The gateway's thread feeds it one frame at a time, in this order: ChunksRead (the frame's last chunk is read),
// FrameEnded (EndFrame returned, well or not), then for a frame that ended well FrameRecorded (its lines and counts)
// and, once the client was told the frame is done, FramePublished. The periodic thread calls LogPeriodic.
//
// Log lines (the host's log, under the plugin's prefix):
//   gx switch: frame <n> (slot <s>): draws ... skipped (...), ...; record ... us (...), GPU ... us ...; cache ...
//       frames 1 to 3, 10, 120, 600, then every 3600; a frame with a refused pipeline; every frame when the
//       environment has WXL_HOST_GX_SWITCH_EVERY_FRAME (benches)
//   gx switch: frame <n> took <ms> ms from its first byte to its end: ...      a frame of more than 50 ms
//   gx switch: frame <n> loading: ...                                          the same frame, part by part,
//       ending with its texels' bytes, their copies' rate and the PCIe link read along them
//   gx switch: render pass shape first met in frame <n>: ...
//   gx switch: pipelines' warm-up: ...
//   gx switch: GPU: ...                                                        at most 10 a period
//   gx switch (periodic, 10 s): the host's work per frame (mean us over <n> frames, ...): ...
//   gx switch (periodic, 10 s): GPU graphics clock (NVML, one frame in 30) <p1>/<p50>/<max> MHz (p1/p50/max)
//   gx switch (periodic, 10 s): PCIe link (NVML, one frame in 30): generation ..., width ..., performance state ...
//   gx switch: GPU link (NVML): ...                                           once, the link's maximum and now
//   gx switch (periodic, 10 s): frames <n>, bytes/frame ..., host's own work ..., ... (p50/p99/max)

#pragma once

#include "switch/Histogram.hpp"
#include "wxl/vulkan/render/GxSession.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>

namespace wxl::vulkan::plugin::sw
{
    /// What the stream loop measured of the frame it reads (its kChunkMirrorFrame chunk, its chunks and their times).
    struct StreamFrame
    {
        uint32_t frame      = 0;  ///< the client's frame number (kChunkMirrorFrame), 0 before it is read
        uint32_t slot       = 0;  ///< the shared image the frame goes to
        uint64_t presentQpc = 0;  ///< the client's QPC at its present
        double   clientWaitUs = 0;  ///< waiting for the chunks' headers, the client's pauses within the frame
        double   readUs       = 0;  ///< the chunks' payloads made readable
        double   chunkUs      = 0;  ///< the chunks handled (ReadChunk with the session's callbacks)
        uint32_t signals      = 0;  ///< the writer woken (SetEvent)
        uint32_t chunks       = 0;
        uint64_t bytes        = 0;  ///< the frame's bytes in the stream, headers included
        /// The hot chunks' timed sums and counts (ChunkTiming), scaled into readUs and chunkUs by Fold.
        double   readSampledUs = 0, chunkSampledUs = 0;
        uint32_t hotChunks = 0, hotTimed = 0;

        /// The timed hot chunks' sums scaled to all the frame's hot chunks, added to readUs and chunkUs.
        void Fold()
        {
            if (hotTimed)
            {
                const double scale = static_cast<double>(hotChunks) / hotTimed;
                readUs += readSampledUs * scale;
                chunkUs += chunkSampledUs * scale;
            }
            readSampledUs = chunkSampledUs = 0;
            hotChunks = hotTimed = 0;
        }
    };

    class SwitchStats
    {
    public:
        SwitchStats();
        SwitchStats(const SwitchStats&)            = delete;
        SwitchStats& operator=(const SwitchStats&) = delete;

        /// The frame's last chunk is read: its time since the client's present.
        void ChunksRead(const StreamFrame& frame);
        /// EndFrame returned after @p endUs, well or not: the period's sums, the session's notes, the last submit.
        void FrameEnded(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times, double endUs);
        /// The frame ended well: its lines (a slow frame, the frame line) and the period's draw counts.
        void FrameRecorded(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times);
        /// The frame was counted, after the client was told it is done (@p published: -done was set, its time since the
        /// client's present is taken now).
        void FramePublished(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times, bool published);

        /// The frames counted since the last periodic line.
        uint32_t Frames() const { return m_frames.load(std::memory_order_relaxed); }

        /// The periodic lines, then the period starts again. @p sessionActive: whether a session runs (the last line is
        /// written while one runs, or when frames were counted), read once the period's histograms are taken.
        void LogPeriodic(const std::atomic<bool>& sessionActive);

    private:
        double GpuMean(const double (&sum)[2], int i) const { return m_gpuCount[i] ? sum[i] / static_cast<double>(m_gpuCount[i]) : 0.0; }

        bool m_everyFrame = false;  ///< WXL_HOST_GX_SWITCH_EVERY_FRAME set (benches): a frame line per frame

        Histogram m_record, m_gpu, m_bytesHist;
        /// Where the client's wait at its present goes: the host's own work in a frame (the recording less
        /// its waits for the client's bytes), its wait for a frame slot (the GPU two frames back), and the time from the
        /// client's present (its kChunkMirrorFrame QPC) to the frame's publication.
        Histogram m_busy, m_slotWait, m_afterPresent;
        /// The frame's end once its last chunk is read (EndFrame), and of it the last submit.
        Histogram m_endFrame, m_submit;
        Histogram m_lastRead;  ///< the frame's last chunk read, after the client's present (us)
        Histogram m_gpuClock;  ///< the GPU's graphics clock in MHz (NVML)
        /// The PCIe link's generation and the performance state (NVML, one frame in 30), and its widths.
        Histogram m_linkGen, m_pstate;
        uint32_t              m_linkWidthMin = 0, m_linkWidthMax = 0;  ///< guarded by m_sumsLock

        /// The host's own work summed over the period (us): reading the chunks out of the ring, the chunks'
        /// handling (ReadChunk with the session's callbacks), of it the draws (by step), the pool data, the textures;
        /// and the draws. Guarded by m_sumsLock (the periodic thread reads them).
        std::mutex m_sumsLock;
        double     m_readUs = 0, m_chunkUs = 0, m_drawUs = 0, m_dataUs = 0, m_textureUs = 0, m_endUs = 0;
        double     m_stepUs[wxl::vulkan::render::GxSessionTimes::kDrawSteps] = {};
        uint64_t   m_sumDraws = 0, m_sumFrames = 0, m_sumSignals = 0, m_sumChunks = 0;
        uint64_t   m_sumPasses = 0, m_sumLayouts = 0, m_sumBufferBarriers = 0, m_sumTargets = 0, m_sumPoolCopy = 0;
        uint64_t   m_sumNative = 0, m_sumNativeRun = 0, m_sumNativeSkipped = 0, m_sumNativeRefused = 0;
        /// The native passes' figures by program over the period (16 programs at most, the rest not listed).
        std::vector<wxl::vulkan::render::NativePassFigure> m_nativeFigures;
        uint32_t   m_spikeLines = 0;  ///< GPU spike lines written this period (at most 10)
        /// The frames whose GPU time came back, even [0] and odd [1] client frames apart.
        uint64_t m_gpuCount[2]        = {};
        double   m_gpuExclusiveSum[2] = {}, m_gpuExclusiveMax[2] = {}, m_gpuDrawsSum[2] = {}, m_gpuBackbufferSum[2] = {},
               m_gpuTargetSum[2] = {};

        std::atomic<uint32_t> m_frames{ 0 };
        std::atomic<uint32_t> m_lastShaders{ 0 }, m_lastTextures{ 0 }, m_lastPipelines{ 0 };
        /// Totals over a periodic line (what the host could not draw, and why).
        std::atomic<uint64_t> m_draws{ 0 }, m_drawsExecuted{ 0 }, m_drawsSkipped{ 0 }, m_missingBuffer{ 0 }, m_missingTexture{ 0 };
        /// Draws skipped for a refused pipeline, and the pipelines refused, since the last periodic line.
        std::atomic<uint64_t> m_drawsSkippedPipeline{ 0 }, m_pipelinesRefused{ 0 };
    };
}
