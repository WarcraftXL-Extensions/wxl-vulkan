// The switch's statistics and their lines (SwitchStats.hpp).

#include "switch/SwitchStats.hpp"

#include "HostAccess.hpp"

#include "wxl/host/protocol/TimingSample.hpp"
#include "wxl/vulkan/render/GpuTelemetry.hpp"

#include <windows.h>

#include <algorithm>
#include <format>
#include <string>

namespace wxl::vulkan::plugin::sw
{
    namespace
    {
        /// Adds to @p into the microseconds from the client's present (@p presentQpc, its QueryPerformanceCounter) to
        /// now; nothing when the frame gave no QPC or the clock went back.
        void AddSincePresent(Histogram& into, uint64_t presentQpc)
        {
            LARGE_INTEGER now{}, freq{};
            QueryPerformanceCounter(&now);
            QueryPerformanceFrequency(&freq);
            if (presentQpc && static_cast<uint64_t>(now.QuadPart) >= presentQpc && freq.QuadPart)
                into.Add((static_cast<uint64_t>(now.QuadPart) - presentQpc) * 1000000ull / static_cast<uint64_t>(freq.QuadPart));
        }
    }

    SwitchStats::SwitchStats()
    {
        m_everyFrame = GetEnvironmentVariableW(L"WXL_HOST_GX_SWITCH_EVERY_FRAME", nullptr, 0) != 0;
        const std::string link = wxl::vulkan::render::telemetry::DescribeLink();
        Log::Info("gx switch: GPU link (NVML): {}", link.empty() ? "NVML not there, not known" : link);
    }

    void SwitchStats::ChunksRead(const StreamFrame& frame) { AddSincePresent(m_lastRead, frame.presentQpc); }

    void SwitchStats::FrameEnded(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times, double endUs)
    {
        m_endFrame.Add(static_cast<uint64_t>(endUs));
        {
            std::lock_guard lock(m_sumsLock);
            m_readUs += frame.readUs;
            m_chunkUs += frame.chunkUs;
            m_drawUs += times.drawUs;
            m_dataUs += times.dataUs;
            m_textureUs += times.textureUs;
            m_endUs += endUs;
            for (uint32_t i = 0; i < wxl::vulkan::render::GxSessionTimes::kDrawSteps; ++i) m_stepUs[i] += times.drawStepUs[i];
            m_sumDraws += times.draws;
            if (m_sumFrames % 30 == 0)
            {
                // The GPU's clock and its PCIe link (the texels cross it into the staging ring).
                if (const uint32_t mhz = wxl::vulkan::render::telemetry::GraphicsClockMhz()) m_gpuClock.Add(mhz);
                const wxl::vulkan::render::telemetry::PcieLink link = wxl::vulkan::render::telemetry::CurrentLink();
                if (link.known)
                {
                    m_linkGen.Add(link.gen);
                    m_linkWidthMin = m_linkWidthMin ? (std::min)(m_linkWidthMin, link.width) : link.width;
                    m_linkWidthMax = (std::max)(m_linkWidthMax, link.width);
                    if (link.pstate >= 0) m_pstate.Add(static_cast<uint64_t>(link.pstate));
                }
            }
            m_sumSignals += frame.signals;
            m_sumPasses += times.renderPassBreaks;
            m_sumLayouts += times.layoutChanges;
            m_sumBufferBarriers += times.bufferBarriers;
            m_sumTargets += times.targets;
            m_sumPoolCopy += times.poolCopyBytes;
            if (times.gpuFrameKnown)
            {
                const uint32_t odd = times.gpuFrame & 1u;
                ++m_gpuCount[odd];
                m_gpuExclusiveSum[odd] += times.gpuExclusiveUs;
                m_gpuExclusiveMax[odd] = (std::max)(m_gpuExclusiveMax[odd], times.gpuExclusiveUs);
                m_gpuDrawsSum[odd] += times.gpuFrameDraws;
                m_gpuBackbufferSum[odd] += times.gpuBackbufferPassUs;
                m_gpuTargetSum[odd] += times.gpuTargetPassUs;
            }
            if (!times.passNote.empty())
                Log::Info("gx switch: render pass shape first met in frame {}: {}", frame.frame, times.passNote);
            if (!times.warmNote.empty()) Log::Info("gx switch: pipelines' warm-up: {}", times.warmNote);
            // A native pass's name met for the first time, a refused one.
            for (const std::string& note : times.nativePassNotes) Log::Info("gx switch: frame {}: {}", frame.frame, note);
            m_sumNative += times.nativePasses;
            m_sumNativeRun += times.nativePassesRun;
            m_sumNativeSkipped += times.nativePassesSkipped;
            for (const wxl::vulkan::render::NativePassFigure& f : times.nativeFigures)
            {
                wxl::vulkan::render::NativePassFigure* sum = nullptr;
                for (wxl::vulkan::render::NativePassFigure& g : m_nativeFigures)
                    if (g.name == f.name) sum = &g;
                if (!sum && m_nativeFigures.size() < 16)
                {
                    m_nativeFigures.push_back({});
                    sum       = &m_nativeFigures.back();
                    sum->name = f.name;
                }
                if (!sum) continue;
                sum->runs += f.runs;
                sum->cpuUs += f.cpuUs;
                sum->timed += f.timed;
                sum->gpuUs += f.gpuUs;
                sum->gpuMaxUs = (std::max)(sum->gpuMaxUs, f.gpuMaxUs);
            }
            m_sumNativeRefused += times.nativePassesRefused;
            if (!times.gpuSpikeNote.empty() && m_spikeLines < 10)
            {
                ++m_spikeLines;
                Log::Info("gx switch: GPU: {}", times.gpuSpikeNote);
            }
            m_sumChunks += frame.chunks;
            ++m_sumFrames;
        }
        m_submit.Add(static_cast<uint64_t>(times.submitUs));
    }

    void SwitchStats::FrameRecorded(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times)
    {
        // A frame that took the host more than 50 ms is written too, with what it spent on (the client's main
        // thread waits for it, same frame), then its loading part by part.
        if (times.recordUs > 50000.0)
        {
            Log::Info("gx switch: frame {} took {:.1f} ms from its first byte to its end: waiting for the client's bytes "
                      "{:.1f} ms; pipelines built {} in {:.1f} ms, textures {:.1f} ms for {:.1f} MiB, pool data {:.1f} ms, "
                      "draws {:.1f} ms ({} draws), mid-frame submits {} in {:.1f} ms (waiting for the GPU {:.1f}), waiting for a frame slot {:.1f} ms",
                      frame.frame, times.recordUs / 1000.0, frame.clientWaitUs / 1000.0, times.pipelinesBuilt, times.pipelineBuildMs,
                      times.textureUs / 1000.0, times.textureBytes / 1048576.0, times.dataUs / 1000.0, times.drawUs / 1000.0,
                      times.draws, times.midFrameFlushes, times.midFrameFlushUs / 1000.0, times.midFrameFlushWaitUs / 1000.0, times.slotWaitUs / 1000.0);
            const auto& l = times.loading;
            Log::Info("gx switch: frame {} loading: {} textures, {} images made in {:.1f} ms (image, views, bindless "
                      "slot), texels into the staging ring {:.1f} ms; pool data {} records {:.1f} MiB, {} pools made in "
                      "{:.1f} ms; {} shaders ({} from the library, {} translated) in {:.1f} ms; pipelines {} built, {} found whole in the driver's "
                      "cache, the slowest {:.1f} ms; the warm-up so far: {} taken by the draws ({} waited for it), {} built of {} known; "
                      "texels {:.1f} MiB into the {} ring, the copies alone {:.1f} ms = {:.2f} GB/s (into chunks made in the frame "
                      "{:.1f} MiB in {:.1f} ms), the ring grown by {} chunks in {:.1f} ms; "
                      "PCIe link (NVML) at the first 4 MiB {}, at the frame's end {}, generations {}-{} ({} readings in {:.0f} us); "
                      "the copies' rate until each reading: {}",
                      frame.frame, l.textures, l.imagesMade, l.imageMakeUs / 1000.0, l.texelCopyUs / 1000.0, l.dataRecords,
                      l.dataBytes / 1048576.0, l.poolsMade, l.poolMakeUs / 1000.0, l.shaders, l.shadersFromLibrary, l.shadersTranslated, l.shaderUs / 1000.0,
                      times.pipelinesBuilt, l.pipelineCacheHits, l.pipelineSlowestMs, times.warmTaken, times.warmWaited,
                      times.warmBuilt, times.warmKnown, l.texelBytes / 1048576.0, l.texelsInSystemMemory ? "system memory" : "GPU memory",
                      l.texelMemcpyUs / 1000.0, l.texelMemcpyUs > 0 ? static_cast<double>(l.texelBytes) / l.texelMemcpyUs / 1000.0 : 0.0,
                      l.texelFreshBytes / 1048576.0, l.texelFreshUs / 1000.0, l.ringChunksMade,
                      l.ringGrowUs / 1000.0, wxl::vulkan::render::telemetry::FormatLink(l.linkFirst), wxl::vulkan::render::telemetry::FormatLink(l.linkEnd),
                      l.linkGenMin, l.linkGenMax, l.linkReadings, l.linkReadUs, l.texelSteps.empty() ? "none" : l.texelSteps);
        }
        const uint32_t n = frame.frame;
        if (n <= 3 || n == 10 || n == 120 || n == 600 || n % 3600 == 0 || m_everyFrame || times.pipelinesRefused)
        {
            Log::Info(
                "gx switch: frame {} (slot {}): draws {} drawn {} skipped (no vertex {} zero {} shader {} fixed {} "
                "no target {} index {} pipeline {}), drawn without a vertex buffer {}, texture stages without their texture {}, fixed draws "
                "with generated texture coordinates {} (through their stage matrices as D3D9); "
                "record {:.0f} us (draws {:.0f}: pipeline lookups {:.0f}, registers {:.0f}; pool data {:.0f}; waiting for a "
                "frame slot {:.0f}), GPU {:.0f} us (the frame before), render passes closed {}; cache shaders {} textures {} "
                "pipelines {}; native passes {} (run {}, skipped {}; refused {}){}",
                frame.frame, frame.slot, times.draws, times.drawsExecuted, times.drawsSkippedStream0, times.drawsSkippedZero,
                times.drawsSkippedShader, times.drawsSkippedFixed, times.drawsSkippedNoRp, times.drawsSkippedIndex,
                times.drawsSkippedPipeline, times.drawsMissingBuffer, times.textureBindsMissing, times.drawsTexGen, times.recordUs, times.drawUs,
                times.pipelineUs, times.registersUs, times.dataUs, times.slotWaitUs, times.gpuUs, times.renderPassBreaks, times.shaders,
                times.textures, times.pipelines, times.nativePasses, times.nativePassesRun, times.nativePassesSkipped, times.nativePassesRefused,
                times.skipNote.empty() ? "" : (" (first skip: " + times.skipNote + ")"));
        }
        m_draws += times.draws;
        m_drawsExecuted += times.drawsExecuted;
        m_drawsSkipped += times.drawsSkippedZero + times.drawsSkippedShader + times.drawsSkippedFixed + times.drawsSkippedStream0 +
                          times.drawsSkippedNoRp + times.drawsSkippedIndex + times.drawsSkippedPipeline;
        m_drawsSkippedPipeline += times.drawsSkippedPipeline;
        m_pipelinesRefused += times.pipelinesRefused;
        m_missingBuffer += times.drawsMissingBuffer;
        m_missingTexture += times.textureBindsMissing;
    }

    void SwitchStats::FramePublished(const StreamFrame& frame, const wxl::vulkan::render::GxSessionTimes& times, bool published)
    {
        if (published) AddSincePresent(m_afterPresent, frame.presentQpc);
        m_busy.Add(static_cast<uint64_t>((std::max)(0.0, times.recordUs - frame.clientWaitUs)));
        m_slotWait.Add(static_cast<uint64_t>(times.slotWaitUs));
        m_record.Add(static_cast<uint64_t>(times.recordUs));
        m_gpu.Add(static_cast<uint64_t>(times.gpuUs));
        m_bytesHist.Add(frame.bytes);
        m_frames.fetch_add(1, std::memory_order_relaxed);
        m_lastShaders.store(times.shaders, std::memory_order_relaxed);
        m_lastTextures.store(times.textures, std::memory_order_relaxed);
        m_lastPipelines.store(times.pipelines, std::memory_order_relaxed);
    }

    void SwitchStats::LogPeriodic(const std::atomic<bool>& sessionActive)
    {
        {
            std::lock_guard lock(m_sumsLock);
            if (m_sumFrames)
            {
                const double f = static_cast<double>(m_sumFrames), d = m_sumDraws ? static_cast<double>(m_sumDraws) : 1.0;
                const double other = m_chunkUs - m_drawUs - m_dataUs - m_textureUs;
                Log::Info(
                    "gx switch (periodic, 10 s): the host's work per frame (mean us over {} frames, {:.0f} draws a frame; the draws' and the busiest chunks' "
                    "times are measured on one call in {} and scaled, the client's waits and the other chunks on every call): chunks read "
                    "out of the ring {:.0f} ({:.0f} chunks, the writer woken {:.0f} times), chunks handled {:.0f} = draws {:.0f} + pool data {:.0f} + textures {:.0f} + the rest "
                    "(decoding, state, shaders, targets, clears) {:.0f}; the frame's end {:.0f}; per draw (ns): programs and fixed "
                    "state {:.0f}, registers {:.0f}, texture slots {:.0f}, vertex layout and pipeline description {:.0f}, pipeline "
                    "lookup {:.0f}, textures' layouts barriers and pass {:.0f}, pipeline descriptors and push constants bound {:.0f}, "
                    "dynamic state and vertex buffers {:.0f}, index buffer and draw {:.0f}; for the GPU per frame: render passes "
                    "{:.0f}, texture layout changes {:.1f}, buffer barriers {:.1f}, targets bound {:.1f}, pool data copied {:.0f} KiB; "
                    "GPU time without the overlap, even frames {} mean {:.0f} max {:.0f} us for {:.0f} draws (backbuffer passes {:.0f}, "
                    "targets {:.0f}), odd frames {} mean {:.0f} max {:.0f} us for {:.0f} draws (backbuffer passes {:.0f}, targets {:.0f})",
                    m_sumFrames, d / f, host::protocol::TimingSample(), m_readUs / f, m_sumChunks / f, m_sumSignals / f, m_chunkUs / f, m_drawUs / f, m_dataUs / f, m_textureUs / f, other / f, m_endUs / f,
                    m_stepUs[0] * 1000.0 / d, m_stepUs[1] * 1000.0 / d, m_stepUs[2] * 1000.0 / d, m_stepUs[3] * 1000.0 / d,
                    m_stepUs[4] * 1000.0 / d, m_stepUs[5] * 1000.0 / d, m_stepUs[6] * 1000.0 / d, m_stepUs[7] * 1000.0 / d,
                    m_stepUs[8] * 1000.0 / d, m_sumPasses / f, m_sumLayouts / f, m_sumBufferBarriers / f, m_sumTargets / f,
                    m_sumPoolCopy / f / 1024.0, m_gpuCount[0], GpuMean(m_gpuExclusiveSum, 0), m_gpuExclusiveMax[0],
                    GpuMean(m_gpuDrawsSum, 0), GpuMean(m_gpuBackbufferSum, 0), GpuMean(m_gpuTargetSum, 0), m_gpuCount[1],
                    GpuMean(m_gpuExclusiveSum, 1), m_gpuExclusiveMax[1], GpuMean(m_gpuDrawsSum, 1), GpuMean(m_gpuBackbufferSum, 1),
                    GpuMean(m_gpuTargetSum, 1));
            }
            if (m_sumNative || m_sumNativeRefused)
            {
                // By program, the passes run, the host's time recording them and their GPU time (timestamps around
                // each pass: the scene's copy, the barriers and the draw).
                std::string byName;
                for (const wxl::vulkan::render::NativePassFigure& g : m_nativeFigures)
                    byName += std::format("{}{} {} runs, recording {:.1f} us each, GPU {:.1f} us each (max {:.1f}) over {} timed", byName.empty() ? "" : "; ",
                                          g.name, g.runs, g.runs ? g.cpuUs / g.runs : 0.0, g.timed ? g.gpuUs / g.timed : 0.0, g.gpuMaxUs, g.timed);
                Log::Info("gx switch (periodic, 10 s): native passes {} received over {} frames, run {}, skipped {} "
                          "(their reason said once in the frame lines), refused {} (their chunk breaks the format's rules: skipped, "
                          "the stream goes on); by program: {}",
                          m_sumNative, m_sumFrames, m_sumNativeRun, m_sumNativeSkipped, m_sumNativeRefused, byName.empty() ? "-" : byName);
            }
            m_readUs = m_chunkUs = m_drawUs = m_dataUs = m_textureUs = m_endUs = 0;
            for (double& step : m_stepUs) step = 0;
            m_sumDraws = m_sumFrames = m_sumSignals = m_sumChunks = 0;
            {
                const auto clock = m_gpuClock.Take();
                if (clock.Percentile(1.0))
                    Log::Info("gx switch (periodic, 10 s): GPU graphics clock (NVML, one frame in 30) {}/{}/{} MHz (p1/p50/max)",
                              clock.Percentile(0.01), clock.Percentile(0.5), clock.Percentile(1.0));
            }
            {
                const auto gen = m_linkGen.Take(), pstate = m_pstate.Take();
                if (gen.total)
                    Log::Info("gx switch (periodic, 10 s): PCIe link (NVML, one frame in 30): generation {}/{}/{} (p1/p50/max), "
                              "width x{}-x{}, performance state P{}/P{}/P{} (p1/p50/max)",
                              gen.Percentile(0.01), gen.Percentile(0.5), gen.Percentile(1.0), m_linkWidthMin, m_linkWidthMax,
                              pstate.Percentile(0.01), pstate.Percentile(0.5), pstate.Percentile(1.0));
                m_linkWidthMin = m_linkWidthMax = 0;
            }
            m_sumNative = m_sumNativeRun = m_sumNativeSkipped = m_sumNativeRefused = 0;
            m_nativeFigures.clear();
            m_sumPasses = m_sumLayouts = m_sumBufferBarriers = m_sumTargets = m_sumPoolCopy = 0;
            m_spikeLines = 0;
            for (int i = 0; i < 2; ++i)
            {
                m_gpuCount[i]        = 0;
                m_gpuExclusiveSum[i] = m_gpuExclusiveMax[i] = m_gpuDrawsSum[i] = m_gpuBackbufferSum[i] = m_gpuTargetSum[i] = 0;
            }
        }
        const uint32_t frames = m_frames.exchange(0);
        const auto     rec = m_record.Take(), gpu = m_gpu.Take(), bytes = m_bytesHist.Take();
        const auto     busy = m_busy.Take(), slotWait = m_slotWait.Take(), afterPresent = m_afterPresent.Take();
        const auto     endFrame = m_endFrame.Take(), submit = m_submit.Take(), lastRead = m_lastRead.Take();
        if (!sessionActive.load(std::memory_order_acquire) && frames == 0) return;
        const uint64_t draws = m_draws.exchange(0), drawn = m_drawsExecuted.exchange(0), skipped = m_drawsSkipped.exchange(0),
                       missingBuffer = m_missingBuffer.exchange(0), missingTexture = m_missingTexture.exchange(0),
                       skippedPipeline = m_drawsSkippedPipeline.exchange(0), refusedPipelines = m_pipelinesRefused.exchange(0);
        Log::Info(
            "gx switch (periodic, 10 s): frames {}, bytes/frame {}/{} KiB (p50/max), record {}/{} us, GPU {}/{} us; draws {} "
            "drawn {} skipped {} (of them for a refused pipeline {}, pipelines refused {}), drawn without a vertex buffer {}, texture stages without their texture {}; "
            "cache shaders {} textures {} pipelines {}; host's own work {}/{}/{} us, waiting for a frame slot {}/{}/{} us, "
            "the frame's last chunk read after the client's present {}/{}/{} us, published after the client's present {}/{}/{} us, the frame's end once read {}/{}/{} us of which its last submit "
            "{}/{}/{} us (p50/p99/max)",
            frames, bytes.Percentile(0.5) >> 10, bytes.Percentile(1.0) >> 10, rec.Percentile(0.5), rec.Percentile(1.0),
            gpu.Percentile(0.5), gpu.Percentile(1.0), draws, drawn, skipped, skippedPipeline, refusedPipelines, missingBuffer, missingTexture,
            m_lastShaders.load(std::memory_order_relaxed), m_lastTextures.load(std::memory_order_relaxed),
            m_lastPipelines.load(std::memory_order_relaxed), busy.Percentile(0.5), busy.Percentile(0.99), busy.Percentile(1.0),
            slotWait.Percentile(0.5), slotWait.Percentile(0.99), slotWait.Percentile(1.0), lastRead.Percentile(0.5),
            lastRead.Percentile(0.99), lastRead.Percentile(1.0), afterPresent.Percentile(0.5),
            afterPresent.Percentile(0.99), afterPresent.Percentile(1.0), endFrame.Percentile(0.5), endFrame.Percentile(0.99),
            endFrame.Percentile(1.0), submit.Percentile(0.5), submit.Percentile(0.99), submit.Percentile(1.0));
    }
}
