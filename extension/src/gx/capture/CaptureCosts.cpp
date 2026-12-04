// The capture's instruments, the code side (CaptureCosts.hpp): the stream's chunk tally, the scaling of the sampled
// timers, the log line, and the public figures the host reads each frame (TakeFrameCosts, TakeUploadsByCallback,
// SetCostDetail, SetCostSample). It times nothing itself.

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    /// Counts the chunks of @p size bytes written into the stream (whole chunks: the writer flushes only between them).
    void TallyChunks(const uint8_t* data, size_t size)
    {
        size_t at = 0;
        while (size - at >= sizeof(cap::ChunkHeader))
        {
            cap::ChunkHeader h;
            std::memcpy(&h, data + at, sizeof h);
            const size_t whole = sizeof h + ((static_cast<size_t>(h.size) + 3u) & ~size_t(3));
            ByteKind kind = kBytesOther;
            switch (h.id)
            {
                case cap::kChunkState: kind = kBytesState; break;
                case cap::kChunkRenderStates: kind = kBytesRenderStates; break;
                case cap::kChunkConstants: kind = kBytesConstants; break;
                case cap::kChunkData: case cap::kChunkDataPatch: kind = kBytesData; break;
                case cap::kChunkTexture: kind = kBytesTexture; break;
                case cap::kChunkDraw: kind = kBytesDraw; break;
                default: break;
            }
            s_bytes[kind] += whole;
            at += whole;
        }
    }

    /// The sampled kinds' timed calls scaled to all their calls, into the frame's cost and the capture's total.
    void FoldSampledCosts()
    {
        for (uint32_t k : { uint32_t(kCostDraw), uint32_t(kCostConstants) })
        {
            if (s_costTimed[k] && s_costCalls[k] > s_costTimed[k])
                s_costQpc[k] = static_cast<uint64_t>(static_cast<double>(s_costQpc[k]) * s_costCalls[k] / s_costTimed[k]);
            s_frameCpuQpc += s_costQpc[k];
            s_costCalls[k] = s_costTimed[k] = 0;
        }
    }

    void LogLine(const char* fmt, ...)
    {
        if (!g_logger) return;
        // The line is formatted whole (the buffer is sized to it): the logger cuts it into log lines if it is long.
        va_list args;
        va_start(args, fmt);
        const std::string line = wxl::host::protocol::VFormat(fmt, args);
        va_end(args);
        g_logger(line.c_str());
    }
} // namespace wxl::vulkan::extension::gx::capture_internal

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    FrameCosts TakeFrameCosts()
    {
        const double perUs = static_cast<double>(s_qpcFreq ? s_qpcFreq : 1) / 1e6;
        FrameCosts   c;
        c.drawUs   = s_costQpc[kCostDraw] / perUs;
        c.dataUs   = s_costQpc[kCostData] / perUs;
        c.uploadUs = s_costQpc[kCostUpload] / perUs;
        c.streamUs = s_costQpc[kCostStream] / perUs;
        c.otherUs  = s_costQpc[kCostOther] / perUs;
        c.constantsUs = s_costQpc[kCostConstants] / perUs;
        c.uploads  = s_frameUploads;
        for (uint32_t i = 0; i < kDrawSteps; ++i) c.drawStepUs[i] = s_stepQpc[i] / perUs;
        c.stateBytes       = s_bytes[kBytesState];
        c.renderStateBytes = s_bytes[kBytesRenderStates];
        c.constantBytes    = s_bytes[kBytesConstants];
        c.dataBytes        = s_bytes[kBytesData];
        c.textureBytes     = s_bytes[kBytesTexture];
        c.drawBytes        = s_bytes[kBytesDraw];
        c.otherBytes       = s_bytes[kBytesOther];
        c.dataSkippedBytes = s_dataSkipped;
        if (s_frameReadBytes > s_maxFrameReadBytes)
        {
            s_maxFrameReadBytes = s_frameReadBytes;
            s_maxFrameReadQpc   = s_frameReadQpc;
        }
        s_frameReadBytes = s_frameReadQpc = 0;
        for (auto& q : s_costQpc) q = 0;
        for (auto& q : s_stepQpc) q = 0;
        for (auto& b : s_bytes) b = 0;
        s_dataSkipped  = 0;
        s_frameUploads = 0;
        return c;
    }

    void SetCostDetail(bool on) { s_costDetail = on; }

    void SetCostSample(uint32_t every) { s_costSample = every ? every : 1; }
    uint32_t CostSample() { return s_costSample; }


    std::string TakeUploadsByCallback()
    {
        // Names of the client's texture callbacks (wow_x86).
        static const std::pair<uintptr_t, const char*> kNames[] = {
            { 0x004B5E80, "UpdateBlpTextureAsync" }, { 0x004B5930, "ResolveMipLevel (atlas)" }, { 0x006C9F50, "font cache" },
            { 0x007B9BC0, "terrain layer" },          { 0x007B9C20, "terrain shadow" },          { 0x00683610, "cursor" },
            { 0x00581CD0, "minimap indoor target" },
        };
        std::vector<std::pair<uint32_t, uintptr_t>> sorted;
        for (const auto& [fn, n] : s_uploadsByCallback) sorted.push_back({ n, fn });
        s_uploadsByCallback.clear();
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string out;
        for (size_t i = 0; i < sorted.size() && i < 5; ++i)
        {
            const char* name = nullptr;
            for (const auto& [fn, label] : kNames)
                if (fn == sorted[i].second) name = label;
            char item[96];
            std::snprintf(item, sizeof(item), "%s%s 0x%08X %u", out.empty() ? "" : ", ", name ? name : "callback", static_cast<uint32_t>(sorted[i].second),
                          sorted[i].first);
            out += item;
        }
        if (out.empty()) out = "none";
        // Where the texels' time went.
        const double perUs = static_cast<double>(s_qpcFreq ? s_qpcFreq : 1) / 1e6;
        if (s_reads)
        {
            const TexelRead& r = s_slowestRead;
            out += wxl::host::protocol::FormatText(
                          "; texels read through the callbacks: %u reads, %.1f MiB in %.1f ms of which the callbacks %.1f ms (the "
                          "client's own work, as D3D9's) and the extension's copies %.1f ms; the slowest: callback 0x%08X (%s) %ux%u GX "
                          "format %u, %u levels, %.0f KiB in %.0f us of which its callback %.0f us; the frame that read the most: %.1f MiB "
                          "in %.1f ms",
                          s_reads, s_readBytesTotal / 1048576.0, s_readQpcTotal / perUs / 1000.0, s_readCallbackQpcTotal / perUs / 1000.0,
                          (s_readQpcTotal - s_readCallbackQpcTotal) / perUs / 1000.0, static_cast<uint32_t>(r.callback),
                          r.updating ? "at its update" : "at a bind", r.width, r.height, r.format, r.levels, r.bytes / 1024.0,
                          r.totalQpc / perUs, r.callbackQpc / perUs, s_maxFrameReadBytes / 1048576.0, s_maxFrameReadQpc / perUs / 1000.0);
        }
        if (s_texSentBytes)
        {
            out += wxl::host::protocol::FormatText("; texels sent at the binds: %.1f MiB in %.1f ms, of which %.1f MiB straight from their block",
                                            s_texSentBytes / 1048576.0, s_texSentQpc / perUs / 1000.0, s_texDirectBytes / 1048576.0);
        }
        s_texSentBytes = s_texSentQpc = s_texDirectBytes = 0;
        s_slowestRead     = {};
        s_reads           = 0;
        s_readBytesTotal  = s_readQpcTotal = s_readCallbackQpcTotal = 0;
        s_maxFrameReadBytes = s_maxFrameReadQpc = 0;
        return out;
    }
} // namespace wxl::vulkan::extension::gx::capture
