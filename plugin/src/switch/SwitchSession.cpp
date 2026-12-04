// One session of the switch (GxSwitchGateway.hpp), on the gateway's thread:
//   - OpenSession: the stream section and its events, the Vulkan context and the GxSession on the two shared
//     images; a refusal closes the handles and says why (state 2);
//   - StreamFrames: the stream loop. Between two frames it serves the terminal's requests (a resize once the ring is
//     empty, a GPU query) and waits for the client's bytes; at a frame's first chunk it applies the terminal's live
//     settings and begins the frame; each chunk is handed to the session's sink (capture::ReadChunk); the frame's last
//     chunk ends it;
//   - EndFrame: the frame recorded and submitted, `-done` set with the frame's number (the client waits for it at its
//     present), and its statistics (SwitchStats);
//   - the session's end: state 3 "stopped", after a failure's state 2.

#include "GxSwitchGateway.hpp"

#include "HostAccess.hpp"
#include "api/VulkanApis.hpp"
#include "switch/SwitchRing.hpp"
#include "switch/SwitchStats.hpp"
#include "switch/SwitchStatus.hpp"

#include "wxl/host/capture/Stream.hpp"
#include "wxl/host/protocol/GxSession.hpp"
#include "wxl/host/protocol/TimingSample.hpp"
#include "wxl/vulkan/render/GxSession.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"
#include "wxl/host/transport/Atomic.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <optional>
#include <string>

namespace wxl::vulkan::plugin
{
    namespace cap = wxl::host::capture;
    namespace gm  = wxl::host::protocol::gxsession;

    namespace
    {
        std::string Narrow(std::wstring_view wide)
        {
            if (wide.empty()) return {};
            const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
            if (n <= 0) return {};
            std::string out(static_cast<size_t>(n), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
            return out;
        }

        void RenderLine(void*, wxl::vulkan::render::LogLevel level, std::string_view text)
        {
            if (level == wxl::vulkan::render::LogLevel::Error || level == wxl::vulkan::render::LogLevel::Warning)
                Log::Info("gx switch vk: {}", text);
        }

        void* ToWin32Handle(uint32_t raw) { return raw ? reinterpret_cast<void*>(static_cast<uintptr_t>(raw)) : nullptr; }

        double MicrosSince(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
    }

    /// What a session holds, released in this order: the renderer's session, the plugin's services for other plugins
    /// (detached, the device idle), its Vulkan context, then the events and the stream's view.
    struct GxSwitchGateway::Session
    {
        HANDLE                                   streamMapping = nullptr;
        void*                                    streamView    = nullptr;
        HANDLE                                   dataEvent     = nullptr;
        HANDLE                                   spaceEvent    = nullptr;
        HANDLE                                   doneEvent     = nullptr;
        std::unique_ptr<wxl::vulkan::render::Context>         context;
        std::unique_ptr<wxl::vulkan::render::GxSession> session;
        api::VulkanApis*                         apis = nullptr;  ///< attached to context, when set
        gm::StreamControl*                       ctrl = nullptr;
        std::optional<sw::RingReader>            ring;
        uint32_t                                 framesInFlight = 0;  ///< Render.SwitchFramesInFlight, read at the start

        /// The terminal's live settings as last applied (UINT32_MAX: not yet): Render.SwitchShadowAnisotropy, and
        /// Render.SwitchAlphaTestVariants as "off".
        uint32_t shadowAnisotropy     = UINT32_MAX;
        uint32_t alphaTestVariantsOff = UINT32_MAX;
        uint32_t nativePasses         = UINT32_MAX;  ///< Render.SwitchNativePasses, for the line only

        ~Session()
        {
            session.reset();
            if (apis) apis->Detach();
            context.reset();
            if (doneEvent) CloseHandle(doneEvent);
            if (spaceEvent) CloseHandle(spaceEvent);
            if (dataEvent) CloseHandle(dataEvent);
            if (streamView) UnmapViewOfFile(streamView);
            if (streamMapping) CloseHandle(streamMapping);
        }

        /// The terminal's settings read from the stream's control block at a frame's start (StreamControl version 3),
        /// each applied and written when it changes.
        void ApplyLiveSettings()
        {
            const uint32_t wanted = host::transport::LoadAcquire(ctrl->shadowAnisotropy);
            if (wanted != shadowAnisotropy)
            {
                shadowAnisotropy = wanted;
                session->SetShadowAnisotropy(wanted);
                Log::Info("gx switch: shadow maps' textures (read in passes whose depth target is a texture): {} "
                          "(Render.SwitchShadowAnisotropy)",
                          wanted ? std::format("anisotropy at most {}", wanted) : std::string("anisotropy as the textures ask, as D3D9"));
            }
            const uint32_t testOff = host::transport::LoadAcquire(ctrl->alphaTestVariantsOff) != 0 ? 1u : 0u;
            if (testOff != alphaTestVariantsOff)
            {
                const bool wasKnown  = alphaTestVariantsOff != UINT32_MAX;
                alphaTestVariantsOff = testOff;
                session->SetAlphaTestVariants(testOff == 0);
                Log::Info("gx switch: pixel programs' alpha test (Render.SwitchAlphaTestVariants){}: {}",
                          wasKnown ? (testOff ? " was only in the draws that have it on, now" : " was in every draw, now") : "",
                          testOff ? "in every draw, also when it is off (depth tested after the program)"
                                              : "only in the draws that have it on (a draw whose test is off takes its program without it)");
            }
            // The terminal alone decides whether it writes native passes; the line says what reached the engine.
            const uint32_t native = host::transport::LoadAcquire(ctrl->nativePasses) != 0 ? 1u : 0u;
            if (native != nativePasses)
            {
                nativePasses = native;
                Log::Info("gx switch: native passes (Render.SwitchNativePasses): {}",
                          native ? "offered by the terminal: a pass the stream carries is read, checked and run here "
                                               "where it is in the frame"
                                             : "off: the terminal writes none");
            }
        }
    };

    void GxSwitchGateway::RunSession(std::stop_token stop, Pending req)
    {
        const auto asked = std::chrono::steady_clock::now();
        if (m_options.probeDone.valid()) m_options.probeDone.wait();
        if (stop.stop_requested())
        {
            req.CloseHandles();
            return;
        }

        const std::unique_ptr<Session> s = OpenSession(req);
        if (!s) return;

        {
            std::lock_guard guard(m_lock);
            m_activeCtrl      = s->ctrl;
            m_activeDataEvent = s->dataEvent;
        }
        m_active.store(true, std::memory_order_release);

        const double      ms      = MicrosSince(asked) / 1000.0;
        const std::string gpuLine = s->context->Start().line;
        Log::Info("gx switch: started ({}x{}, stream {} MiB, keyedMutex={}, frames in flight {} from "
                  "Render.SwitchFramesInFlight) on {}; Vulkan up in {:.1f} ms",
                  req.width, req.height, gm::kStreamDataBytes >> 20, req.keyedMutex != 0 ? 1 : 0, s->framesInFlight, gpuLine, ms);
        m_status->Running(gpuLine);

        StreamFrames(stop, *s);

        const uint32_t totalDrawn = s->session->Drawn();
        {
            std::lock_guard guard(m_lock);
            m_activeCtrl      = nullptr;
            m_activeDataEvent = nullptr;
        }
        m_active.store(false, std::memory_order_release);
        Log::Info("gx switch: stopped after {} frames; Vulkan released", totalDrawn);
        m_status->Stopped("stopped");
        // The programs the session translated (made at run time, in no .bls) written for the next one.
        if (m_options.shaders) m_options.shaders->EndSession();
    }

    std::unique_ptr<GxSwitchGateway::Session> GxSwitchGateway::OpenSession(Pending& req)
    {
        auto s      = std::make_unique<Session>();
        auto refuse = [&](const std::string& why) -> std::unique_ptr<Session> {
            req.CloseHandles();
            m_status->Fail("refused", why);
            return nullptr;
        };

        if (req.width == 0 || req.height == 0 || req.streamBytes < gm::kStreamBytes || !req.handle0 || !req.handle1)
            return refuse("invalid GxSwitchStart parameters");

        s->streamMapping = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, req.streamName.c_str());
        if (!s->streamMapping) return refuse(std::format("OpenFileMappingW stream '{}' = {}", Narrow(req.streamName), GetLastError()));
        s->streamView = MapViewOfFile(s->streamMapping, FILE_MAP_ALL_ACCESS, 0, 0, static_cast<SIZE_T>(req.streamBytes));
        if (!s->streamView) return refuse(std::format("MapViewOfFile stream = {}", GetLastError()));

        auto* ctrl = static_cast<gm::StreamControl*>(s->streamView);
        if (ctrl->magic != gm::kStreamMagic || ctrl->version != gm::kStreamVersion || ctrl->capacity != gm::kStreamDataBytes)
            return refuse("invalid GXST header");
        auto* ring = static_cast<uint8_t*>(s->streamView) + gm::kHeaderBytes;

        s->dataEvent  = OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, gm::DataEventName(req.streamName).c_str());
        s->spaceEvent = OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, gm::SpaceEventName(req.streamName).c_str());
        s->doneEvent  = OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, gm::DoneEventName(req.streamName).c_str());
        if (!s->dataEvent || !s->spaceEvent || !s->doneEvent) return refuse("GXST stream events not found");

        auto ctxRes = wxl::vulkan::render::Context::Create(m_options.probe, wxl::vulkan::render::Logger(RenderLine, nullptr));
        if (!ctxRes) return refuse(ctxRes.Failure().what);
        s->context = std::move(ctxRes.Value());

        wxl::vulkan::render::GxSessionDesc desc;
        desc.width             = req.width;
        desc.height            = req.height;
        desc.keyedMutex        = req.keyedMutex != 0;
        desc.sharedHandles[0]  = ToWin32Handle(req.handle0);
        desc.sharedHandles[1]  = ToWin32Handle(req.handle1);
        desc.pipelineCacheFile = m_options.pipelineCacheFile;
        desc.framesInFlight    = std::clamp(host::transport::LoadAcquire(ctrl->framesInFlight), 2u, 3u);
        desc.pipelineWarm      = host::transport::LoadAcquire(ctrl->pipelineWarm) != 0 && !desc.pipelineCacheFile.empty();
        desc.shaderLibrary     = m_options.shaders;
        desc.nativePrograms    = m_options.nativePrograms;
        desc.systemTexelStaging = m_options.systemTexelStaging;
        desc.gpuTrail           = m_options.gpuTrail;
        desc.taskScheduler      = m_options.scheduler;
        // The other plugins' hooks and resources ride on this context (wxl.host.vulkan, wxl.host.rhi, wxl.host.frame).
        if (m_options.apis && m_options.apis->Attach(*s->context, req.width, req.height))
        {
            s->apis         = m_options.apis;
            desc.frameHooks = m_options.apis;
        }
        req.handle0            = 0;
        req.handle1            = 0;  // the import closes both NT handles, whether it succeeds or not
        auto sessRes           = wxl::vulkan::render::GxSession::Create(*s->context, desc);
        if (!sessRes) return refuse(sessRes.Failure().what);
        s->session = std::move(sessRes.Value());

        s->ctrl           = ctrl;
        s->framesInFlight = desc.framesInFlight;
        // The record layout the terminal writes; a pass in another one is refused (and said) chunk by chunk.
        const uint32_t abi = host::transport::LoadAcquire(ctrl->nativePassAbi);
        if (abi != cap::kNativePassAbi)
            Log::Info("gx switch: WARNING: the terminal writes native passes in layout {}, the engine reads {}: each one will "
                      "be refused and skipped",
                      abi, cap::kNativePassAbi);
        s->ring.emplace(*ctrl, ring, s->dataEvent, s->spaceEvent);
        s->ring->SetSample(host::protocol::TimingSample());
        return s;
    }

    bool GxSwitchGateway::WaitBetweenFrames(std::stop_token stop, Session& s)
    {
        // A wait that wakes up for a resize or a stop in less than 1 ms (the requests set the data event).
        for (;;)
        {
            bool    doResize = false;
            Pending rszReq;
            bool    doQuery = false;
            {
                std::lock_guard guard(m_lock);
                if (m_pending.stop || m_pending.start) return false;
                if (m_pending.gpuQuery)
                {
                    m_pending.gpuQuery = false;
                    doQuery            = true;
                }
                if (m_pending.resize && !s.ring->HasBytes())
                {
                    doResize          = true;
                    rszReq            = m_pending;
                    m_pending.resize  = false;
                    m_pending.handle0 = 0;
                    m_pending.handle1 = 0;
                }
            }
            if (doQuery) HandleGpuQuery();
            if (doResize)
            {
                std::string err;
                if (!s.session->Resize(rszReq.width, rszReq.height, ToWin32Handle(rszReq.handle0), ToWin32Handle(rszReq.handle1),
                                       rszReq.keyedMutex != 0, err))
                {
                    m_status->Fail(std::format("Resize({}x{}) failed", rszReq.width, rszReq.height), err);
                    return false;
                }
                if (s.apis) s.apis->Resized(rszReq.width, rszReq.height);
                Log::Info("gx switch: resized to {}x{} (shaders/textures/pools kept)", rszReq.width, rszReq.height);
                m_status->Running("resized");
            }
            if (s.ring->HasBytes()) return true;
            if (s.ring->Closed() || stop.stop_requested()) return false;
            s.ring->WaitForBytes(50);
        }
    }

    void GxSwitchGateway::StreamFrames(std::stop_token stop, Session& s)
    {
        sw::RingReader&  ring = *s.ring;
        cap::StreamState decoding;
        sw::StreamFrame  frame;
        bool             inFrame = false;

        while (!stop.stop_requested())
        {
            if (!inFrame && !WaitBetweenFrames(stop, s)) break;

            // In a frame, the wait for a chunk's header is the client's: the frame is streamed while the client builds
            // it, so a frame's recording time holds the client's own pauses.
            cap::ChunkHeader ch      = {};
            const uint8_t*   payload = nullptr;
            uint32_t         padded  = 0;
            sw::ChunkTiming  timing;
            const auto       read    = ring.Next(ch, payload, padded, inFrame ? &frame.clientWaitUs : nullptr, timing, &frame.signals);
            if (read == sw::RingReader::Result::tooLarge)
            {
                m_status->Post(sw::SwitchState::failed, "chunk too large in the GxSwitch stream");
                break;
            }
            if (read != sw::RingReader::Result::ok) break;
            ++frame.chunks;
            (timing.timed && timing.hot ? frame.readSampledUs : frame.readUs) += timing.payloadUs;

            // A frame's first chunk: the counts start again after it (its reading is not counted in them, its bytes are).
            if (!inFrame)
            {
                s.ApplyLiveSettings();
                std::string err;
                if (!s.session->BeginFrame(err))
                {
                    m_status->Fail("BeginFrame failed", err);
                    break;
                }
                inFrame = true;
                frame   = {};
            }
            frame.bytes += sizeof(ch) + padded;
            if (timing.hot) ++frame.hotChunks;
            if (timing.hot && timing.timed) ++frame.hotTimed;

            if (ch.id == cap::kChunkMirrorFrame && ch.size >= 24)
            {
                std::memcpy(&frame.frame, payload, 4);
                std::memcpy(&frame.slot, payload + 12, 4);
                std::memcpy(&frame.presentQpc, payload + 16, 8);
            }

            bool        ended = false;
            std::string chunkErr;
            const auto  chunkStart = timing.timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool  chunkOk    = cap::ReadChunk(ch, payload, decoding, s.session->Sink(), ended, &chunkErr);
            if (timing.timed) (timing.hot ? frame.chunkSampledUs : frame.chunkUs) += MicrosSince(chunkStart);
            ring.Release(&frame.signals);
            if (!chunkOk)
            {
                // The sink's own reason (a draw, a texture...) when the decoding had none to give.
                if (chunkErr.empty()) chunkErr = s.session->LastError();
                if (chunkErr.empty()) chunkErr = std::format("chunk {:#x} of {} bytes refused, no reason given", ch.id, ch.size);
                chunkErr = std::format("frame {}: {}", frame.frame ? frame.frame : m_stats->Frames(), chunkErr);
                m_status->Fail("the stream stops: a chunk could not be read", chunkErr);
                break;
            }

            if (ended)
            {
                inFrame = false;
                frame.Fold();
                if (!EndFrame(s, frame)) break;
            }
        }
    }

    bool GxSwitchGateway::EndFrame(Session& s, const sw::StreamFrame& frame)
    {
        m_stats->ChunksRead(frame);
        wxl::vulkan::render::GxSessionTimes times;
        std::string           err;
        const auto            endStart = std::chrono::steady_clock::now();
        const bool            endOk    = s.session->EndFrame(frame.frame, frame.presentQpc, frame.slot, times, err);
        m_stats->FrameEnded(frame, times, MicrosSince(endStart));
        if (!endOk)
        {
            m_status->Fail("EndFrame failed", err);
            return false;
        }
        m_stats->FrameRecorded(frame, times);

        // The client waits at its present for this frame's number.
        const bool published = frame.frame > 0;
        if (published)
        {
            host::transport::StoreRelease(s.ctrl->completedFrame, frame.frame);
            SetEvent(s.doneEvent);
        }
        m_stats->FramePublished(frame, times, published);
        return true;
    }
}
