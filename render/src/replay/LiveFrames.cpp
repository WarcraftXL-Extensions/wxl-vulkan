// The live frames of the switch session (LIVE: nothing here runs in wxl-vulkan-gx-replay): the shared images the frames end
// in, the resize, the frame's begin and end with their figures for the gateway's log (GxSessionTimes), and the
// mid-frame submit of a loading frame whose staging passed 48 MiB.

#include "replay/ReplayExecutor.hpp"

#include <filesystem>
#include <format>
#include <fstream>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::ImportShared(uint32_t w, uint32_t h, void* h0, void* h1, bool keyedMutex, std::string& error) {
        if (!m_device) {
            error = "null Vulkan device in ImportShared";
            return false;
        }
        m_sharedKeyedMutex = keyedMutex;
        void* handles[2]   = { h0, h1 };
        const char* names[2] = { "gx-switch-0", "gx-switch-1" };
        for (int i = 0; i < 2; i++) {
            SharedImageDesc d;
            d.ntHandle   = handles[i];
            d.width      = w;
            d.height     = h;
            d.format     = VK_FORMAT_B8G8R8A8_UNORM;
            d.keyedMutex = keyedMutex;
            d.usage      = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            d.name       = names[i];
            auto res = SharedImage::Import(*m_device, d);
            CloseHandle(handles[i]);
            handles[i] = nullptr;
            if (!res) {
                for (int j = i + 1; j < 2; j++) {
                    if (handles[j]) CloseHandle(handles[j]);
                }
                m_shared[0].reset();
                m_shared[1].reset();
                error = std::format("SharedImage::Import[{}]: {}", i, res.Failure().what);
                return false;
            }
            m_shared[i] = std::move(res.Value());
        }
        return true;
    }

    bool ReplayExecutor::Resize(uint32_t w, uint32_t h, void* h0, void* h1, bool keyedMutex, std::string& error) {
        if (w == 0 || h == 0 || !h0 || !h1) {
            if (h0) CloseHandle(h0);
            if (h1) CloseHandle(h1);
            error = "invalid parameters in GxSession::Resize";
            return false;
        }
        if (m_slot) {
            CloseHandle(h0);
            CloseHandle(h1);
            error = "Resize called during an active frame";
            return false;
        }
        if (!m_frames || !m_frames->WaitIdle()) {
            CloseHandle(h0);
            CloseHandle(h1);
            ReportDeviceLoss("the wait before a resize");
            error = "WaitIdle failed before Resize";
            return false;
        }

        const auto& vk = m_device->Vk();
        m_inRenderPass    = false;
        m_currentColorTex = 0;
        m_currentDepthTex = 0;
        m_shared[0].reset();
        m_shared[1].reset();
        for (uint32_t i = 0; i < 2; ++i) {
            if (m_backbufferSlot[i] != core::kNoSlot && m_bindless && m_frames) {
                m_bindless->RemoveImage(m_backbufferSlot[i], *m_frames);
            }
            m_backbufferSlot[i] = core::kNoSlot;
            if (m_backbufferView[i]) {
                vk.vkDestroyImageView(m_device->Handle(), m_backbufferView[i], nullptr);
                m_backbufferView[i] = VK_NULL_HANDLE;
            }
            if (m_backbuffer[i].handle) {
                m_allocator->Destroy(m_backbuffer[i]);
                m_backbuffer[i] = {};
            }
            m_backbufferLayout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        m_activeBackbuffer = 0;
        if (m_depthStencilView) {
            vk.vkDestroyImageView(m_device->Handle(), m_depthStencilView, nullptr);
            m_depthStencilView = VK_NULL_HANDLE;
        }
        if (m_depthView) {
            vk.vkDestroyImageView(m_device->Handle(), m_depthView, nullptr);
            m_depthView = VK_NULL_HANDLE;
        }
        // The depth's view the native passes read (the GPU is idle: WaitIdle above).
        if (m_depthSampleSlot != core::kNoSlot) m_bindless->RemoveImage(m_depthSampleSlot, *m_frames);
        m_depthSampleSlot = core::kNoSlot;
        if (m_depthSampleView) {
            vk.vkDestroyImageView(m_device->Handle(), m_depthSampleView, nullptr);
            m_depthSampleView = VK_NULL_HANDLE;
        }
        RetireNativeScene();
        RetireSceneDepth();
        if (m_depthBuffer.handle) {
            m_allocator->Destroy(m_depthBuffer);
            m_depthBuffer = {};
        }
        m_hasBackbuffer = false;
        m_depthLayout   = VK_IMAGE_LAYOUT_UNDEFINED;

        if (!ImportShared(w, h, h0, h1, keyedMutex, error)) {
            return false;
        }

        m_slot = m_frames->Begin();
        m_bound = {};  // a command buffer begun: nothing bound in it
        if (!m_slot) {
            error = "Frames::Begin failed in Resize";
            return false;
        }
        m_report.width  = w;
        m_report.height = h;
        if (!CreateBackbuffer(w, h)) {
            error = m_report.error;
            return false;
        }
        const uint64_t val = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
        m_slot             = nullptr;
        if (!val || !m_timeline->Wait(val)) {
            ReportDeviceLoss("the resize's submit");
            error = "GPU submit/wait failed in Resize";
            return false;
        }
        error.clear();
        return true;
    }

    bool ReplayExecutor::BeginFrame(std::string& error) {
        m_report.error.clear();
        m_frameBeginUs        = NowUs();
        m_frameDraws          = 0;
        m_frameDrawsExecuted  = 0;
        m_frameSkippedZero    = 0;
        m_frameSkippedShader  = 0;
        m_frameSkippedFixed   = 0;
        m_frameTexGenDraws    = 0;
        m_frameSkippedStream0 = 0;
        m_frameSkippedNoRp    = 0;
        m_frameSkippedIndex   = 0;
        m_frameSkippedPipeline = 0;
        m_frameMissingBuffer  = 0;
        m_frameMissingTexture = 0;
        m_framePipelineUs = m_frameRegistersUs = m_frameDataUs = m_frameDrawUs = 0;
        for (double& step : m_drawStepUs) step = 0;
        m_frameOnDraws = m_frameTimedDraws = 0;
        m_frameTextureUs = 0;
        m_frameTextureBytes = 0;
        m_frameLoading      = {};
        m_texelStepBytes    = 0;
        m_texelStepUs       = 0;
        m_frameFlushUs = 0;
        m_frameFlushWaitUs = 0;
        m_frameFlushes = 0;
        if (m_pipelines) { double ignored = 0; m_pipelines->TakeBuilt(ignored); }
        m_frameBreaks = 0;
        m_frameLayoutChanges = m_frameBufferBarriers = m_frameTargets = 0;
        m_framePoolCopyBytes = 0;
        m_frameSkipNote.clear();
        m_frameNativePasses = m_frameNativeRun = m_frameNativeSkipped = m_frameNativeRefused = 0;
        m_nativePingPongs    = 0;
        m_frameRegisterBytes = 0;
        m_nativeFrameFigures.clear();
        ++m_nativeFrame;
        // The native programs whose file changed since the last frame taken in (never reads the disk).
        if (m_native) m_native->Poll();
        m_currentColorTex     = 0;
        m_currentColorPlane  = 0;
        m_currentDepthTex    = 0;
        m_sceneTag           = 0;
        m_frameLightsCpu.clear();
        m_frameLightsAddr    = 0;
        m_frameLightsCount   = 0;
        m_frameLightsSlot    = nullptr;
        m_frameLightsBegun   = 0;
        m_hasVisualSunDir    = false;
        m_visualSunDot       = -2.0f;
        m_inRenderPass       = false;
        m_bufferBarrierNeeded = false;
        m_poolsReadSinceBarrier = true;  // the frames still in flight read the pools

        const double waitStartUs = NowUs();
        m_slot = m_frames->Begin();
        m_bound = {};  // a command buffer begun: nothing bound in it
        m_frameSlotWaitUs = NowUs() - waitStartUs;
        if (!m_slot) {
            ReportDeviceLoss("the wait for a frame slot (Frames::Begin)");
            error = "device lost (Frames::Begin)";
            return false;
        }
        m_registersDirty[0] = m_registersDirty[1] = true;  // the slot's rings start again
        ++m_frameSerial;
        m_framePart = 0;
        if (m_trail) {
            m_trail->Begin(m_slot->index, m_slot->commands);
            m_trail->Mark(core::TrailKind::FrameBegin, static_cast<uint32_t>(m_frameSerial), 0);
        }
        TimestampBegin();
        NativeSlotBegun();
        if (!DrainPendingSkinSheets()) {
            error = m_report.error;
            return false;
        }
        FlushNativeM2Uploads();
        if (FrameHooks* hooks = m_sessionDesc.frameHooks) {
            hooks->FrameBegun({ m_slot->commands, m_slot->index, m_report.width, m_report.height, m_frameSerial, 0 });
            m_bound = {};  // what the hooks bound is not the replay's
        }
        return true;
    }

    bool ReplayExecutor::EndFrame(uint32_t clientFrame, [[maybe_unused]] uint64_t requestQpc, uint32_t slotIndex, [[maybe_unused]] uint32_t hostFrame, GxSessionTimes& times, std::string& error) {
        m_endingFrame = clientFrame;
        if (!m_slot) {
            error = "EndFrame without an active BeginFrame";
            return false;
        }
        EndRendering();
        if (FrameHooks* hooks = m_sessionDesc.frameHooks) {
            hooks->FrameEnding({ m_slot->commands, m_slot->index, m_report.width, m_report.height, m_frameSerial, clientFrame });
            m_bound = {};
        }
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(),
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
        TimestampEnd();

        double t1 = 0.0;
        double t2 = 0.0;
        const uint32_t idx    = slotIndex & 1u;
        SharedImage*   target = m_shared[idx].get();
        if (!target) {
            error = "SharedImage target missing";
            return false;
        }
        Trail(core::TrailKind::SharedCopy, idx, clientFrame);
        target->Acquire(m_slot->commands, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy region{};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.extent         = { m_report.width, m_report.height, 1 };
        m_device->Vk().vkCmdCopyImage(m_slot->commands, ActiveBackbuffer().handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      target->Image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        target->Release(m_slot->commands, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        Trail(core::TrailKind::Submit, 0);
        const double   submitStart = NowUs();
        const uint64_t val = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE, target->SubmitChain());
        if (m_trail) m_trail->Submitted(clientFrame, val);
        if (val && m_sessionDesc.frameHooks) m_sessionDesc.frameHooks->FrameSubmitted(val);
        m_slot             = nullptr;
        t1                 = NowUs();
        times.submitUs     = t1 - submitStart;  // with the keyed mutex's acquire of the shared image
        if (!val) {
            ReportDeviceLoss("the frame's submit (submit SharedImage)");
            error = "device lost (submit SharedImage)";
            return false;
        }
        if (!m_sharedKeyedMutex && !m_timeline->Wait(val)) {
            ReportDeviceLoss("the wait for a frame without the keyed mutex");
            error = "device lost (wait plain NT)";
            return false;
        }
        t2 = NowUs();
        times.copyUs = 0.0;

        times.recordUs          = t1 - m_frameBeginUs;
        times.gpuUs             = t2 - t1;
        times.draws             = m_frameDraws;
        times.drawsExecuted     = m_frameDrawsExecuted;
        times.drawsSkippedZero  = m_frameSkippedZero;
        times.drawsSkippedShader = m_frameSkippedShader;
        times.drawsSkippedFixed = m_frameSkippedFixed;
        times.drawsTexGen       = m_frameTexGenDraws;
        times.drawsSkippedStream0 = m_frameSkippedStream0;
        times.drawsSkippedNoRp  = m_frameSkippedNoRp;
        times.drawsSkippedIndex = m_frameSkippedIndex;
        times.drawsSkippedPipeline = m_frameSkippedPipeline;
        times.pipelinesRefused  = m_pipelines ? m_pipelines->TakeRefused() : 0;
        times.drawsMissingBuffer  = m_frameMissingBuffer;
        times.textureBindsMissing = m_frameMissingTexture;
        times.slotWaitUs          = m_frameSlotWaitUs;
        times.textureUs           = m_frameTextureUs;
        times.midFrameFlushes     = m_frameFlushes;
        times.midFrameFlushUs     = m_frameFlushUs;
        times.midFrameFlushWaitUs = m_frameFlushWaitUs;
        times.textureBytes        = m_frameTextureBytes;
        // The link once the frame's texels are in, for a frame that brought many.
        if (m_frameLoading.texelBytes >= kTexelLinkFirst) {
            m_frameLoading.linkEnd = telemetry::CurrentLink();
            NoteLink(m_frameLoading.linkEnd);
        }
        times.loading = m_frameLoading;
        if (m_pipelines) {
            times.loading.pipelineCacheHits = m_pipelines->BuiltCacheHits();
            times.loading.pipelineSlowestMs = m_pipelines->BuiltSlowestMs();
            times.pipelinesBuilt = m_pipelines->TakeBuilt(times.pipelineBuildMs);
        }
        if (m_lastGpuUs >= 0.0) times.gpuUs = m_lastGpuUs;
        // The draws' figures were taken on the timed draws: scaled to all the frame's draws.
        const double drawScale    = m_frameTimedDraws ? static_cast<double>(m_frameOnDraws) / m_frameTimedDraws : 0.0;
        times.timingSample        = m_timingSample;
        times.pipelineUs          = m_framePipelineUs * drawScale;
        times.registersUs         = m_frameRegistersUs * drawScale;
        times.dataUs              = m_frameDataUs;
        times.drawUs              = m_frameDrawUs * drawScale;
        for (uint32_t i = 0; i < GxSessionTimes::kDrawSteps; ++i) times.drawStepUs[i] = m_drawStepUs[i] * drawScale;
        times.renderPassBreaks    = m_frameBreaks;
        times.layoutChanges       = m_frameLayoutChanges;
        times.bufferBarriers      = m_frameBufferBarriers;
        times.targets             = m_frameTargets;
        times.poolCopyBytes       = m_framePoolCopyBytes;
        times.gpuSpikeNote        = std::move(m_gpuSpikeNote);
        m_gpuSpikeNote.clear();
        times.passNote            = std::move(m_passNote);
        if (m_pipelines) {
            const core::PipelinesWarmReport warm = m_pipelines->WarmReport();
            times.warmTaken  = warm.taken;
            times.warmWaited = warm.waited;
            times.warmBuilt  = warm.built;
            times.warmKnown  = warm.known;
            if (!m_warmLogged && (!warm.on || warm.done)) {
                m_warmLogged   = true;
                times.warmNote = !warm.on
                                     ? std::string("off (Render.SwitchPipelineWarm 0): each pipeline is built in the frame that first needs it")
                                     : std::format("on (Render.SwitchPipelineWarm 1): {}; built {} on its own thread in {:.1f} ms ({} refused), "
                                                   "taken by the draws so far {} ({} of them waited for it)",
                                                   warm.state, warm.built, warm.ms, warm.refused, warm.taken, warm.waited);
            }
        }
        m_passNote.clear();
        times.gpuFrameKnown       = m_gpuFrameKnown;
        times.gpuFrame            = m_gpuFrame;
        times.gpuFrameDraws       = m_gpuFrameDraws;
        times.gpuExclusiveUs      = m_gpuExclusiveUs;
        times.gpuBackbufferPassUs = m_gpuBackbufferPassUs;
        times.gpuTargetPassUs     = m_gpuTargetPassUs;
        m_gpuFrameKnown           = false;
        times.shaders           = static_cast<uint32_t>(m_shaders.size());
        times.textures          = static_cast<uint32_t>(m_textures.size());
        times.pipelines         = m_pipelines ? m_pipelines->Count() : 0;
        times.skipNote          = m_frameSkipNote;
        times.nativePasses        = m_frameNativePasses;
        times.nativePassesRun     = m_frameNativeRun;
        times.nativePassesSkipped = m_frameNativeSkipped;
        times.nativePassesRefused = m_frameNativeRefused;
        times.nativePassNotes     = std::move(m_nativeNotes);
        m_nativeNotes.clear();
        times.nativeFigures       = std::move(m_nativeFrameFigures);
        m_nativeFrameFigures.clear();

        error.clear();
        return true;
    }

    bool ReplayExecutor::FlushMidFrame() {
        const double flushStart = NowUs();
        struct FlushClock {
            double&   total;
            uint32_t& count;
            double    start;
            ~FlushClock() {
                total += NowUs() - start;
                ++count;
            }
        } flushClock{ m_frameFlushUs, m_frameFlushes, flushStart };
        EndRendering();
        Trail(core::TrailKind::Submit, 1);
        const uint64_t val = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
        if (m_trail) m_trail->Submitted(0, val);
        m_slot             = nullptr;
        if (!val) {
            ReportDeviceLoss("a mid-frame submit");
            m_report.error = "GPU FlushMidFrame failed";
            return false;
        }
        const double waitStart = NowUs();
        m_slot                 = m_frames->Begin();
        m_bound = {};  // a command buffer begun: nothing bound in it
        m_frameFlushWaitUs += NowUs() - waitStart;
        if (!m_slot) {
            ReportDeviceLoss("the wait for a frame slot after a mid-frame submit");
            m_report.error = "Frames::Begin failed after FlushMidFrame";
            return false;
        }
        if (m_trail) {
            m_trail->Begin(m_slot->index, m_slot->commands);
            m_trail->Mark(core::TrailKind::FrameBegin, static_cast<uint32_t>(m_frameSerial + 1), ++m_framePart);
        }
        m_registersDirty[0] = m_registersDirty[1] = true;  // the slot's rings start again
        m_poolsReadSinceBarrier = true;
        ++m_frameSerial;
        NativeSlotBegun();
        return true;
    }

} // namespace wxl::vulkan::render::replay
