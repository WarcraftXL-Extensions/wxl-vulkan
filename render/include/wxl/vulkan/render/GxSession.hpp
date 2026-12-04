// The persistent GX replay session of the Vulkan switch. It shares the Vulkan execution core of GxReplay
// (DX9 -> SPIR-V translation, fixed pipeline, bindless) without making again the shaders, textures or static pools
// between frames, and hands each frame over in a SharedImage (a D3D11 texture shared by NT handle).

#ifndef WXL_VULKAN_RENDER_GX_SESSION_HPP
#define WXL_VULKAN_RENDER_GX_SESSION_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/FrameHooks.hpp"
#include "wxl/vulkan/render/GpuTelemetry.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/SharedImage.hpp"
#include "wxl/vulkan/render/base/Result.hpp"

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::render::legacy {
    class Dx9ShaderLibrary;
}

namespace wxl::vulkan::render::native {
    class Registry;
}

namespace wxl::vulkan::render {

    struct GxSessionDesc {
        uint32_t width = 0;
        uint32_t height = 0;

        /// The 2 SharedImage imported from the D3D11 NT handles.
        bool keyedMutex = true;
        void* sharedHandles[2] = { nullptr, nullptr };

        /// The pipeline cache kept from one session to the next (without it every pipeline is built again at each
        /// start, in the frame that first needed it). Empty: none.
        std::string pipelineCacheFile;
        /// Render.SwitchPipelineWarm: the last sessions' pipelines built again at the start, on a thread
        /// of their own (core::PipelinesDesc::warm).
        bool pipelineWarm = false;

        /// The frames the session may have on the GPU at once (Render.SwitchFramesInFlight): 2 or 3.
        uint32_t framesInFlight = 2;

        /// Render.SwitchTexelStaging: the texels written into a ring in the system's memory, which the GPU
        /// copies from across the bus, instead of the GPU's own memory seen through the bus (ReBAR), whose writes
        /// go at the PCIe link's rate.
        bool systemTexelStaging = false;

        /// Render.SwitchGpuTrail: how far the GPU got, kept for a lost device's report (core::GpuTrail):
        /// 0 off, 1 frames, passes, copies and native passes, 2 every draw too.
        uint32_t gpuTrail = 1;

        /// The engine's translated programs: a program found there is not translated again, a new one is
        /// kept there. Null: each program translated at its first sight in the session.
        std::shared_ptr<legacy::Dx9ShaderLibrary> shaderLibrary;

        /// The native programs (wxl/vulkan/render/native/NativeShaders.hpp) the stream's native passes run, found by
        /// their name. Null: every native pass is skipped (and said so).
        std::shared_ptr<native::Registry> nativePrograms;

        /// Optional host scheduler table (the task sets of WXL_HostSchedulerApi) for multithreaded M2 animation
        /// evaluation and culling. The table registers the calling session thread with the scheduler on first use.
        /// Null: the work runs on the session thread. The table must outlive the session.
        const WXL_HostSchedulerApi* taskScheduler = nullptr;

        /// What an outside caller records into each frame (FrameHooks.hpp). Null: nothing. It must outlive the session.
        FrameHooks* frameHooks = nullptr;
    };

    /// One native program's figures in a frame: the passes recorded (and the host's time recording them), and
    /// the GPU time of the passes whose timestamps came back in this frame (those of an earlier frame of the same slot).
    struct NativePassFigure {
        std::string name;
        uint32_t    runs = 0;
        double      cpuUs = 0;
        uint32_t    timed = 0;
        double      gpuUs = 0, gpuMaxUs = 0;
        double      gpuMinUs = 0;  ///< the shortest (0 until timed): a figure the other work on the GPU moves least
    };

    struct GxSessionTimes {
        double recordUs = 0;
        double gpuUs = 0;
        double copyUs = 0;
        uint32_t draws = 0;
        uint32_t drawsExecuted = 0;
        uint32_t drawsSkippedZero = 0;
        uint32_t drawsSkippedShader = 0;
        uint32_t drawsSkippedFixed = 0;
        uint32_t drawsTexGen = 0;         ///< fixed draws with a generated texture coordinate (projected circles, blobs)
        uint32_t drawsSkippedStream0 = 0;
        uint32_t drawsSkippedNoRp = 0;
        uint32_t drawsSkippedIndex = 0;
        /// Draws whose pipeline the driver refused (or that asked what the GPU cannot do): skipped, the
        /// session goes on.
        uint32_t drawsSkippedPipeline = 0;
        uint32_t pipelinesRefused = 0;    ///< pipelines refused this frame (each said once in the log)
        uint32_t drawsMissingBuffer = 0;  ///< draws with a vertex attribute whose buffer the host does not hold
        uint32_t textureBindsMissing = 0; ///< texture stages bound to a texture the host does not hold (sampled as the dummy white)
        /// Where the recording went, in microseconds of the frame: pipeline lookups (Pipelines::Get per
        /// draw), the shader registers written per draw, the pool data copied, the rest of the draws.
        double pipelineUs = 0, registersUs = 0, dataUs = 0, drawUs = 0;
        uint32_t renderPassBreaks = 0;    ///< EndRendering calls that closed an open pass
        double slotWaitUs = 0;            ///< Frames::Begin waiting for the GPU to give the frame's slot back
        double textureUs = 0;             ///< textures made and uploaded
        uint64_t textureBytes = 0;
        uint32_t pipelinesBuilt = 0;      ///< pipelines created during the frame
        double pipelineBuildMs = 0;       ///< the time their creation took
        uint32_t midFrameFlushes = 0;     ///< staging past 48 MiB: the commands so far submitted, the frame went on in the next slot
        double midFrameFlushUs = 0;
        double midFrameFlushWaitUs = 0;   ///< of midFrameFlushUs, waiting for the GPU to give that next slot back
        double submitUs = 0;              ///< the frame's last submit (the shared way: with the shared image's keyed mutex)
        /// A draw's steps, summed over the frame (where the host's time per draw goes): the programs found and the
        /// fixed state built, the shader registers, the texture slots, the vertex layout and the pipeline's description
        /// (with the pool sources), the pipeline lookup, then the commands: the textures' layouts, barriers and the pass, the
        /// pipeline, descriptors and push constants bound, the dynamic state and vertex buffers, the index buffer and the draw.
        static constexpr uint32_t kDrawSteps = 9;
        double drawStepUs[kDrawSteps] = {};
        /// One draw in this many was timed, the draws' figures above (pipelineUs, registersUs, drawUs, drawStepUs)
        /// are the timed draws' sums scaled to all the frame's draws; 1: every draw was timed.
        uint32_t timingSample = 1;
        uint32_t shaders = 0;
        uint32_t textures = 0;
        uint32_t pipelines = 0;
        std::string skipNote;
        /// What the GPU is given: texture layout changes (each a barrier from all commands), buffer barriers,
        /// targets bound, pool bytes copied; and, when the GPU time of a frame that came back (gpuUs) passed 12 ms, what
        /// that frame held (gpuSpikeNote).
        uint32_t layoutChanges = 0, bufferBarriers = 0, targets = 0;
        uint64_t poolCopyBytes = 0;
        std::string gpuSpikeNote;
        /// The frame whose GPU timestamps came back: its GPU time without what overlapped the frame before
        /// (end less the later of its start and the frame before's end), its parity and draws, and the time of its render
        /// passes on the backbuffer and on targets (each pass between two timestamps written after all commands).
        bool     gpuFrameKnown = false;
        uint32_t gpuFrame = 0, gpuFrameDraws = 0;
        double   gpuExclusiveUs = 0, gpuBackbufferPassUs = 0, gpuTargetPassUs = 0;
        /// Render pass shapes met for the first time this frame: target, formats, the depth it got.
        std::string passNote;
        /// Once, the pipelines' warm-up: off, or what it did when its thread is done.
        std::string warmNote;
        /// The native passes (kChunkNativePass) of the frame: received and checked, of them run,
        /// skipped (no program, a target the host does not hold, a refused pipeline...: said once per name and reason),
        /// and refused (a chunk that breaks the format's rules: skipped too, the stream goes on); the lines to write for
        /// this frame (a name met for the first time, a skip's first reason, the first refusals); the figures
        /// by program (NativePassFigure).
        uint32_t nativePasses = 0, nativePassesRun = 0, nativePassesSkipped = 0, nativePassesRefused = 0;
        std::vector<std::string> nativePassNotes;
        std::vector<NativePassFigure> nativeFigures;
        /// The warm-up so far (pipelines taken from it by draws, draws that waited for it, built, known).
        uint32_t warmTaken = 0, warmWaited = 0, warmBuilt = 0, warmKnown = 0;
        /// Where a loading frame goes: the textures received, the images made for them and the time
        /// that took (image, views, bindless slot), the time their texels took to reach the staging ring; the pool
        /// data records and bytes, the pools made and their time; the shaders translated and their time; of the
        /// pipelines built, those the driver found whole in its cache, and the slowest.
        struct Loading {
            uint32_t textures = 0, imagesMade = 0;
            double   imageMakeUs = 0, texelCopyUs = 0;
            uint32_t dataRecords = 0, poolsMade = 0;
            uint64_t dataBytes = 0;
            double   poolMakeUs = 0;
            uint32_t shaders = 0;             ///< programs received (OnShader)
            uint32_t shadersFromLibrary = 0;  ///< of them, found in the library: nothing translated
            uint32_t shadersTranslated = 0;   ///< of them, translated in the frame (a variant or both)
            double   shaderUs = 0;            ///< the time of all of them
            uint32_t pipelineCacheHits = 0;
            double   pipelineSlowestMs = 0;
            /// The texels' way into the staging ring: their bytes, the copies alone (texelCopyUs also holds
            /// the ring's allocations), the ring's chunks made for them and their time; the PCIe link (NVML) read
            /// when the frame's texels pass 4 MiB, then every 16 MiB, and at the frame's end; each reading with the
            /// copies' rate since the one before (texelSteps).
            uint64_t texelBytes = 0;
            double   texelMemcpyUs = 0;
            uint32_t ringChunksMade = 0;
            double   ringGrowUs = 0;
            bool     texelsInSystemMemory = false;  ///< the ring they went to (GxSessionDesc::systemTexelStaging)
            uint64_t texelFreshBytes = 0;  ///< of texelBytes, written into chunks made in the frame (first touches)
            double   texelFreshUs = 0;
            telemetry::PcieLink linkFirst, linkEnd;
            uint32_t linkGenMin = 0, linkGenMax = 0, linkReadings = 0;
            double   linkReadUs = 0;
            std::string texelSteps;
        } loading;
    };

    class GxSession {
    public:
        static Result<std::unique_ptr<GxSession>> Create(Context& context, const GxSessionDesc& desc);

        ~GxSession();
        GxSession(const GxSession&) = delete;
        GxSession& operator=(const GxSession&) = delete;

        uint32_t Drawn() const { return m_hostFrame; }
        wxl::host::capture::StreamSink& Sink();
        /// What made the sink refuse a chunk (ReadChunk only says that it did), or empty.
        const std::string& LastError() const;

        bool BeginFrame(std::string& error);
        /// The anisotropy at most of the textures read in passes whose depth target is a texture (the shadow maps);
        /// 0: as the textures ask (Render.SwitchShadowAnisotropy).
        void SetShadowAnisotropy(uint32_t anisotropy);
        /// On (the default): a draw whose alpha test is off takes its pixel program without the test
        /// (Render.SwitchAlphaTestVariants); off: every draw takes it with the test.
        void SetAlphaTestVariants(bool on);
        bool EndFrame(uint32_t clientFrame, uint64_t requestQpc, GxSessionTimes& times, std::string& error);
        bool EndFrame(uint32_t clientFrame, uint64_t requestQpc, uint32_t slotIndex, GxSessionTimes& times, std::string& error);
        bool Resize(uint32_t width, uint32_t height, void* sharedHandle0, void* sharedHandle1, bool keyedMutex, std::string& error);

    private:
        struct Impl;
        GxSession() = default;

        std::unique_ptr<Impl> m_impl;
        uint32_t m_hostFrame = 0;
    };

} // namespace wxl::vulkan::render

#endif
