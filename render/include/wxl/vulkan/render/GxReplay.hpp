// Offline Vulkan replay of a .gxcap/.mscap capture (MSCP v2).
// Replays the GX events on the Vulkan core (rhi/core/legacy), produces the Vulkan PNG
// and computes the parity metrics against the captured D3D9 back buffer.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wxl::vulkan::render {

    struct GxReplayOptions {
        std::string capturePath;
        std::string outputPng;   ///< empty: <folder>/<name>-vulkan.png
        std::string d3d9Png;     ///< empty: <folder>/<name>-d3d9.png (if a SHOT chunk is present)
        std::string diffPng;     ///< empty: <folder>/<name>-diff.png (if comparing)
        /// The translated programs' folder (legacy/Dx9ShaderLibrary.hpp): the programs found in its pack are not
        /// translated again, the new ones are written to it at the end. Empty: every program translated, nothing kept.
        std::string cacheFolder;
        int32_t     adapterIndex = -1;
        bool        validation = true;
        bool        halfPixelOffset = true;
        bool        strictShaders = false; ///< true: stop if a DX9 shader is refused
        uint32_t    maxDraws = 0;          ///< if > 0, stop the execution after maxDraws draws (debug)
        /// Steady frames replayed after the first: the same stream again on the resources it made, without
        /// translating or uploading anything again, each timed on the GPU. The image written is the last one's.
        uint32_t    repeat = 0;
        /// > 0 (with repeat): the GPU time of each draw of the last steady frame, the @p drawTimings longest listed with
        /// what they draw, and the totals by program pair and by render pass shape.
        uint32_t    drawTimings = 0;
        /// Render.SwitchShadowAnisotropy for the replay (GxSession::SetShadowAnisotropy): 0 leaves it as D3D9.
        uint32_t    shadowAnisotropy = 0;
        /// One draw in this many is timed and the frame's per-draw figures scaled (1: every draw);
        /// 0: the process-wide value (wxl::host::protocol::TimingSample, the engine's --timing-sample).
        uint32_t    timingSample = 0;
        /// The GPU's trail (core::GpuTrail) on the replayed frames, to weigh what it costs: 0 none (the default),
        /// 1 frames, passes and copies, 2 every draw too.
        uint32_t    gpuTrail = 0;
        /// Render.SwitchAlphaTestVariants: a draw whose alpha test is off takes its pixel program without it.
        bool        alphaTestVariants = true;
        std::string shaderDump;  ///< a folder: each translated program's SPIR-V written there (<name>.spv)
        /// A file; the pipeline key of each draw that asks for one, 8 bytes each in the draws' order (the
        /// partition test compares the groups it makes with another build's).
        std::string pipelineKeys;
        /// The Extensions folder the native passes' programs are read from (<folder>/<extension>/shaders/
        /// <name>.spv, wxl/vulkan/render/native/NativeShaders.hpp); empty: none, every native pass of the capture is skipped.
        std::string nativeExtensions;
        /// A native program ("<extension>/<name>") run on the backbuffer after the capture's
        /// last chunk, in each replayed frame (the steady ones too), reading the scene and the depth, with
        /// nativeAtEndParams as its parameter block (floats); its GPU time is in GxReplayReport::nativePassNotes.
        std::string        nativeAtEnd;
        std::vector<float> nativeAtEndParams;
        /// For tests: GxReplayReport::pixels holds the back buffer read back, BGRA8 as it is (its alpha too).
        bool               keepPixels = false;
    };

    struct GxReplayReport {
        bool        ok = false;
        std::string error;

        std::string adapterName;
        uint32_t    width = 0;
        uint32_t    height = 0;
        double      replayMs = 0.0;
        double      gpuMs = 0.0;

        uint32_t    draws = 0;
        uint32_t    drawsExecuted = 0;
        uint32_t    drawsSkippedFixed = 0;
        uint32_t    drawsSkippedShader = 0;
        uint32_t    drawsSkippedPipeline = 0;  ///< draws whose pipeline was refused (skipped, the replay goes on)
        uint32_t    clears = 0;
        uint32_t    targets = 0;
        uint32_t    copies = 0;
        uint32_t    stretches = 0;
        uint32_t    nativePasses = 0;         ///< native passes read
        uint32_t    nativePassesRun = 0;      ///< of them, run
        uint32_t    nativePassesRefused = 0;  ///< native pass chunks that break the format's rules (skipped)
        uint32_t    nativePingPongs = 0;      ///< fullscreen READS_SCENE passes executed via zero-copy backbuffer ping-pong
        uint32_t    nativeSceneCopies = 0;    ///< READS_SCENE passes using snapshot copy fallback
        uint64_t    registerBytesAllocated = 0; ///< bytes allocated for DX9 shader register files in frame constants ring
        std::vector<std::string> nativePassNotes;  ///< each name met, the first refusals

        uint32_t    shaders = 0;
        uint32_t    shadersTranslated = 0;   ///< programs with a module (from the library or translated now)
        uint32_t    shadersRefused = 0;
        uint32_t    shadersFromLibrary = 0;  ///< of the programs, those found in the library (both variants)
        std::string shaderLibraryNote;       ///< what the library did (read, saved), when cacheFolder is set
        uint32_t    fixedDraws = 0;
        uint32_t    programmableDraws = 0;
        uint32_t    textures = 0;
        uint32_t    texturesUploaded = 0;
        uint32_t    texturesUnsupported = 0;
        uint32_t    pipelinesCreated = 0;
        uint32_t    validationMessages = 0;

        bool        hasReference = false;
        uint64_t    totalPixels = 0;
        uint64_t    diffPixels = 0;       ///< pixels with |dC| > 2 / 255 on R, G or B
        double      diffPercent = 0.0;
        uint32_t    maxChannelDiff = 0;
        double      meanAbsDiff = 0.0;

        std::string writtenVulkanPng;
        std::string writtenD3d9Png;
        std::string writtenDiffPng;
        std::vector<std::string> shaderNotes;
        std::vector<std::string> formatNotes;
        std::vector<std::string> fixedNotes;
        uint32_t                 fixedTexGenDraws = 0;  ///< fixed draws with a generated texture coordinate
        std::vector<std::string> texGenNotes;           ///< the first of them, stage by stage

        std::vector<uint32_t>    pixels;        ///< GxReplayOptions::keepPixels, width x height BGRA8, rows from the top
        std::vector<double>      steadyGpuMs;   ///< GPU time of each steady frame (GxReplayOptions::repeat)
        std::vector<std::string> profileNotes;  ///< GxReplayOptions::drawTimings
        /// The host's own time per draw in the steady frames (the stream read and recorded on the CPU, the
        /// frame with the draw timings left out): median over the frames, then each draw step's median.
        std::string steadyCpuNote;
    };

    GxReplayReport ReplayGxCapture(const GxReplayOptions& options);

} // namespace wxl::vulkan::render
