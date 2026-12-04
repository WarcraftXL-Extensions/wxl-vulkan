// CLI tool wxl-vulkan-gx-replay: replays a .gxcap/.mscap capture on Vulkan and compares the result with D3D9.

#include "wxl/vulkan/render/GxReplay.hpp"
#include "wxl/host/cpu/Features.hpp"
#include "wxl/host/kernels/Kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    wxl::vulkan::render::GxReplayOptions opt;
    // The kernels' variants as the engine picks them (the pipelines' keys are hashed with them).
    std::printf("wxl-vulkan-gx-replay: %s\n", wxl::host::kernels::Select(wxl::host::kernels::Request{}, wxl::host::cpu::Detect()).line);

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            opt.outputPng = argv[++i];
        } else if (arg == "--d3d9" && i + 1 < argc) {
            opt.d3d9Png = argv[++i];
        } else if (arg == "--diff" && i + 1 < argc) {
            opt.diffPng = argv[++i];
        } else if (arg == "--adapter" && i + 1 < argc) {
            opt.adapterIndex = std::atoi(argv[++i]);
        } else if (arg == "--no-validation") {
            opt.validation = false;
        } else if (arg == "--no-half-pixel") {
            opt.halfPixelOffset = false;
        } else if (arg == "--strict-shaders") {
            opt.strictShaders = true;
        } else if (arg == "--max-draws" && i + 1 < argc) {
            opt.maxDraws = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--gpu-trail" && i + 1 < argc) {
            opt.gpuTrail = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--repeat" && i + 1 < argc) {
            opt.repeat = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--draw-timings" && i + 1 < argc) {
            opt.drawTimings = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--shadow-aniso" && i + 1 < argc) {
            opt.shadowAnisotropy = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--timing-sample" && i + 1 < argc) {
            opt.timingSample = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--no-alpha-test-variants") {
            opt.alphaTestVariants = false;
        } else if (arg == "--dump-shaders" && i + 1 < argc) {
            opt.shaderDump = argv[++i];
        } else if (arg == "--shader-cache" && i + 1 < argc) {
            opt.cacheFolder = argv[++i];
        } else if (arg == "--pipeline-keys" && i + 1 < argc) {
            opt.pipelineKeys = argv[++i];
        } else if (arg == "--native" && i + 1 < argc) {
            opt.nativeExtensions = argv[++i];  // an Extensions folder (<ext>/shaders/<name>.spv)
        } else if (arg == "--native-at-end" && i + 1 < argc) {
            opt.nativeAtEnd = argv[++i];       // "<extension>/<name>" run after the capture's last chunk
        } else if (arg == "--native-params" && i + 1 < argc) {
            for (std::string_view rest = argv[++i]; !rest.empty();) {  // floats separated by commas
                const size_t comma = rest.find(',');
                opt.nativeAtEndParams.push_back(std::strtof(std::string(rest.substr(0, comma)).c_str(), nullptr));
                rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
            }
        } else if (opt.capturePath.empty() && arg[0] != '-') {
            opt.capturePath = arg;
        } else {
            std::printf("usage: wxl-vulkan-gx-replay <capture.gxcap> [--out vk.png] [--d3d9 d3d9.png] [--diff diff.png] [--adapter i] [--max-draws N] [--no-validation] [--no-half-pixel] [--strict-shaders] [--repeat N] [--gpu-trail 0|1|2|3] [--draw-timings N] [--shadow-aniso N] [--timing-sample N] [--no-alpha-test-variants] [--dump-shaders dir] [--shader-cache dir] [--pipeline-keys file] [--native extensions-dir] [--native-at-end ext/name] [--native-params f,f,...]\n");
            return 2;
        }
    }

    if (opt.capturePath.empty()) {
        std::printf("usage: wxl-vulkan-gx-replay <capture.gxcap> [--out vk.png] [--d3d9 d3d9.png] [--diff diff.png] [--adapter i] [--max-draws N] [--no-validation] [--no-half-pixel] [--strict-shaders] [--repeat N] [--gpu-trail 0|1|2|3] [--draw-timings N] [--shadow-aniso N] [--timing-sample N] [--no-alpha-test-variants] [--dump-shaders dir] [--shader-cache dir] [--pipeline-keys file] [--native extensions-dir] [--native-at-end ext/name] [--native-params f,f,...]\n");
        return 2;
    }

    const wxl::vulkan::render::GxReplayReport r = wxl::vulkan::render::ReplayGxCapture(opt);
    if (!r.ok) {
        std::fprintf(stderr, "wxl-vulkan-gx-replay: FAILED: %s\n", r.error.c_str());
        return 1;
    }

    std::printf("wxl-vulkan-gx-replay: %s (%ux%u)\n", opt.capturePath.c_str(), r.width, r.height);
    std::printf("  GPU          : %s\n", r.adapterName.c_str());
    std::printf("  Duration     : %.2f ms total (GPU %.2f ms), %u pipelines, %u validation messages\n",
                r.replayMs, r.gpuMs, r.pipelinesCreated, r.validationMessages);
    std::printf("  Commands     : %u/%u draws executed (%u fixed, %u programmable, %u skipped shader, %u skipped fixed), %u clears, %u targets, %u copies, %u stretches\n",
                r.drawsExecuted, r.draws, r.fixedDraws, r.programmableDraws, r.drawsSkippedShader, r.drawsSkippedFixed,
                r.clears, r.targets, r.copies, r.stretches);
    std::printf("  Coverage     : shaders %u/%u translated (%u refused) | textures %u/%u loaded (%u unsupported formats)\n",
                r.shadersTranslated, r.shaders, r.shadersRefused, r.texturesUploaded, r.textures, r.texturesUnsupported);
    if (!opt.cacheFolder.empty())
        std::printf("  Library      : %u programs found in the library; %s\n", r.shadersFromLibrary,
                    r.shaderLibraryNote.c_str());
    if (!r.writtenVulkanPng.empty()) std::printf("  Vulkan PNG   : %s\n", r.writtenVulkanPng.c_str());
    if (!r.writtenD3d9Png.empty())   std::printf("  D3D9 PNG     : %s\n", r.writtenD3d9Png.c_str());
    if (!r.writtenDiffPng.empty())   std::printf("  Diff PNG     : %s\n", r.writtenDiffPng.c_str());

    if (r.hasReference) {
        std::printf("  D3D9 parity  : %.4f%% pixels > 2/255 (%llu / %llu), max diff %u/255, mean %.3f/255\n",
                    r.diffPercent, static_cast<unsigned long long>(r.diffPixels),
                    static_cast<unsigned long long>(r.totalPixels), r.maxChannelDiff, r.meanAbsDiff);
    } else {
        std::printf("  D3D9 parity  : no reference image (SHOT chunk absent)\n");
    }

    if (!r.steadyGpuMs.empty()) {
        std::vector<double> sorted = r.steadyGpuMs;
        std::sort(sorted.begin(), sorted.end());
        std::printf("  Steady frames: %zu, GPU min %.3f ms, p50 %.3f ms, max %.3f ms (the last %.3f ms)\n", sorted.size(), sorted.front(),
                    sorted[sorted.size() / 2], sorted.back(), r.steadyGpuMs.back());
    }
    if (!r.steadyCpuNote.empty()) std::printf("  %s\n", r.steadyCpuNote.c_str());
    for (const auto& n : r.profileNotes) std::printf("  %s\n", n.c_str());
    for (const auto& s : r.shaderNotes) std::printf("  [shader refused] %s\n", s.c_str());
    for (const auto& f : r.formatNotes) std::printf("  [format]        %s\n", f.c_str());
    for (const auto& x : r.fixedNotes)  std::printf("  [fixed]         %s\n", x.c_str());
    if (r.fixedTexGenDraws) std::printf("  Generated coordinates : %u fixed draws\n", r.fixedTexGenDraws);
    for (const auto& x : r.texGenNotes) std::printf("  [texgen]        %s\n", x.c_str());
    // The native passes the capture holds (a keyframe of the switch), run by the executor.
    if (r.nativePasses || r.nativePassesRefused)
        std::printf("  Native passes : %u read, %u run, %u refused\n", r.nativePasses, r.nativePassesRun,
                    r.nativePassesRefused);
    for (const auto& x : r.nativePassNotes) std::printf("  [native]        %s\n", x.c_str());
    return 0;
}
