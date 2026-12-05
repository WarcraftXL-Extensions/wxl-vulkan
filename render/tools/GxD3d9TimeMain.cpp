// Tool wxl-vulkan-gx-d3d9-time: replays the programmable draws of a .gxcap capture on Direct3D 9 itself, with the
// capture's own D3D9 programs, textures, buffers, registers and states, on the same GPU, and times them with D3D9
// timestamp queries. It is the reference the Vulkan replay (wxl-vulkan-gx-replay --repeat --draw-timings) is weighed against:
// the same work, the GPU cost D3D9 gives it.
//
// What it does not replay (cost-neutral for what it measures; inferred, not confirmed against the client, for the last
// two): the fixed-function draws (skipped and counted), copies and stretches, the depth bias. The image is not
// compared; it is written for a look.
//
//   wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]

#include "GxD3d9Time.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace wxl::vulkan::tools::d3d9time;

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repeat" && i + 1 < argc) opt.repeat = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--draw-timings" && i + 1 < argc) opt.drawTimings = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--out" && i + 1 < argc) opt.out = argv[++i];
        else if (a == "--adapter" && i + 1 < argc) opt.adapter = std::atoi(argv[++i]);
        else if (a == "--preload" && i + 1 < argc) opt.preload = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (opt.capture.empty() && a[0] != '-') opt.capture = a;
        else {
            std::printf("usage: wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]\n");
            return 2;
        }
    }
    if (opt.capture.empty()) {
        std::printf("usage: wxl-vulkan-gx-d3d9-time <capture.gxcap> [--repeat N] [--draw-timings N] [--out d3d9.png] [--adapter i]\n");
        return 2;
    }
    FILE* f = std::fopen(opt.capture.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "wxl-vulkan-gx-d3d9-time: cannot open %s\n", opt.capture.c_str());
        return 1;
    }
    std::vector<uint8_t> bytes;
    std::fseek(f, 0, SEEK_END);
    bytes.resize(static_cast<size_t>(_ftelli64(f)));
    std::fseek(f, 0, SEEK_SET);
    const size_t got = std::fread(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (got != bytes.size()) return 1;
    D3d9Replay replay(opt);
    if (!replay.Run(bytes)) {
        std::fprintf(stderr, "wxl-vulkan-gx-d3d9-time: FAILED: %s\n", replay.m_error.c_str());
        return 1;
    }
    return 0;
}
