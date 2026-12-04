// What the NVIDIA driver says of the GPU right now, through NVML (nvml.dll, beside the driver): its graphics clock
// and its PCIe link (the CPU writes the texels into the GPU's memory through the bus, and the
// rate follows the link's generation). NVML is loaded once, by the first call, on any thread; without it
// (no NVIDIA driver) every reading says it is not known.
//
// The device is NVML's first (index 0), as the clock took it: on a machine with two NVIDIA GPUs it may not
// be the one Vulkan chose (inferred, not observed: no such machine was tried).

#pragma once

#include <cstdint>
#include <string>

namespace wxl::vulkan::render::telemetry
{
    /// The link and the performance state at one moment.
    struct PcieLink
    {
        bool     known  = false;  ///< NVML answered the generation
        uint32_t gen    = 0;      ///< the link's current generation (1: 2.5 GT/s ... 4: 16 GT/s)
        uint32_t width  = 0;      ///< its current lanes
        int32_t  pstate = -1;     ///< the performance state (0 the fastest ... 15), -1 when not known
        double   readUs = 0;      ///< what the readings cost (the NVML calls)
    };

    /// The GPU's graphics clock in MHz, 0 when not known.
    uint32_t GraphicsClockMhz();

    /// The link's generation, width and the performance state now.
    PcieLink CurrentLink();

    /// Once: the link's maximum generation and width (the GPU's and the system's), and the link now; empty without NVML.
    std::string DescribeLink();

    /// "gen 1 x16 P8" (or "not known").
    std::string FormatLink(const PcieLink& link);
}
