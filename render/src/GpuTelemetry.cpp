// The GPU's clock and PCIe link through NVML (GpuTelemetry.hpp).

#include "wxl/vulkan/render/GpuTelemetry.hpp"

#include <windows.h>

#include <chrono>
#include <format>

namespace wxl::vulkan::render::telemetry
{
    namespace
    {
        // NVML's entry points (nvml.h; every one returns nvmlReturn_t, 0 = NVML_SUCCESS).
        using InitFn     = int(__cdecl*)();
        using HandleFn   = int(__cdecl*)(unsigned int, void**);
        using ClockFn    = int(__cdecl*)(void*, int, unsigned int*);
        using UintFn     = int(__cdecl*)(void*, unsigned int*);
        using PstateFn   = int(__cdecl*)(void*, int*);
        using NameFn     = int(__cdecl*)(void*, char*, unsigned int);

        struct Nvml
        {
            void*    device = nullptr;
            ClockFn  clock  = nullptr;
            UintFn   curGen = nullptr, curWidth = nullptr, maxGen = nullptr, gpuMaxGen = nullptr, maxWidth = nullptr;
            PstateFn pstate = nullptr;
            NameFn   name   = nullptr;

            Nvml()
            {
                HMODULE dll = LoadLibraryW(L"nvml.dll");
                if (!dll) return;
                const auto init   = reinterpret_cast<InitFn>(GetProcAddress(dll, "nvmlInit_v2"));
                const auto handle = reinterpret_cast<HandleFn>(GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2"));
                clock     = reinterpret_cast<ClockFn>(GetProcAddress(dll, "nvmlDeviceGetClockInfo"));
                curGen    = reinterpret_cast<UintFn>(GetProcAddress(dll, "nvmlDeviceGetCurrPcieLinkGeneration"));
                curWidth  = reinterpret_cast<UintFn>(GetProcAddress(dll, "nvmlDeviceGetCurrPcieLinkWidth"));
                maxGen    = reinterpret_cast<UintFn>(GetProcAddress(dll, "nvmlDeviceGetMaxPcieLinkGeneration"));
                gpuMaxGen = reinterpret_cast<UintFn>(GetProcAddress(dll, "nvmlDeviceGetGpuMaxPcieLinkGeneration"));
                maxWidth  = reinterpret_cast<UintFn>(GetProcAddress(dll, "nvmlDeviceGetMaxPcieLinkWidth"));
                pstate    = reinterpret_cast<PstateFn>(GetProcAddress(dll, "nvmlDeviceGetPerformanceState"));
                name      = reinterpret_cast<NameFn>(GetProcAddress(dll, "nvmlDeviceGetName"));
                if (!init || !handle || init() != 0 || handle(0, &device) != 0) device = nullptr;
            }
        };

        // Made by the first call, on whichever thread (a function's static is made once).
        const Nvml& Get()
        {
            static const Nvml nvml;
            return nvml;
        }

        uint32_t ReadUint(UintFn fn, void* device)
        {
            unsigned int v = 0;
            return fn && fn(device, &v) == 0 ? v : 0;
        }
    }

    uint32_t GraphicsClockMhz()
    {
        const Nvml&  n   = Get();
        unsigned int mhz = 0;
        if (!n.device || !n.clock || n.clock(n.device, 0 /* NVML_CLOCK_GRAPHICS */, &mhz) != 0) return 0;
        return mhz;
    }

    PcieLink CurrentLink()
    {
        PcieLink    link;
        const Nvml& n = Get();
        if (!n.device) return link;
        const auto start = std::chrono::steady_clock::now();
        link.gen         = ReadUint(n.curGen, n.device);
        link.width       = ReadUint(n.curWidth, n.device);
        int state        = 32;  // NVML_PSTATE_UNKNOWN
        if (n.pstate && n.pstate(n.device, &state) == 0 && state >= 0 && state <= 15) link.pstate = state;
        link.known  = link.gen != 0;
        link.readUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        return link;
    }

    std::string DescribeLink()
    {
        const Nvml& n = Get();
        if (!n.device) return {};
        char gpu[96] = "?";
        if (!n.name || n.name(n.device, gpu, sizeof(gpu)) != 0) gpu[0] = '?', gpu[1] = 0;
        const PcieLink now = CurrentLink();
        return std::format("{}: PCIe generation max {} (the GPU's own {}), width max x{}; now {} (read in {:.0f} us)", gpu,
                           ReadUint(n.maxGen, n.device), ReadUint(n.gpuMaxGen, n.device), ReadUint(n.maxWidth, n.device),
                           FormatLink(now), now.readUs);
    }

    std::string FormatLink(const PcieLink& link)
    {
        if (!link.known) return "not known";
        if (link.pstate < 0) return std::format("gen {} x{}", link.gen, link.width);
        return std::format("gen {} x{} P{}", link.gen, link.width, link.pstate);
    }
}
