// Which GPU the host renders on (wxl_docs: host/vulkan-design/hardware.md#gpu-choice).
//
// The image the host draws is shared with Wow.exe's display device, and sharing needs one GPU for both
// (measured: E_INVALIDARG across NVIDIA and AMD GPUs, wxl_docs: host/vulkan-design/presentation.md#the-numbers).
// Windows keeps a GPU preference per exe path, so the one set for Wow.exe does not apply to the host's own exe.
// The rule, in order:
//   1. the setting (Render.Adapter): an adapter index, or a vendor:device pair in hex ("10de:2504");
//   2. Windows' preference for Wow.exe, read (never written) from
//      HKCU\Software\Microsoft\DirectX\UserGpuPreferences, value named by the exe's full path:
//      "SpecificAdapter=VVVV&DDDD&SSSSSSSS[&RR];GpuPreference=1073741824;" names one adapter (vendor, device,
//      subsystem, revision: matched to a DXGI adapter, whose LUID is the Vulkan adapter's); GpuPreference=1 is
//      "power saving" and 2 "high performance", answered by DXGI (IDXGIFactory6::EnumAdapterByGpuPreference);
//      0 or no value: no preference;
//   3. the discrete adapter with the most device memory, else the integrated one (rhi::ChooseAdapter).
// Values of the registry: read from a real Windows machine (for example
// "SpecificAdapter=10DE&2504&397D1462;GpuPreference=1073741824;"). Inferred, not seen on that machine: the meaning
// of 1 and 2 (what Windows' graphics settings page writes for "power saving" and "high performance", the same
// numbers as DXGI_GPU_PREFERENCE), and that a fourth "&RR" field (revision) may follow the subsystem.

#ifndef WXL_VULKAN_RENDER_GPU_CHOICE_HPP
#define WXL_VULKAN_RENDER_GPU_CHOICE_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include "wxl/vulkan/render/rhi/Adapter.hpp"

namespace wxl::vulkan::render {

    /// Windows' graphics preference for one exe.
    struct WindowsGpuPreference {
        bool found = false;          ///< a value exists for the exe
        std::string raw;             ///< the value as written ("SpecificAdapter=…;GpuPreference=…;")
        uint32_t gpuPreference = 0;  ///< 0 none, 1 power saving, 2 high performance, 0x40000000 the specific adapter
        bool specific = false;       ///< SpecificAdapter present and parsed
        uint32_t vendor = 0;
        uint32_t device = 0;
        uint32_t subsystem = 0;
        uint32_t revision = 0;
        bool hasSubsystem = false;
        bool hasRevision = false;
    };

    /// Parses a value of UserGpuPreferences (no registry access).
    WindowsGpuPreference ParseGpuPreference(std::string_view raw);

    /// Reads, without writing anything, the preference Windows keeps for @p exePath (case-insensitive name).
    WindowsGpuPreference ReadGpuPreference(const std::wstring& exePath);

    /// One adapter as DXGI lists it.
    struct DxgiAdapter {
        std::string name;
        uint32_t vendor = 0;
        uint32_t device = 0;
        uint32_t subsystem = 0;
        uint32_t revision = 0;
        uint64_t luid = 0;
        bool software = false;
    };

    /// What DXGI says of the machine: its adapters and the LUID it hands out first for each preference.
    struct DxgiView {
        bool available = false;
        std::vector<DxgiAdapter> adapters;
        uint64_t minimumPowerLuid = 0;    ///< EnumAdapterByGpuPreference(MINIMUM_POWER), 0 when unknown
        uint64_t highPerformanceLuid = 0; ///< EnumAdapterByGpuPreference(HIGH_PERFORMANCE), 0 when unknown
    };

    /// Loads dxgi.dll for the call (the engine does not import it) and lists its adapters.
    DxgiView ReadDxgi();

    struct GpuChoiceInput {
        std::string setting;                ///< Render.Adapter; empty: not set
        std::wstring exePath;               ///< Wow.exe, whose preference is read
        WindowsGpuPreference preference;
        DxgiView dxgi;
    };

    struct GpuChoice {
        uint32_t adapter = rhi::kNoAdapter; ///< index into the adapter list, kNoAdapter when none meets the floor
        const char* rule = "none";          ///< "setting", "windows" or "auto"
        std::string why;                    ///< for the log
    };

    /// The rule above, on adapters already checked against the floor. Pure: the tests run it on made-up machines.
    GpuChoice ChooseGpu(const std::vector<rhi::AdapterInfo>& adapters, const GpuChoiceInput& input);

} // namespace wxl::vulkan::render

#endif
