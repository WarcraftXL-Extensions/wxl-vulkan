// The GPU choice and the floor's message, on made-up machines: no Vulkan, no registry, no DXGI.
// The registry value of the first case is one Windows keeps for Wow.exe on a desktop with an iGPU and a discrete GPU.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/GpuChoice.hpp"
#include "wxl/vulkan/render/Probe.hpp"

#include <cstring>

using namespace wxl::vulkan::render;

namespace {
    rhi::AdapterInfo Gpu(uint32_t index, const char* name, VkPhysicalDeviceType type, uint32_t vendor, uint32_t device, uint64_t luid,
                         uint64_t localMib, bool floor = true) {
        rhi::AdapterInfo a;
        a.index = index;
        a.name = name;
        a.type = type;
        a.vendorId = vendor;
        a.deviceId = device;
        a.luid = luid;
        a.deviceLocalBytes = localMib << 20;
        a.apiVersion = VK_API_VERSION_1_3;
        a.floorMet = floor;

        if (!floor) {
            a.missing = { "shaderInt64", "VK_KHR_external_memory_win32" };
        }

        return a;
    }

    /// A desktop with an AMD iGPU (it drives the screen) and an RTX 3060.
    std::vector<rhi::AdapterInfo> Desktop() {
        return { Gpu(0, "AMD Radeon(TM) Graphics", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 0x1002, 0x13c0, 0x128a8, 512),
                 Gpu(1, "NVIDIA GeForce RTX 3060", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 0x10de, 0x2504, 0x6d084808, 12113) };
    }

    DxgiView DesktopDxgi() {
        DxgiView view;
        view.available = true;
        view.adapters = { { "AMD Radeon(TM) Graphics", 0x1002, 0x13c0, 0x88771043, 0xc1, 0x128a8, false },
                          { "NVIDIA GeForce RTX 3060", 0x10de, 0x2504, 0x397d1462, 0xa1, 0x6d084808, false },
                          { "Microsoft Basic Render Driver", 0x1414, 0x8c, 0, 0, 0x13f14, true } };
        view.minimumPowerLuid = 0x128a8;
        view.highPerformanceLuid = 0x6d084808;
        return view;
    }
}

TEST_CASE("the value Windows keeps for Wow.exe is read") {
    const WindowsGpuPreference p = ParseGpuPreference("SpecificAdapter=10DE&2504&397D1462;GpuPreference=1073741824;");
    CHECK(p.found);
    CHECK(p.specific);
    CHECK(p.vendor == 0x10de);
    CHECK(p.device == 0x2504);
    CHECK(p.hasSubsystem);
    CHECK(p.subsystem == 0x397d1462);
    CHECK_FALSE(p.hasRevision);
    CHECK(p.gpuPreference == 1073741824u);

    const WindowsGpuPreference high = ParseGpuPreference("GpuPreference=2;");
    CHECK_FALSE(high.specific);
    CHECK(high.gpuPreference == 2);

    const WindowsGpuPreference other = ParseGpuPreference("AppStatus=4096;");
    CHECK(other.found);
    CHECK_FALSE(other.specific);
    CHECK(other.gpuPreference == 0);

    const WindowsGpuPreference revision = ParseGpuPreference("SpecificAdapter=1002&13C0&88771043&C1;GpuPreference=1073741824");
    CHECK(revision.hasRevision);
    CHECK(revision.revision == 0xc1);

    CHECK_FALSE(ParseGpuPreference("SpecificAdapter=zz&2504;").specific);
}

TEST_CASE("the rule: the setting, then Windows' preference for Wow.exe, then the discrete GPU") {
    const std::vector<rhi::AdapterInfo> desktop = Desktop();
    GpuChoiceInput input;
    input.exePath = L"X:\\Client\\Wow.exe";
    input.dxgi = DesktopDxgi();

    SUBCASE("a desktop with an iGPU and a discrete GPU: Windows names the RTX 3060") {
        input.preference = ParseGpuPreference("SpecificAdapter=10DE&2504&397D1462;GpuPreference=1073741824;");
        const GpuChoice choice = ChooseGpu(desktop, input);
        CHECK(choice.adapter == 1);
        CHECK(std::strcmp(choice.rule, "windows") == 0);
        CHECK(choice.why.find("SpecificAdapter 10DE&2504&397D1462") != std::string::npos);
    }

    SUBCASE("a preference for the iGPU wins over the discrete GPU") {
        input.preference = ParseGpuPreference("SpecificAdapter=1002&13C0&88771043;GpuPreference=1073741824;");
        CHECK(ChooseGpu(desktop, input).adapter == 0);
    }

    SUBCASE("power saving and high performance go through DXGI") {
        input.preference = ParseGpuPreference("GpuPreference=1;");
        CHECK(ChooseGpu(desktop, input).adapter == 0);
        input.preference = ParseGpuPreference("GpuPreference=2;");
        CHECK(ChooseGpu(desktop, input).adapter == 1);
    }

    SUBCASE("the setting comes first, by index or by vendor:device") {
        input.preference = ParseGpuPreference("SpecificAdapter=10DE&2504&397D1462;GpuPreference=1073741824;");
        input.setting = "0";
        GpuChoice choice = ChooseGpu(desktop, input);
        CHECK(choice.adapter == 0);
        CHECK(std::strcmp(choice.rule, "setting") == 0);
        input.setting = "10de:2504";
        CHECK(ChooseGpu(desktop, input).adapter == 1);
        input.setting = "7";
        choice = ChooseGpu(desktop, input);
        CHECK(choice.adapter == 1); // then Windows' preference
        CHECK(choice.why.find("names no adapter") != std::string::npos);
    }

    SUBCASE("no preference: the discrete GPU with the most memory") {
        input.preference = WindowsGpuPreference();
        const GpuChoice choice = ChooseGpu(desktop, input);
        CHECK(choice.adapter == 1);
        CHECK(std::strcmp(choice.rule, "auto") == 0);
    }

    SUBCASE("a preference for a GPU that is gone, or below the floor, falls to the rule's last step") {
        input.preference = ParseGpuPreference("SpecificAdapter=10DE&2786&12345678;GpuPreference=1073741824;");
        CHECK(ChooseGpu(desktop, input).adapter == 1);
        std::vector<rhi::AdapterInfo> old = desktop;
        old[1].floorMet = false;
        input.preference = ParseGpuPreference("SpecificAdapter=10DE&2504&397D1462;GpuPreference=1073741824;");
        const GpuChoice choice = ChooseGpu(old, input);
        CHECK(choice.adapter == 0);
        CHECK(choice.why.find("does not meet the floor") != std::string::npos);
    }
}

TEST_CASE("a laptop with an integrated GPU, guessed: a Vega 8 alone, or with a discrete GPU") {
    // GUESSED: the GPUs of this laptop are not known (wxl_docs: host/architecture/threading.md); this is what the rule would do.
    GpuChoiceInput input;
    input.exePath = L"X:\\Client\\Wow.exe";
    const std::vector<rhi::AdapterInfo> vega = { Gpu(0, "AMD Radeon(TM) Graphics", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 0x1002, 0x1638, 0x1111, 512) };
    CHECK(ChooseGpu(vega, input).adapter == 0);
    const std::vector<rhi::AdapterInfo> hybrid = { vega[0], Gpu(1, "NVIDIA GeForce RTX 3070 Laptop GPU", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 0x10de,
                                                                0x249d, 0x2222, 8192) };
    CHECK(ChooseGpu(hybrid, input).adapter == 1);
}

TEST_CASE("below the floor, the reason names what each GPU lacks") {
    const std::vector<rhi::AdapterInfo> old = { Gpu(0, "Old GPU", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 0x8086, 0x1234, 1, 256, false) };
    GpuChoiceInput input;
    const GpuChoice choice = ChooseGpu(old, input);
    CHECK(choice.adapter == rhi::kNoAdapter);
    const std::string reason = FloorReason(old);
    CHECK(reason.find("Old GPU") != std::string::npos);
    CHECK(reason.find("shaderInt64") != std::string::npos);
    CHECK(reason.find("VK_KHR_external_memory_win32") != std::string::npos);
    CHECK(FloorReason({}).find("sees no GPU") != std::string::npos);
}
