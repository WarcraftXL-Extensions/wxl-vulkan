// wxl-vulkan-render-producer: the host's side of the shared-image test, started by the x86 test
// (SharedImageTest.cpp), which stands in for Wow.exe. It chooses its GPU by the rule of GpuChoice.hpp, says which in
// the section (the x86 makes its D3D11 textures on that GPU, by LUID), then draws frames off screen with the core
// (frames in flight, bindless set, pipeline, dynamic rendering) into the shared images of SharedImage.hpp,
// under the validation layer.
//
//   wxl-vulkan-render-producer --section <name> [--adapter <index|vvvv:dddd>] [--exe <path>] [--no-validation]
//
// Exit: 0 every frame drawn without a validation message; 1 a failure or a message; 2 bad arguments; 7 the adapter
// named does not exist or does not meet the floor; 8 no GPU meets the floor (or Vulkan has no driver).

#include "GpuRig.hpp"
#include "SharedTestLayout.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/SharedImage.hpp"

#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace wxl::vulkan::render;
using test::SharedTest;

namespace {
    SharedTest* g_shared = nullptr;

    int Fail(int code, const std::string& what) {
        std::printf("producer: FAILED: %s\n", what.c_str());

        if (g_shared) {
            strncpy_s(g_shared->error, what.c_str(), _TRUNCATE);
            InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_shared->producerReady), 2);
        }

        return code;
    }

    double NowUs() {
        static const double frequency = [] {
            LARGE_INTEGER f;
            QueryPerformanceFrequency(&f);
            return static_cast<double>(f.QuadPart);
        }();
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        return static_cast<double>(now.QuadPart) * 1e6 / frequency;
    }

    const char* Arg(int argc, char** argv, const char* name) {
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], name) == 0) {
                return argv[i + 1];
            }
        }

        return nullptr;
    }

    bool Flag(int argc, char** argv, const char* name) {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], name) == 0) {
                return true;
            }
        }

        return false;
    }

    std::wstring Wide(const char* text) {
        if (!text) {
            return {};
        }

        const int chars = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
        std::wstring out(static_cast<size_t>(chars > 0 ? chars - 1 : 0), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, text, -1, out.data(), chars);
        return out;
    }

    template <class T>
    bool WaitFor(volatile T& value, double seconds) {
        const double start = NowUs();

        while (!value && NowUs() - start < seconds * 1e6 && !g_shared->quit) {
            Sleep(1);
        }

        return value != 0;
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* section = Arg(argc, argv, "--section");

    if (!section) {
        std::printf("usage: wxl-vulkan-render-producer --section <name> [--adapter <index|vvvv:dddd>] [--exe <path>] [--no-validation]\n");
        return 2;
    }

    HANDLE map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, section);
    g_shared = map ? static_cast<SharedTest*>(MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, 0)) : nullptr;

    if (!g_shared || g_shared->magic != test::kSharedTestMagic) {
        g_shared = nullptr;
        return Fail(1, std::string("no test section ") + section);
    }

    HANDLE ready = OpenEventA(EVENT_ALL_ACCESS, FALSE, (std::string(section) + "-ready").c_str());
    HANDLE freed = OpenEventA(EVENT_ALL_ACCESS, FALSE, (std::string(section) + "-free").c_str());
    const uint32_t mode = g_shared->mode;
    const uint32_t width = g_shared->width;
    const uint32_t height = g_shared->height;

    test::Counters counters;
    const Logger log(test::Print, &counters);
    ProbeOptions options;
    options.validation = !Flag(argc, argv, "--no-validation");

    if (const char* adapter = Arg(argc, argv, "--adapter")) {
        options.adapter = adapter;
    }

    options.exePath = Wide(Arg(argc, argv, "--exe"));
    auto contextResult = Context::Create(options, log);

    if (!contextResult) {
        const bool noGpu = contextResult.Failure().code == VK_ERROR_FEATURE_NOT_PRESENT;
        return Fail(noGpu ? 8 : 1, contextResult.Failure().what);
    }

    Context& context = *contextResult.Value();
    std::printf("producer: host: %s\n", context.Start().line.c_str());

    if (options.validation && !context.Instance().Validation()) {
        contextResult = Error {};
        return Fail(1, "the validation layer (VK_LAYER_KHRONOS_validation, 64-bit) is not installed");
    }

    if (!options.adapter.empty() && std::strcmp(context.Start().choice.rule, "setting") != 0) {
        Fail(7, "the adapter " + options.adapter + " does not exist or does not meet the floor");
        contextResult = Error {};
        return 7;
    }

    rhi::Device& device = context.Device();
    const VolkDeviceTable& vk = device.Vk();
    const rhi::AdapterInfo& adapter = device.Adapter();
    g_shared->luidLow = static_cast<uint32_t>(adapter.luid);
    g_shared->luidHigh = static_cast<int32_t>(adapter.luid >> 32);
    g_shared->keyedMutex = device.Enabled().win32KeyedMutex ? 1 : 0;
    strncpy_s(g_shared->adapter, adapter.name.c_str(), _TRUNCATE);
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_shared->luidReady), 1);

    if (mode == test::kKeyedMutex && !device.Enabled().win32KeyedMutex) {
        contextResult = Error {};
        return Fail(1, adapter.name + " has no VK_KHR_win32_keyed_mutex");
    }

    auto framesResult = core::Frames::Create(device, context.Allocator(), context.Graphics(), core::FramesDesc());
    auto bindlessResult = core::Bindless::Create(device, core::BindlessDesc());

    if (!framesResult || !bindlessResult) {
        return Fail(1, "frames or bindless set");
    }

    core::Frames& frames = *framesResult.Value();
    core::Bindless& bindless = *bindlessResult.Value();
    auto pipelinesResult = core::Pipelines::Create(device, bindless, core::PipelinesDesc());

    if (!pipelinesResult) {
        return Fail(1, pipelinesResult.Failure().what);
    }

    core::Pipelines& pipelines = *pipelinesResult.Value();
    std::unique_ptr<SharedImage> images[2];

    {
        if (!WaitFor(g_shared->handlesReady, 20.0)) {
            return Fail(1, "the x86 gave no handles");
        }

        for (int i = 0; i < 2; i++) {
            SharedImageDesc desc;
            desc.ntHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(g_shared->handle[i]));
            desc.width = width;
            desc.height = height;
            desc.keyedMutex = mode == test::kKeyedMutex;
            auto imported = SharedImage::Import(device, desc);
            CloseHandle(desc.ntHandle); // NT handles stay the importer's to close (Vulkan 1.3, 11.2.10)

            if (!imported) {
                return Fail(1, imported.Failure().what);
            }

            images[i] = std::move(imported.Value());
        }
    }

    std::printf("producer: mode %u, %ux%u on %s: %s\n", mode, width, height, adapter.name.c_str(),
                mode == test::kKeyedMutex ? "D3D11 textures by NT handle, keyed mutex" : "D3D11 textures by NT handle, no keyed mutex");
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_shared->producerReady), 1);

    if (!WaitFor(g_shared->consumerReady, 20.0)) {
        return Fail(1, "the x86 never started reading");
    }

    int32_t k = 0;
    bool failed = false;

    while (!g_shared->quit && k < static_cast<int32_t>(g_shared->frames)) {
        int i = -1;

        while (!g_shared->quit) {
            const int32_t free = g_shared->freeMask;
            i = (free & 1) ? 0 : (free & 2) ? 1 : -1;

            if (i >= 0) {
                break;
            }

            WaitForSingleObject(freed, 2);
        }

        if (i < 0) {
            break;
        }

        InterlockedAnd(reinterpret_cast<volatile LONG*>(&g_shared->freeMask), ~(1 << i));
        ++k;
        const double r0 = NowUs();
        core::FrameSlot* slot = frames.Begin();

        if (!slot) {
            failed = true;
            break;
        }

        const VkImageView view = images[i]->View();

        images[i]->Acquire(slot->commands, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        const float tint[4] = { static_cast<float>(k & 0xFF) / 255.0f, static_cast<float>((k >> 8) & 0xFF) / 255.0f, 128.0f / 255.0f, 1.0f };

        if (!test::DrawFull(vk, *slot, pipelines, bindless, view, VK_FORMAT_B8G8R8A8_UNORM, width, height, core::kNoSlot, 0, tint)) {
            failed = true;
        }

        images[i]->Release(slot->commands, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        const uint64_t value = frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE, images[i]->SubmitChain());

        const double r1 = NowUs();
        g_shared->renderUs += r1 - r0;

        if (!value) {
            failed = true;
            break;
        }

        // With the keyed mutex the x86's read waits on the GPU for key 1: publish at once. Otherwise the host waits
        // for its own GPU work first (wxl_docs: host/vulkan-design/presentation.md#the-x86-display-device-after-the-switch).
        if (mode != test::kKeyedMutex) {
            if (!context.Graphics().Wait(value)) {
                failed = true;
                break;
            }

            const double r2 = NowUs();
            g_shared->waitUs += r2 - r1;
        }

        InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_shared->frameIn[i]), k);
        SetEvent(ready);
    }

    frames.WaitIdle();

    for (int i = 0; i < 2; i++) {
        images[i].reset();
    }

    pipelinesResult = Error {};
    framesResult = Error {};
    bindlessResult = Error {};
    const uint32_t messages = context.Instance().ValidationMessages();
    contextResult = Error {};
    g_shared->validationMessages = messages + counters.errors;
    g_shared->drawn = static_cast<uint32_t>(k);
    std::printf("producer: %d frames drawn, %u validation messages, %u errors, %u warnings%s\n", k, messages, counters.errors, counters.warnings,
                failed ? ", FAILED" : "");
    return failed || messages || counters.errors ? 1 : 0;
}
