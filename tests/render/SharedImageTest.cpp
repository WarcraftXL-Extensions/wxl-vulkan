// The shared image, host side, tested out of the game by a small x86 consumer that stands in for Wow.exe
// (wxl_docs: host/vulkan-design/presentation.md): it starts the host's producer (wxl-vulkan-render-producer, x64),
// and reads the frames the producer draws into D3D11 textures shared by NT handle, made by this x86 on the GPU the host chose (by LUID), with a
// keyed mutex (and the variant without).
// Every frame's colour encodes its number; every frame is checked. The producer runs under the validation layer and
// fails on any message. Each case runs on GPU 0 and GPU 1 when they meet the floor. Nothing opens a window.
// A GPU the 32-bit DXGI does not list (wine's lists fewer adapters than Vulkan), or whose D3D11 does not implement NT
// shared handles (wine's 32-bit one), is skipped, and so is every GPU when Vulkan has none that meets the floor; with
// none left the test exits 77, which ctest reports as skipped.
//
//   wxl-vulkan-render-shared-x86 --producer <wxl-vulkan-render-producer.exe>

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "SharedTestLayout.hpp"

#include <windows.h>

#include <d3d11_1.h>
#include <dxgi1_2.h>

#include <cstdio>
#include <cstring>
#include <string>

using namespace wxl::vulkan::render::test;

namespace {
    std::wstring g_producer;
    uint32_t g_ran = 0;      ///< GPUs a case ran on, over every case
    uint32_t g_unlisted = 0; ///< GPUs skipped: DXGI does not list them or cannot share with them, or Vulkan has none
    constexpr uint32_t kWidth = 1920;
    constexpr uint32_t kHeight = 1080;
    constexpr uint32_t kFrames = 120;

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

    template <class T>
    void Release(T*& p) {
        if (p) {
            p->Release();
            p = nullptr;
        }
    }

    struct Outcome {
        bool skipped = false;
        bool unlisted = false; ///< skipped: no adapter with the host's LUID, no NT shared handles, or no Vulkan GPU
        std::string why;
        uint32_t checked = 0;
        uint32_t wrong = 0;
        DWORD exitCode = 1;
        uint32_t validation = 0;
        uint32_t drawn = 0;
        std::string adapter;
        double readUs = 0; ///< this side: the wait for the GPU (AcquireSync) and the read of a frame, summed
    };

    Outcome Run(SharedTestMode mode, int adapter) {
        Outcome out;
        static int s_case = 0;
        char name[128];
        std::snprintf(name, sizeof(name), "Local\\wxl-host-render-shared-test-%lu-%d", GetCurrentProcessId(), ++s_case);
        const uint64_t bytes = sizeof(SharedTest);
        HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, static_cast<DWORD>(bytes >> 32), static_cast<DWORD>(bytes), name);
        auto* s = map ? static_cast<SharedTest*>(MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, 0)) : nullptr;
        REQUIRE(s);
        std::memset(s, 0, sizeof(*s));
        s->magic = kSharedTestMagic;
        s->mode = mode;
        s->width = kWidth;
        s->height = kHeight;
        s->frames = kFrames;
        HANDLE ready = CreateEventA(nullptr, FALSE, FALSE, (std::string(name) + "-ready").c_str());
        HANDLE freed = CreateEventA(nullptr, FALSE, FALSE, (std::string(name) + "-free").c_str());

        // The producer, in a job that kills it with us (as the terminal does with the engine).
        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit = {};
        limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
        std::wstring command = L"\"" + g_producer + L"\" --section " + std::wstring(name, name + std::strlen(name)) + L" --adapter " + std::to_wstring(adapter);
        STARTUPINFOW startup = { sizeof(startup) };
        PROCESS_INFORMATION process = {};
        REQUIRE(CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED, nullptr, nullptr, &startup, &process));
        AssignProcessToJobObject(job, process.hProcess);
        ResumeThread(process.hThread);

        auto alive = [&] { return WaitForSingleObject(process.hProcess, 0) == WAIT_TIMEOUT; };
        auto finish = [&] {
            s->quit = 1;
            SetEvent(freed);
            WaitForSingleObject(process.hProcess, 30000);
            GetExitCodeProcess(process.hProcess, &out.exitCode);
            out.validation = s->validationMessages;
            out.drawn = s->drawn;
            out.adapter = s->adapter;
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            CloseHandle(job);
            CloseHandle(ready);
            CloseHandle(freed);
            UnmapViewOfFile(s);
            CloseHandle(map);
        };

        const double start = NowUs();

        while (!s->luidReady && s->producerReady != 2 && alive() && NowUs() - start < 60e6) {
            Sleep(1);
        }

        if (!s->luidReady) {
            WaitForSingleObject(process.hProcess, 30000);
            DWORD code = 0;
            GetExitCodeProcess(process.hProcess, &code);
            out.skipped = code == 7 || code == 8;
            out.unlisted = code == 8;
            out.why = s->error;
            finish();
            return out;
        }

        // The x86's D3D11 device, on the GPU the host chose.
        ID3D11Device1* device = nullptr;
        ID3D11DeviceContext* context = nullptr;
        ID3D11Texture2D* textures[2] = {};
        IDXGIKeyedMutex* mutexes[2] = {};
        ID3D11Texture2D* probe = nullptr;
        {
            IDXGIFactory1* factory = nullptr;
            REQUIRE(SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))));
            IDXGIAdapter1* chosen = nullptr;

            for (UINT i = 0;; i++) {
                IDXGIAdapter1* a = nullptr;

                if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) {
                    break;
                }

                DXGI_ADAPTER_DESC1 desc = {};
                a->GetDesc1(&desc);

                if (desc.AdapterLuid.LowPart == s->luidLow && desc.AdapterLuid.HighPart == s->luidHigh && !chosen) {
                    chosen = a;
                } else {
                    a->Release();
                }
            }

            if (!chosen) {
                factory->Release();
                TerminateProcess(process.hProcess, 0);
                finish();
                out.skipped = true;
                out.unlisted = true;
                out.why = "DXGI lists no adapter with the host's LUID";
                return out;
            }
            ID3D11Device* base = nullptr;
            REQUIRE(SUCCEEDED(D3D11CreateDevice(chosen, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &base, nullptr, &context)));
            base->QueryInterface(__uuidof(ID3D11Device1), reinterpret_cast<void**>(&device));
            base->Release();
            chosen->Release();
            factory->Release();

            for (int i = 0; i < 2; i++) {
                D3D11_TEXTURE2D_DESC td = {};
                td.Width = kWidth;
                td.Height = kHeight;
                td.MipLevels = 1;
                td.ArraySize = 1;
                td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
                td.SampleDesc.Count = 1;
                td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
                td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
                               (mode == kKeyedMutex ? D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX : D3D11_RESOURCE_MISC_SHARED);
                REQUIRE(SUCCEEDED(device->CreateTexture2D(&td, nullptr, &textures[i])));

                if (mode == kKeyedMutex) {
                    textures[i]->QueryInterface(__uuidof(IDXGIKeyedMutex), reinterpret_cast<void**>(&mutexes[i]));
                }

                IDXGIResource1* resource = nullptr;
                textures[i]->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&resource));
                HANDLE nt = nullptr;
                const HRESULT shared = resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt);
                resource->Release();

                // A D3D11 without NT shared handles (wine's 32-bit one): this GPU is skipped, as an unlisted one.
                if (shared == E_NOTIMPL) {
                    for (int j = 0; j < 2; j++) {
                        Release(mutexes[j]);
                        Release(textures[j]);
                    }
                    Release(context);
                    Release(device);
                    TerminateProcess(process.hProcess, 0);
                    finish();
                    out.skipped = true;
                    out.unlisted = true;
                    out.why = "this D3D11 does not implement NT shared handles";
                    return out;
                }

                REQUIRE(SUCCEEDED(shared));
                HANDLE there = nullptr;
                REQUIRE(DuplicateHandle(GetCurrentProcess(), nt, process.hProcess, &there, 0, FALSE, DUPLICATE_SAME_ACCESS));
                CloseHandle(nt);
                s->handle[i] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(there));
            }

            D3D11_TEXTURE2D_DESC pd = {};
            pd.Width = 4;
            pd.Height = 4;
            pd.MipLevels = 1;
            pd.ArraySize = 1;
            pd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
            pd.SampleDesc.Count = 1;
            pd.Usage = D3D11_USAGE_STAGING;
            pd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            REQUIRE(SUCCEEDED(device->CreateTexture2D(&pd, nullptr, &probe)));
            InterlockedExchange(reinterpret_cast<volatile LONG*>(&s->handlesReady), 1);
        }

        while (s->producerReady == 0 && alive() && NowUs() - start < 60e6) {
            Sleep(1);
        }

        if (s->producerReady != 1) {
            out.why = s->error;
            for (int i = 0; i < 2; i++) {
                Release(mutexes[i]);
                Release(textures[i]);
            }
            Release(probe);
            Release(context);
            Release(device);
            finish();
            return out;
        }

        s->freeMask = 3;
        InterlockedExchange(reinterpret_cast<volatile LONG*>(&s->consumerReady), 1);
        SetEvent(freed);

        for (int32_t expected = 1; expected <= static_cast<int32_t>(kFrames) && alive(); expected++) {
            int i = -1;
            const double wait0 = NowUs();

            while (i < 0 && alive() && NowUs() - wait0 < 10e6) {
                for (int b = 0; b < 2; b++) {
                    if (s->frameIn[b] == expected && !(s->freeMask & (1 << b))) {
                        i = b;
                    }
                }

                if (i < 0) {
                    WaitForSingleObject(ready, 2);
                }
            }

            if (i < 0) {
                break;
            }

            const double r0 = NowUs();
            uint32_t pixel = 0;

            {
                if (mutexes[i]) {
                    REQUIRE(SUCCEEDED(mutexes[i]->AcquireSync(1, 10000))); // the host's GPU work released key 1
                }

                const D3D11_BOX box = { kWidth / 2, kHeight / 2, 0, kWidth / 2 + 4, kHeight / 2 + 4, 1 };
                context->CopySubresourceRegion(probe, 0, 0, 0, 0, textures[i], 0, &box);

                if (mutexes[i]) {
                    mutexes[i]->ReleaseSync(0);
                }

                D3D11_MAPPED_SUBRESOURCE mapped = {};
                REQUIRE(SUCCEEDED(context->Map(probe, 0, D3D11_MAP_READ, 0, &mapped)));
                std::memcpy(&pixel, mapped.pData, 4);
                context->Unmap(probe, 0);
            }

            out.readUs += NowUs() - r0;
            out.checked++;

            if (pixel != FramePixel(expected)) {
                if (++out.wrong <= 5) {
                    std::printf("consumer: frame %d reads 0x%08x, expected 0x%08x\n", expected, pixel, FramePixel(expected));
                }
            }

            InterlockedOr(reinterpret_cast<volatile LONG*>(&s->freeMask), 1 << i);
            SetEvent(freed);
        }

        const double renderUs = s->renderUs, waitUs = s->waitUs;
        finish();

        for (int i = 0; i < 2; i++) {
            Release(mutexes[i]);
            Release(textures[i]);
        }

        Release(probe);
        Release(context);
        Release(device);
        std::printf("shared image mode %u on %s: %u frames checked, %u wrong; host per frame: record+submit %.0f us, wait for its GPU %.0f us; "
                    "x86 per frame (wait + read) %.0f us\n",
                    mode, out.adapter.c_str(), out.checked, out.wrong, renderUs / kFrames, waitUs / kFrames,
                    out.checked ? out.readUs / out.checked : 0.0);
        return out;
    }

    void Case(SharedTestMode mode) {
        uint32_t ran = 0;

        for (int adapter = 0; adapter < 2; adapter++) {
            CAPTURE(adapter);
            const Outcome o = Run(mode, adapter);

            if (o.skipped) {
                MESSAGE("GPU " << adapter << " skipped: " << o.why);
                g_unlisted += o.unlisted;
                continue;
            }

            INFO("GPU ", o.adapter, ": ", o.why);
            CHECK(o.exitCode == 0);
            CHECK(o.validation == 0);
            CHECK(o.checked == kFrames);
            CHECK(o.drawn == kFrames);
            CHECK(o.wrong == 0);

            ran++;
        }

        g_ran += ran;

        if (ran == 0 && g_unlisted > 0) {
            MESSAGE("no GPU this DXGI lists: skipped");
            return;
        }

        CHECK(ran > 0);
    }
}

TEST_CASE("after the switch: D3D11 textures by NT handle, keyed mutex") {
    Case(kKeyedMutex);
}

TEST_CASE("the variant without keyed mutex: the host waits for its fence, then publishes") {
    Case(kPlainNt);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    doctest::Context context;

    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], "--producer") == 0) {
            const char* path = argv[i + 1];
            g_producer.assign(path, path + std::strlen(path));
        }
    }

    if (g_producer.empty() || GetFileAttributesW(g_producer.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::printf("wxl-host-render-shared: no producer (--producer <wxl-vulkan-render-producer.exe>, built by the x64 tree): skipped\n");
        return 0;
    }

    context.applyCommandLine(argc, argv);
    const int result = context.run();
    return result == 0 && g_ran == 0 && g_unlisted > 0 ? 77 : result;
}
