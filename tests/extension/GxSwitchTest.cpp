// wxl-host-gx-switch-x86: the Vulkan switch from end to end without Wow.exe. The real terminal link
// starts the real engine; the terminal's SwitchDisplay (the extension's own code) asks for the GPU, makes the D3D11
// display device, the shared images and the GXST stream, and starts the engine's session. A reference capture of the
// game (.gxcap, written by Gx.Capture with the client's D3D9) is then written into the stream as the client's frame,
// the engine renders it into a shared image, and the image read back is compared with the capture's own D3D9 shot.
// Checked:
//   - the whole path of the switch (query, start, stream, render, keyed mutex, read back) on real frames;
//   - the parity with the D3D9 shot, printed as wxl-vulkan-gx-replay prints it (the same executor renders both);
//   - a resize (new shared images, the engine keeps its caches) then the frame again at the new size;
//   - a stop and a new start in the same engine (as DeviceSetFormat and /reload do not, but an engine restart may);
//   - a window: the swap chain made on it, a frame shown (Show) and its times.
// The captures come from WXL_HOST_TEST_GXCAP (paths separated by ';') or --capture; without any the test says so and
// passes. Skipped (with a message) when the engine finds no GPU that meets the floor.
//   wxl-host-gx-switch-x86 --engine <wxl-host64.exe> [--capture <frame.gxcap>]... [--out <folder>]
//     [--plugin <wxl-host-vulkan64.dll>] (default: beside the engine)
//     benches: [--settle <ms>] [--repeat <n>] [--again <n>] [--engine-args "<text>"] [--engine-log <file>]
//     [--vulkan-settings "<key=value;key=value>"] (more settings of the Vulkan plugin's load, protocol/VulkanOpcodes.hpp)

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "../HostPortOverLink.hpp"
#include "../SharedImageProbe.hpp"
#include "GxSwitchRig.hpp"
#include "gx/GxCapture.hpp"
#include "gx/switch/SwitchDisplay.hpp"
#include "gx/switch/VulkanPlugin.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Png.hpp"
#include "wxl/host/terminal/TerminalLink.hpp"

#include <shellapi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

using namespace wxl::host;
using namespace gxswitchrig;
namespace cap = wxl::host::capture;
namespace sw  = wxl::vulkan::extension::gx::sw;

namespace
{
    std::wstring              g_engine;
    std::vector<std::wstring> g_captures;
    std::wstring              g_out;
    uint32_t                  g_repeat = 0;  ///< --repeat N: N steady frames after the first (bench)
    uint32_t                  g_settleMs = 0;  ///< --settle MS: the wait between the session's start and its first frame (bench)
    /// --again N: N more whole frames of the capture after the first, each after the --settle wait (the GPU
    /// idle again, the engine's rings already grown): a world's entry again, as in game. Their images are not compared
    /// (the capture's deltas apply on the first frame's state).
    uint32_t                  g_again = 0;
    std::wstring              g_engineArgs;  ///< --engine-args "<text>": appended to the engine's command line (--workers 4)
    std::wstring              g_engineLog;   ///< --engine-log: in a Logs folder, the plugin keeps its pipeline cache beside it
    std::wstring              g_plugin;      ///< --plugin: the Vulkan plugin's DLL; default: beside the engine
    std::string               g_vulkanSettings;  ///< --vulkan-settings "<key=value;...>": lines added to the plugin's settings

    std::wstring TempFile(const wchar_t* name)
    {
        wchar_t dir[MAX_PATH];
        GetTempPathW(MAX_PATH, dir);
        return std::wstring(dir) + name;
    }

    /// The folder of @p path, with no last separator.
    std::wstring FolderOf(const std::wstring& path)
    {
        const size_t slash = path.find_last_of(L"\\/");
        return slash == std::wstring::npos ? std::wstring(L".") : path.substr(0, slash);
    }

    struct Run
    {
        terminal::TerminalLink    link;
        vulkan::HostPortOverLink  port{ link };
        sw::SwitchDisplay         display{ port };
        bool                      noGpu = false;

        bool Launch(std::string& error)
        {
            link.OnFatal([](const char* why) { std::printf("fatal: %s\n", why); });
            display.Register();
            terminal::StartOptions o;
            o.enginePath     = g_engine;
            o.logPath        = g_engineLog.empty() ? TempFile(L"wxl-host-gx-switch-test-engine.log") : g_engineLog;
            o.extraArguments = L"--workers 2" + (g_engineArgs.empty() ? std::wstring() : L" " + g_engineArgs);
#ifdef WXL_HOST_NATIVE_EXTENSIONS
            o.extraArguments += L" --native-extensions \"" + std::wstring(WXL_HOST_NATIVE_EXTENSIONS) + L"\"";
#endif
            if (!link.Start(o, error)) return false;
            // The switch is Vulkan, and Vulkan is a plugin of the engine: the engine starts none of it until the plugin is
            // loaded with the switch selected.
            // A GPU below the floor is reported to the test, which skips: the plugin does not stop the engine.
            sw::VulkanPluginOptions options;
            options.floorFatal = false;
            const std::string       settings = sw::VulkanPluginSettings(options) + g_vulkanSettings;
            const std::string plugin = g_plugin.empty() ? sw::VulkanPluginPath(sw::Utf8(FolderOf(g_engine))) : sw::Utf8(g_plugin);
            return sw::LoadVulkanPlugin(port, plugin, settings, error);
        }
        ~Run()
        {
            display.Stop();
            link.Stop();
        }
    };

    /// Writes `c` as frame `frame` into image `slot`.
    bool SendFrame(sw::SwitchDisplay& d, Capture& c, uint32_t frame, uint32_t slot)
    {
        std::string error;
        if (!c.Walk(error, [&](const uint8_t* bytes, uint32_t size) { return d.Write(bytes, size); })) return false;
        const auto tail = FrameTail(frame, d.Width(), d.Height(), slot, c.end);
        if (!d.Write(tail.data(), static_cast<uint32_t>(tail.size()))) return false;
        d.Submitted(frame);
        return true;
    }

    /// A steady frame of the same capture: what changes from frame to frame goes again (state, registers, buffers,
    /// stream and dynamic pool data, targets, clears, draws), what the host keeps does not (textures, shaders, pools,
    /// static pool data). Bench only: as the switch's own frames after its first.
    bool SendSteadyFrame(sw::SwitchDisplay& d, Capture& c, uint32_t frame, uint32_t slot, std::map<uint64_t, uint32_t>& usage)
    {
        std::string error;
        const bool  ok = c.Walk(error, [&](const uint8_t* bytes, uint32_t size) {
            cap::ChunkHeader h{};
            std::memcpy(&h, bytes, sizeof h);
            const uint8_t* body = bytes + sizeof h;
            if (h.id == cap::kChunkPool)
            {
                cap::PoolRecord r{};
                std::memcpy(&r, body, sizeof r);
                usage[r.id] = r.usage;
                return true;
            }
            if (h.id == cap::kChunkTexture || h.id == cap::kChunkShader) return true;
            if (h.id == cap::kChunkData)
            {
                cap::DataRecord r{};
                std::memcpy(&r, body, sizeof r);
                if (usage[r.pool] == 0) return true;
            }
            return d.Write(bytes, size);
        });
        if (!ok) return false;
        const auto tail = FrameTail(frame, d.Width(), d.Height(), slot, c.end);
        if (!d.Write(tail.data(), static_cast<uint32_t>(tail.size()))) return false;
        d.Submitted(frame);
        return true;
    }

    std::string Base(const std::wstring& capture)
    {
        // ...\captures\<stamp>\frame-000.gxcap -> <stamp>
        const size_t slash = capture.find_last_of(L"\\/");
        const std::wstring folder = slash == std::wstring::npos ? L"." : capture.substr(0, slash);
        const size_t up = folder.find_last_of(L"\\/");
        return Narrow(up == std::wstring::npos ? folder : folder.substr(up + 1));
    }
}

TEST_CASE("switch: the engine renders reference captures into the shared images")
{
    if (g_captures.empty())
    {
        MESSAGE("no capture given (WXL_HOST_TEST_GXCAP or --capture): the parity part of the switch is not run");
        return;
    }
    for (const std::wstring& path : g_captures)
    {
        Capture     c;
        std::string error;
        REQUIRE_MESSAGE(c.Load(path, error), error);
        // A keyframe of the switch has no D3D9 shot: the parity line is then left out (benches).
        const bool hasShot = c.shot.size() == static_cast<size_t>(c.width) * c.height;
        std::printf("capture %s: %ux%u, %u chunks, %u draws, %.1f MiB in the stream\n", Narrow(path).c_str(), c.width, c.height, c.chunks,
                    c.draws, c.streamBytes / 1048576.0);

        std::vector<uint32_t> image;
        {
        Run run;
        REQUIRE_MESSAGE(run.Launch(error), error);
        if (!run.display.Start(nullptr, c.width, c.height, error))
        {
            if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
            {
                MESSAGE("skipped: " << run.display.Gpu().line);
                return;
            }
            FAIL(error);
        }
        std::printf("  start %.1f ms on %s (keyed mutex %d)\n", run.display.StartMs(), run.display.Gpu().line.c_str(),
                    run.display.KeyedMutex() ? 1 : 0);

        // Bench: the time a session has in game before its first world frame (the login screen), for the
        // engine's work done at the session's start (the pipelines' warm-up).
        if (g_settleMs) Sleep(g_settleMs);
        LARGE_INTEGER f, t0, t1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&t0);
        REQUIRE(SendFrame(run.display, c, 1, 0));
        REQUIRE_MESSAGE(run.display.ReadBack(1, 0, image, error), error);
        QueryPerformanceCounter(&t1);
        if (hasShot)
        {
            const Parity p = Compare(image, c.shot);
            std::printf("  frame 1: %.0f ms from the first byte to the image; parity with D3D9: %.4f%% pixels > 2/255 (%u / %zu), max "
                        "%u/255, mean %.3f/255\n",
                        1000.0 * (t1.QuadPart - t0.QuadPart) / f.QuadPart, p.percent, p.over, image.size(), p.max, p.mean);
        }
        else
            std::printf("  frame 1: %.0f ms from the first byte to the image (no D3D9 shot in this capture)\n",
                        1000.0 * (t1.QuadPart - t0.QuadPart) / f.QuadPart);
        if (!g_out.empty())
        {
            const std::string png = Narrow(g_out) + "\\" + Base(path) + "-switch.png";
            CHECK(cap::WritePngBgra(png, c.width, c.height, image.data()));
            std::printf("  image: %s\n", png.c_str());
        }
        for (uint32_t k = 0; k < g_again; ++k)
        {
            if (g_settleMs) Sleep(g_settleMs);
            LARGE_INTEGER a0, a1;
            QueryPerformanceCounter(&a0);
            REQUIRE(SendFrame(run.display, c, 2 + k, (k + 1) & 1));
            std::vector<uint32_t> ignored;
            REQUIRE_MESSAGE(run.display.ReadBack(2 + k, (k + 1) & 1, ignored, error), error);
            QueryPerformanceCounter(&a1);
            std::printf("  whole frame again %u: %.0f ms from the first byte to the image\n", 2 + k,
                        1000.0 * (a1.QuadPart - a0.QuadPart) / f.QuadPart);
        }
        if (g_again) return;  // the bench's engine log is the one to read
        if (g_repeat)
        {
            // Bench: steady frames shown one after the other, as the device's ScenePresent does (same frame).
            std::map<uint64_t, uint32_t> usage;
            std::vector<double>          waits;
            LARGE_INTEGER                b0, b1;
            QueryPerformanceCounter(&b0);
            for (uint32_t k = 2; k <= g_repeat + 1; ++k)
            {
                LARGE_INTEGER s0, s1;
                QueryPerformanceCounter(&s0);
                REQUIRE(SendSteadyFrame(run.display, c, k, k & 1, usage));
                std::vector<uint32_t> ignored;
                REQUIRE_MESSAGE(run.display.ReadBack(k, k & 1, ignored, error), error);
                QueryPerformanceCounter(&s1);
                waits.push_back(1000.0 * (s1.QuadPart - s0.QuadPart) / f.QuadPart);
            }
            QueryPerformanceCounter(&b1);
            std::sort(waits.begin(), waits.end());
            std::printf("  %u steady frames: %.1f ms each from the first byte to the image read back (p50 %.1f, max %.1f)\n", g_repeat,
                        1000.0 * (b1.QuadPart - b0.QuadPart) / f.QuadPart / g_repeat, waits[waits.size() / 2], waits.back());
            return;  // the bench's engine log is the one to read: no second engine after it
        }
        // Not black: the frame has something drawn.
        size_t lit = 0;
        for (uint32_t px : image) lit += (px & 0xFFFFFF) > 0x080808;
        CHECK(lit > image.size() / 4);

        // A resize: the engine keeps its caches; the same frame drawn again at the new size must not fail.
        REQUIRE_MESSAGE(run.display.Resize(c.width / 2, c.height / 2, error), error);
        // The deltas of a capture start from an empty state: a second frame in the same session would apply them on
        // the first one's. The resize is checked on a frame of its own session below.
        run.display.Stop();
        }  // one engine at a time: the link's names are the process'

        Run again;
        REQUIRE_MESSAGE(again.Launch(error), error);
        REQUIRE_MESSAGE(again.display.Start(nullptr, c.width, c.height, error), error);
        REQUIRE_MESSAGE(again.display.Resize(c.width / 2, c.height / 2, error), error);
        REQUIRE_MESSAGE(again.display.Resize(c.width, c.height, error), error);
        REQUIRE(SendFrame(again.display, c, 1, 1));
        std::vector<uint32_t> second;
        REQUIRE_MESSAGE(again.display.ReadBack(1, 1, second, error), error);
        const Parity same = Compare(second, image);
        std::printf("  after two resizes, image 1: %.4f%% pixels differ from the first run's (max %u/255)\n", same.percent, same.max);
        CHECK(same.percent < 0.01);
    }
}

// Native passes from end to end. The terminal's capture (its live mode, as the switch runs it, on a
// fake client device) writes a frame with a clear and two native passes into the stream; a malformed pass chunk goes
// in too. The real engine renders the frame: the pass whose program does not exist is skipped, the other
// (wxl-host/identity, tint 0.6, 1, 1) is run, the malformed chunk refused, none stops the stream; the image
// is the clear's tinted: (0x33 x 0.6, 0x66, 0xCC) = (30.6, 102, 204) -> 0x1F66CC; the engine's log says all three.
TEST_CASE("switch: native passes go from the terminal's capture through the stream to the engine, which runs them")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    constexpr uint32_t kWidth = 256, kHeight = 128;
    std::string        error;
    std::vector<uint32_t> image;
    {
        Run run;
        REQUIRE_MESSAGE(run.Launch(error), error);
        if (!run.display.Start(nullptr, kWidth, kHeight, error))
        {
            if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
            {
                MESSAGE("skipped: " << run.display.Gpu().line);
                return;
            }
            FAIL(error);
        }

        // The client's device as the capture reads it (offsets of capture/ClientLayout.hpp, as wxl-vulkan-gx-capture-x86's).
        std::vector<uint8_t> dev(0x3EA4, 0);
        auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
        auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
        writeF(0x174 + 8, static_cast<float>(kHeight));
        writeF(0x174 + 12, static_cast<float>(kWidth));
        write32(0x1B4, 1);
        write32(0xF68, 7);
        writeF(0xF70 + 4, 1.0f);
        writeF(0xF70 + 12, 1.0f);
        writeF(0xF70 + 20, 1.0f);
        std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
        write32(0x28F0, cap::kRenderStates);
        write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

        struct Live
        {
            sw::SwitchDisplay* display = nullptr;
            uint32_t           frame   = 0;
        } live{ &run.display };
        auto writeFn = [](void* u, const void* d, uint32_t n) -> bool { return static_cast<Live*>(u)->display->Write(d, n); };
        auto endFn   = [](void* u, uint32_t f, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {
            auto* l  = static_cast<Live*>(u);
            l->frame = f;
            l->display->Submitted(f);
        };
        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

        // A malformed pass first (a record of another layout): the engine must refuse it and read on.
        {
            cap::NativePassRecord bad{};
            bad.abi       = cap::kNativePassAbi + 7;
            bad.nameBytes = 4;
            cap::Writer out;
            cap::WriteNativePass(out, bad, nullptr, nullptr, "oops");
            REQUIRE(run.display.Write(out.Bytes().data(), static_cast<uint32_t>(out.Bytes().size())));
        }
        gxcap::SceneBegin(dev.data());
        gxcap::Target(dev.data(), 0, nullptr, 0);
        gxcap::Clear(dev.data(), 1, 0xFF3366CCu);
        const uint32_t params[4] = { 1, 2, 3, 4 };
        const char*    why       = nullptr;
        CHECK_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-test/dummy", params, sizeof params, nullptr, 0, nullptr,
                                        nullptr, why),
                      (why ? why : ""));
        const float tint[4] = { 0.6f, 1.0f, 1.0f, 1.0f };
        CHECK_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-host/identity", tint, sizeof tint, nullptr, 0,
                                        nullptr, nullptr, why),
                      (why ? why : ""));
        gxcap::Present(dev.data(), 0);
        REQUIRE(live.frame > 0);
        REQUIRE_MESSAGE(run.display.ReadBack(live.frame, 0, image, error), error);
        gxcap::StopLiveMirror();
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);
        run.display.Stop();
    }  // the engine stopped: its log is whole

    // The missing program skipped, identity run: every pixel is the clear's tinted (at most 1 apart on a channel).
    REQUIRE(image.size() == static_cast<size_t>(kWidth) * kHeight);
    size_t tinted = 0;
    for (uint32_t px : image)
    {
        const int r = static_cast<int>((px >> 16) & 0xFF), g = static_cast<int>((px >> 8) & 0xFF), b = static_cast<int>(px & 0xFF);
        tinted += std::abs(r - 0x1F) <= 1 && std::abs(g - 0x66) <= 1 && std::abs(b - 0xCC) <= 1;
    }
    CHECK_MESSAGE(tinted == image.size(), "first pixel 0x" << std::hex << image.front());

    std::ifstream     in(std::filesystem::path(g_engineLog.empty() ? TempFile(L"wxl-host-gx-switch-test-engine.log") : g_engineLog));
    const std::string log((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(log.find("native pass wxl-test/dummy received") != std::string::npos);
    CHECK(log.find("native pass wxl-test/dummy skipped: its program is missing") != std::string::npos);
    CHECK(log.find("native pass wxl-host/identity received") != std::string::npos);
    CHECK(log.find("native pass refused (") != std::string::npos);
    CHECK(log.find("unknown record version (abi)") != std::string::npos);
    CHECK(log.find("native passes 2 (run 1, skipped 1; refused 1)") != std::string::npos);
    CHECK(log.find("native passes (Render.SwitchNativePasses): offered by the terminal") != std::string::npos);
    for (const char* key : { "native pass wxl-test/dummy skipped", "native pass wxl-host/identity received", "native pass refused (",
                             "native passes 2 (", "native shader 'wxl-host/identity'" })
    {
        const size_t at = log.find(key);
        if (at == std::string::npos) continue;
        const size_t lineStart = log.rfind('\n', at), lineEnd = log.find('\n', at);
        std::printf("engine: %s\n", log.substr(lineStart == std::string::npos ? 0 : lineStart + 1, lineEnd - lineStart - 1).c_str());
    }
}

/// Free address space of this (x86) process, in MiB: what the display device costs Wow.exe (design section 4.3).
double FreeMiB()
{
    double         free = 0;
    MEMORY_BASIC_INFORMATION info{};
    for (uintptr_t at = 0x10000; VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == sizeof info;)
    {
        if (info.State == MEM_FREE) free += static_cast<double>(info.RegionSize);
        const uintptr_t next = reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
        if (next <= at) break;
        at = next;
    }
    return free / 1048576.0;
}

TEST_CASE("switch: a window, its swap chain, a frame shown")
{
    Window      window(1920, 1080);
    Run         run;
    std::string error;
    REQUIRE_MESSAGE(run.Launch(error), error);
    const double freeBefore = FreeMiB();
    if (!run.display.Start(window.hwnd, 1920, 1080, error))
    {
        if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
        {
            MESSAGE("skipped: " << run.display.Gpu().line);
            return;
        }
        FAIL(error);
    }
    const double freeAfter = FreeMiB();
    std::printf("display device at 1920x1080 (D3D11, swap chain, two shared images): %.1f MiB of this x86 process' address space "
                "(free %.1f -> %.1f MiB); start %.1f ms\n",
                freeBefore - freeAfter, freeBefore, freeAfter, run.display.StartMs());
    // A frame with a clear only: the engine's backbuffer cleared to a colour, shown, read back.
    std::vector<uint8_t> clear;
    auto put = [&](const void* p, size_t n) { clear.insert(clear.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    cap::ChunkHeader target{ cap::kChunkTarget, 16 };
    const uint32_t   backbuffer[4] = { 0, 0, 0, 0 };  // buffer 0 (colour), plane 0, texture 0: the back buffer
    put(&target, sizeof target);
    put(backbuffer, sizeof backbuffer);
    cap::ChunkHeader c{ cap::kChunkClear, 8 };
    const uint32_t   words[2] = { 0x1u, 0xFF3366CCu };
    put(&c, sizeof c);
    put(words, sizeof words);
    REQUIRE(run.display.Write(clear.data(), static_cast<uint32_t>(clear.size())));
    const auto tail = FrameTail(1, 1920, 1080, 0, cap::EndRecord{});
    REQUIRE(run.display.Write(tail.data(), static_cast<uint32_t>(tail.size())));
    sw::ShowTimes    times;
    sw::DisplayProbe probe;  // the published image and the back buffer once copied, sampled
    REQUIRE_MESSAGE(run.display.Show(1, 0, 0, times, error, nullptr, &probe), error);
    INFO(probe.error);
    REQUIRE(probe.shared.valid);
    REQUIRE(probe.back.valid);
    // The clear 0xFF3366CC everywhere: (0x33 + 0x66 + 0xCC) / 3 = 119 in every texel of both.
    CHECK(probe.shared.count == 48u * 48u);
    CHECK(probe.shared.lit == probe.shared.count);
    CHECK(probe.shared.max == 119u);
    CHECK(probe.shared.mean == doctest::Approx(119.0));
    CHECK(probe.back.lit == probe.back.count);
    CHECK(probe.back.mean == doctest::Approx(probe.shared.mean));
    sw::SwapChainState swapChain;
    REQUIRE(run.display.QuerySwapChain(swapChain, true));
    std::printf("display probe: the engine's image mean %.1f, the back buffer %.1f; DXGI presentation mode %u (media %d, hr 0x%08X), "
                "output %s; swap chain %s; presents %s\n",
                probe.shared.mean, probe.back.mean, swapChain.composition, swapChain.media ? 1 : 0, static_cast<uint32_t>(swapChain.mediaHr),
                swapChain.output.c_str(), run.display.SwapChainNote().c_str(), run.display.TakePresentResults().c_str());
    std::printf("show: host %.0f us, acquire %.0f us, copy %.0f us, present %.0f us (hr 0x%08X)\n", times.waitHostUs, times.acquireUs,
                times.copyUs, times.presentUs, static_cast<uint32_t>(times.present));
    // 240 more frames, the image slot alternating as the device's ScenePresent does: the main thread's share.
    std::vector<double> host, acquire, copy, present, total;
    for (uint32_t frame = 2; frame <= 241; ++frame)
    {
        REQUIRE(run.display.Write(clear.data(), static_cast<uint32_t>(clear.size())));
        const auto next = FrameTail(frame, 1920, 1080, frame & 1, cap::EndRecord{});
        REQUIRE(run.display.Write(next.data(), static_cast<uint32_t>(next.size())));
        REQUIRE_MESSAGE(run.display.Show(frame, frame & 1, 0, times, error), error);
        host.push_back(times.waitHostUs);
        acquire.push_back(times.acquireUs);
        copy.push_back(times.copyUs);
        present.push_back(times.presentUs);
        total.push_back(times.waitHostUs + times.acquireUs + times.copyUs + times.presentUs);
    }
    auto p50 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto p99 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[(v.size() * 99) / 100]; };
    std::printf("show at 1920x1080, 240 frames, us p50/p99: waiting for the host %.0f/%.0f, acquire %.0f/%.0f, copy %.0f/%.0f, present "
                "%.0f/%.0f, total %.0f/%.0f\n",
                p50(host), p99(host), p50(acquire), p99(acquire), p50(copy), p99(copy), p50(present), p99(present), p50(total), p99(total));
    // The window resized as WM_SIZE does it: the swap chain and the images follow.
    REQUIRE_MESSAGE(run.display.Resize(1600, 900, error), error);
    run.display.DetachWindow();
    REQUIRE_MESSAGE(run.display.AttachWindow(window.hwnd, 1920, 1080, error), error);
}

int main(int argc, char** argv)
{
    int     wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int i = 1; i + 1 < wargc; ++i)
    {
        if (std::wcscmp(wargv[i], L"--engine") == 0) g_engine = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--capture") == 0) g_captures.push_back(wargv[i + 1]);
        if (std::wcscmp(wargv[i], L"--out") == 0) g_out = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--engine-log") == 0) g_engineLog = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--engine-args") == 0) g_engineArgs = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--plugin") == 0) g_plugin = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--vulkan-settings") == 0)
        {
            // ';' ends a line of the settings block.
            g_vulkanSettings = Narrow(wargv[i + 1]);
            std::replace(g_vulkanSettings.begin(), g_vulkanSettings.end(), ';', '\n');
            g_vulkanSettings += '\n';
        }
        if (std::wcscmp(wargv[i], L"--settle") == 0) g_settleMs = static_cast<uint32_t>(std::wcstoul(wargv[i + 1], nullptr, 10));
        if (std::wcscmp(wargv[i], L"--again") == 0) g_again = static_cast<uint32_t>(std::wcstoul(wargv[i + 1], nullptr, 10));
        if (std::wcscmp(wargv[i], L"--repeat") == 0) g_repeat = static_cast<uint32_t>(std::wcstoul(wargv[i + 1], nullptr, 10));
    }
    if (g_captures.empty())
    {
        wchar_t list[4096];
        const DWORD n = GetEnvironmentVariableW(L"WXL_HOST_TEST_GXCAP", list, 4096);
        if (n && n < 4096)
        {
            std::wstring all(list, n);
            for (size_t at = 0; at < all.size();)
            {
                const size_t semi = all.find(L';', at);
                const std::wstring one = all.substr(at, semi == std::wstring::npos ? std::wstring::npos : semi - at);
                if (!one.empty()) g_captures.push_back(one);
                if (semi == std::wstring::npos) break;
                at = semi + 1;
            }
        }
    }
    if (g_engine.empty() || GetFileAttributesW(g_engine.c_str()) == INVALID_FILE_ATTRIBUTES)
    {
        std::printf("engine not found: build the x64 tree first (--engine <wxl-host64.exe>)\n");
        return 2;
    }
    // The display shares its images with the engine through NT handles (with a keyed mutex outside Wine, see
    // Render.SwitchKeyedMutex): where D3D11 makes none the switch cannot run, and the test is skipped (exit code 77).
    if (const char* gap = wxl::host::test::DefaultDeviceGap(&wxl::host::test::SharedHandleGap))
    {
        std::printf("skipped: this D3D11 makes no NT handle for a shared image (%s)\n", gap);
        return 77;
    }
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    return context.run();
}
