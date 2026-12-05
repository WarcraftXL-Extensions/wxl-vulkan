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
}

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "GxSwitchCaptureTest.inl"
#include "GxSwitchNativePassTest.inl"
#include "GxSwitchWindowTest.inl"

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
