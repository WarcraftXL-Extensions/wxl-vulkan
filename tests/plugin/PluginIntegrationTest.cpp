// wxl-vulkan-plugin-api-x86: the Vulkan plugin's services for other plugins from end to end, without the game client. The real
// terminal link starts the real engine with the Vulkan plugin (switch selected) and the consumer plugin
// (ConsumerTestPlugin.cpp); the terminal's SwitchDisplay starts a session, and frames without draws (the end of a live
// frame only) go through the stream. The consumer answers what it saw (ConsumerProtocol.hpp). Checked:
//   - the three services found, a wrong version refused, the GPU the probe chose;
//   - in a session: the native handles, a buffer with its device address, a BLP2 image with its bindless slot;
//   - the hooks called with the frame's command buffer and the client's frame number, the shared targets at the
//     session's size, the HDR target copied into the present target while the post-process point is unclaimed;
//   - the post-process point claimed: its hook called, no copy;
//   - a resize: the targets made again at the new size; the session's end: no session.
// Skipped (with a message) when the engine finds no GPU that meets the floor.
//   wxl-vulkan-plugin-api-x86 --engine <wxl-host64.exe> --consumer <wxl-vulkan-consumer-test64.dll>
//     [--plugin <wxl-host-vulkan64.dll>] (default: beside the engine)

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "../HostPortOverLink.hpp"
#include "../SharedImageProbe.hpp"
#include "../extension/GxSwitchRig.hpp"
#include "ConsumerProtocol.hpp"
#include "gx/switch/SwitchDisplay.hpp"
#include "gx/switch/VulkanPlugin.hpp"
#include "wxl/host/terminal/TerminalLink.hpp"

#include <shellapi.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

using namespace wxl::host;
using namespace gxswitchrig;
namespace sw       = wxl::vulkan::extension::gx::sw;
namespace consumer = wxl::vulkan::tests::consumer;

namespace
{
    std::wstring g_engine;
    std::wstring g_plugin;
    std::wstring g_consumer;

    std::wstring FolderOf(const std::wstring& path)
    {
        const size_t slash = path.find_last_of(L"\\/");
        return slash == std::wstring::npos ? std::wstring(L".") : path.substr(0, slash);
    }

    /// The consumer's answers, in the order they come.
    struct Replies
    {
        std::mutex              lock;
        uint32_t                count = 0;
        consumer::ConsumerReply last{};

        static void __cdecl On(void* user, uint16_t, const void* payload, uint32_t bytes)
        {
            auto* self = static_cast<Replies*>(user);
            if (!payload || bytes < sizeof(consumer::ConsumerReply)) return;
            std::lock_guard guard(self->lock);
            std::memcpy(&self->last, payload, sizeof(self->last));
            ++self->count;
        }
    };

    struct Run
    {
        terminal::TerminalLink                   link;
        wxl::vulkan::extension::HostPortOverLink port{ link };
        sw::SwitchDisplay                        display{ port };
        Replies                                  replies;

        bool Launch(std::string& error)
        {
            display.Register();
            if (!link.OnPluginMessage(consumer::kMessageReply, &Replies::On, &replies)) return error = "reply handler refused", false;
            terminal::StartOptions o;
            o.enginePath     = g_engine;
            o.extraArguments = L"--workers 2";
            if (!link.Start(o, error)) return false;
            sw::VulkanPluginOptions options;
            options.floorFatal       = false;
            const std::string plugin = g_plugin.empty() ? sw::VulkanPluginPath(sw::Utf8(FolderOf(g_engine))) : sw::Utf8(g_plugin);
            if (!sw::LoadVulkanPlugin(port, plugin, sw::VulkanPluginSettings(options), error)) return false;
            return port.LoadPlugin(sw::Utf8(g_consumer).c_str(), std::string(), 0, error);
        }

        /// Asks the consumer, and waits for its answer.
        consumer::ConsumerReply Query()
        {
            uint32_t before = 0;
            {
                std::lock_guard guard(replies.lock);
                before = replies.count;
            }
            REQUIRE(link.Post(consumer::kMessageQuery, nullptr, 0));
            for (int attempt = 0; attempt < 400; ++attempt)
            {
                {
                    std::lock_guard guard(replies.lock);
                    if (replies.count > before) return replies.last;
                }
                Sleep(5);
            }
            FAIL("the consumer did not answer");
            return {};
        }

        /// A frame without draws: its end only, into image @p slot, waited for.
        void Frame(uint32_t frame, uint32_t slot)
        {
            const auto tail = FrameTail(frame, display.Width(), display.Height(), slot, cap::EndRecord{});
            REQUIRE(display.Write(tail.data(), static_cast<uint32_t>(tail.size())));
            display.Submitted(frame);
            std::vector<uint32_t> image;
            std::string           error;
            REQUIRE_MESSAGE(display.ReadBack(frame, slot, image, error), error);
        }

        ~Run()
        {
            display.Stop();
            link.Stop();
        }
    };
}

TEST_CASE("plugin services: wxl.host.vulkan, wxl.host.rhi and wxl.host.frame used by another plugin through a session")
{
    constexpr uint32_t kWidth = 640, kHeight = 360;
    std::string        error;
    Run                run;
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

    // Frame 7: the resources are made at its PREPARE and uploaded at the next frame's beginning (frame 8).
    run.Frame(7, 1);
    const consumer::ConsumerReply c1 = run.Query();
    CHECK(c1.hasVulkanService == 1u);
    CHECK(c1.hasRhiService == 1u);
    CHECK(c1.hasFrameService == 1u);
    CHECK(c1.badVersionNull == 1u);
    CHECK(c1.adapterOk == 1u);
    CHECK(c1.floorMet == 1u);
    CHECK(c1.adapterName[0] != '\0');
    CHECK(c1.sessionActive == 1u);
    CHECK(c1.nativeHandlesOk == 1u);
    CHECK(c1.bufferOk == 1u);
    CHECK(c1.bufferDeviceAddress != 0ull);
    CHECK(c1.bufferBindlessSlot == consumer::kNoSlot);  // buffers are read by their address
    CHECK(c1.blpOk == 1u);
    CHECK(c1.blpBindlessSlot != consumer::kNoSlot);
    CHECK(c1.hookCount == 1u);
    CHECK(c1.prepareCalls >= 1u);
    CHECK(c1.hookCalls >= 1u);
    CHECK(c1.postHookCalls == 0u);
    CHECK(c1.lastFrame == 7u);
    CHECK(c1.lastWidth == kWidth);
    CHECK(c1.lastHeight == kHeight);
    CHECK(c1.sawCmdAndDevice == 1u);
    CHECK(c1.sharedHdrValid == 1u);
    CHECK(c1.sharedWidth == kWidth);
    CHECK(c1.sharedHeight == kHeight);
    CHECK(c1.postClaimed == 0u);
    CHECK(c1.executedFrames >= 1u);
    CHECK(c1.neutralFallbackRuns >= 1u);
    CHECK(c1.gammaLevel == doctest::Approx(1.0f));

    // Frame 8 with the post-process point claimed: the consumer's hook instead of the copy.
    const uint32_t claim = 1u;
    REQUIRE(run.link.Post(consumer::kMessageClaimPost, &claim, sizeof(claim)));
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    REQUIRE(run.link.Post(consumer::kMessageClear, red, sizeof(red)));
    run.Frame(8, 0);
    const consumer::ConsumerReply c2 = run.Query();
    CHECK(c2.postClaimed == 1u);
    CHECK(c2.postHookCalls >= 1u);
    CHECK(c2.lastFrame == 8u);
    CHECK(c2.executedFrames > c1.executedFrames);
    CHECK(c2.neutralFallbackRuns == c1.neutralFallbackRuns);
    CHECK(c2.lastTimelineCompleted >= 1u);

    // A resize: the targets made again at the new size, at the next frame.
    REQUIRE_MESSAGE(run.display.Resize(kWidth / 2, kHeight / 2, error), error);
    run.Frame(9, 1);
    const consumer::ConsumerReply c3 = run.Query();
    CHECK(c3.sharedWidth == kWidth / 2);
    CHECK(c3.sharedHeight == kHeight / 2);
    CHECK(c3.lastWidth == kWidth / 2);

    // The session's end: no device, the hooks stay registered.
    run.display.Stop();
    consumer::ConsumerReply c4{};
    for (int attempt = 0; attempt < 200; ++attempt)
    {
        c4 = run.Query();
        if (!c4.sessionActive) break;
        Sleep(10);
    }
    CHECK(c4.sessionActive == 0u);
    CHECK(c4.sharedHdrValid == 0u);
    CHECK(c4.hookCount == 1u);
}

int main(int argc, char** argv)
{
    int     wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int i = 1; i + 1 < wargc; ++i)
    {
        if (std::wcscmp(wargv[i], L"--engine") == 0) g_engine = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--plugin") == 0) g_plugin = wargv[i + 1];
        if (std::wcscmp(wargv[i], L"--consumer") == 0) g_consumer = wargv[i + 1];
    }
    if (g_engine.empty() || GetFileAttributesW(g_engine.c_str()) == INVALID_FILE_ATTRIBUTES || g_consumer.empty())
    {
        std::printf("engine or consumer plugin not found: build the x64 tree first (--engine <wxl-host64.exe> --consumer <dll>)\n");
        return 2;
    }
    if (const char* gap = wxl::host::test::DefaultDeviceGap(&wxl::host::test::SharedHandleGap))
    {
        std::printf("skipped: this D3D11 makes no NT handle for a shared image (%s)\n", gap);
        return 77;
    }
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    return context.run();
}
