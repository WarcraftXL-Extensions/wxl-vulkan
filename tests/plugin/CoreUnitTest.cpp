// wxl-vulkan-plugin-api-tests: the plugin's C services for other plugins without a GPU (plugin/src/api): the published
// names, versions and layouts of the three tables, the generational handles, the render hooks' registry, and the
// services' answers without a session (the GPU the probe chose, the post-process claim, the frame figures).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "api/HandlePool.hpp"
#include "api/RenderHooks.hpp"
#include "api/VulkanApis.hpp"

#include "wxl/VulkanFrameApi.h"
#include "wxl/VulkanHostApi.h"
#include "wxl/VulkanRhiApi.h"

#include <cstddef>
#include <cstring>
#include <future>
#include <string>
#include <vector>

using namespace wxl::vulkan::plugin::api;

namespace
{
    struct Calls
    {
        std::vector<std::string> names;
    };

    void __cdecl RecordFirst(void* user, const WXL_VkFrameContext*) { static_cast<Calls*>(user)->names.push_back("first"); }
    void __cdecl RecordSecond(void* user, const WXL_VkFrameContext*) { static_cast<Calls*>(user)->names.push_back("second"); }
    void __cdecl RecordThird(void* user, const WXL_VkFrameContext*) { static_cast<Calls*>(user)->names.push_back("third"); }

    WXL_VkRenderHookDesc Hook(uint32_t point, uint32_t order, const char* name, Calls& calls, WXL_VkRenderHookFn fn)
    {
        return WXL_VkRenderHookDesc{ sizeof(WXL_VkRenderHookDesc), point, order, 0u, name, &calls, fn };
    }
}

TEST_CASE("the services keep their published names, versions and layouts")
{
    CHECK(std::strcmp(WXL_VULKAN_HOST_API_NAME, "wxl.host.vulkan") == 0);
    CHECK(WXL_VULKAN_HOST_API_VERSION == 1u);
    CHECK(WXL_VK_HOST_POINT_COUNT == 7u);
    CHECK(std::strcmp(WXL_VULKAN_RHI_API_NAME, "wxl.host.rhi") == 0);
    CHECK(WXL_VULKAN_RHI_API_VERSION == 1u);
    CHECK(WXL_RHI_SAMPLER_COUNT == 6u);
    CHECK(std::strcmp(WXL_VULKAN_FRAME_API_NAME, "wxl.host.frame") == 0);
    CHECK(WXL_VULKAN_FRAME_API_VERSION == 1u);
    CHECK(WXL_FRAME_TARGET_COUNT == 4u);

    // x64 layouts: a field moved or added in the middle breaks the plugins built against version 1.
    CHECK(sizeof(WXL_VulkanHostApi) == 8u + 6u * sizeof(void*));
    CHECK(sizeof(WXL_VulkanRhiApi) == 8u + 12u * sizeof(void*));
    CHECK(sizeof(WXL_VulkanFrameApi) == 8u + 10u * sizeof(void*));
    CHECK(sizeof(WXL_VkHostAdapterInfo) == 172u);
    CHECK(offsetof(WXL_VkHostAdapterInfo, deviceLuid) == 36u);
    CHECK(sizeof(WXL_VkFrameContext) == 64u);
    CHECK(offsetof(WXL_VkFrameContext, commandBuffer) == 32u);
    CHECK(sizeof(WXL_VkRenderHookDesc) == 40u);
    CHECK(sizeof(WXL_RhiNativeHandles) == 80u);
    CHECK(sizeof(WXL_RhiBufferDesc) == 32u);
    CHECK(sizeof(WXL_RhiImageDesc) == 56u);
    CHECK(sizeof(WXL_RhiMemoryStats) == 48u);
    CHECK(sizeof(WXL_FrameStats) == 56u);
    CHECK(offsetof(WXL_FrameStats, executedFrames) == 24u);
}

TEST_CASE("generational handles: a released handle stays invalid, its slot is used again")
{
    struct Dummy
    {
        int value = 0;
    };
    HandlePool<Dummy, 1u> pool;
    const uint64_t        h1 = pool.Allocate(Dummy{ 42 });
    const uint64_t        h2 = pool.Allocate(Dummy{ 99 });
    CHECK(h1 != 0ull);
    CHECK(h2 != 0ull);
    CHECK(pool.LiveCount() == 2u);
    REQUIRE(pool.Find(h1) != nullptr);
    CHECK(pool.Find(h1)->value == 42);
    CHECK((HandlePool<Dummy, 1u>::IsKind(h1)));
    CHECK_FALSE((HandlePool<Dummy, 2u>::IsKind(h1)));

    Dummy popped{};
    CHECK(pool.Release(h1, popped));
    CHECK(popped.value == 42);
    CHECK(pool.LiveCount() == 1u);
    CHECK(pool.Find(h1) == nullptr);
    CHECK_FALSE(pool.Release(h1, popped));

    const uint64_t h3 = pool.Allocate(Dummy{ 123 });
    CHECK(h3 != h1);
    CHECK((h3 & 0xFFFFFFFFull) == (h1 & 0xFFFFFFFFull));  // the same slot, a new generation
    CHECK(pool.Find(h1) == nullptr);
    REQUIRE(pool.Find(h3) != nullptr);
    CHECK(pool.Find(h3)->value == 123);
    CHECK(pool.Find(0ull) == nullptr);
}

TEST_CASE("render hooks: checked, unique per point, called in ascending order")
{
    RenderHooks hooks;
    Calls       calls;

    WXL_VkRenderHookDesc bad = Hook(WXL_VK_HOST_POINT_OPAQUE, 0u, "bad", calls, &RecordFirst);
    bad.structSize           = 8u;
    CHECK_FALSE(hooks.Register(bad));
    CHECK_FALSE(hooks.Register(Hook(WXL_VK_HOST_POINT_COUNT, 0u, "out", calls, &RecordFirst)));
    CHECK_FALSE(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 0u, "", calls, &RecordFirst)));
    CHECK_FALSE(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 0u, "none", calls, nullptr)));

    CHECK(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 200u, "late", calls, &RecordThird)));
    CHECK(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 100u, "early", calls, &RecordFirst)));
    CHECK(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 100u, "early-too", calls, &RecordSecond)));
    CHECK_FALSE(hooks.Register(Hook(WXL_VK_HOST_POINT_OPAQUE, 1u, "late", calls, &RecordFirst)));
    CHECK(hooks.Register(Hook(WXL_VK_HOST_POINT_UI, 0u, "late", calls, &RecordFirst)));

    CHECK(hooks.Count(WXL_VK_HOST_POINT_OPAQUE) == 3u);
    CHECK(hooks.Count(WXL_VK_HOST_POINT_UI) == 1u);
    CHECK(hooks.Count(WXL_VK_HOST_POINT_COUNT) == 4u);

    WXL_VkFrameContext context{};
    context.structSize = sizeof(context);
    hooks.Dispatch(WXL_VK_HOST_POINT_OPAQUE, context);
    REQUIRE(calls.names.size() == 3u);
    CHECK(calls.names[0] == "first");
    CHECK(calls.names[1] == "second");
    CHECK(calls.names[2] == "third");

    CHECK(hooks.Unregister(WXL_VK_HOST_POINT_OPAQUE, "early"));
    CHECK_FALSE(hooks.Unregister(WXL_VK_HOST_POINT_OPAQUE, "early"));
    CHECK_FALSE(hooks.Unregister(WXL_VK_HOST_POINT_COUNT, "late"));
    CHECK(hooks.Count(WXL_VK_HOST_POINT_COUNT) == 3u);
    hooks.Clear();
    CHECK(hooks.Count(WXL_VK_HOST_POINT_COUNT) == 0u);
}

TEST_CASE("the services without a session: no device, the probe's GPU once it is known, the post-process claim")
{
    std::promise<void>                probeDone;
    wxl::vulkan::render::ProbeResult  probe;
    VulkanApis                        apis(probeDone.get_future().share(), &probe);

    WXL_VkHostAdapterInfo info{};
    info.structSize = sizeof(info);
    CHECK_FALSE(apis.AdapterInfo(info));  // the probe still runs

    probe.floorMet          = true;
    probe.chosen.name       = "Test GPU";
    probe.chosen.vendorId   = 0x10DE;
    probe.chosen.deviceId   = 0x2684;
    probe.chosen.apiVersion = VK_API_VERSION_1_3;
    probe.chosen.luid       = 0x0000000100002345ull;
    probe.chosen.caps.win32KeyedMutex = true;
    probeDone.set_value();
    REQUIRE(apis.AdapterInfo(info));
    CHECK(info.floorMet == 1u);
    CHECK(info.keyedMutex == 1u);
    CHECK(info.externalMemoryWin32 == 1u);
    CHECK(info.vendorId == 0x10DEu);
    CHECK(info.deviceId == 0x2684u);
    CHECK(info.luidValid == 1u);
    CHECK(info.deviceLuid[0] == 0x45u);  // LowPart first, as a LUID in memory
    CHECK(info.deviceLuid[4] == 0x01u);
    CHECK(std::strcmp(info.name, "Test GPU") == 0);

    CHECK_FALSE(apis.SessionActive());
    CHECK(apis.WithResources(7, [](Resources&) { return 1; }) == 7);
    CHECK(apis.SharedTarget(WXL_FRAME_TARGET_HDR_COLOR).id == 0ull);
    CHECK(apis.TargetBindless(WXL_FRAME_TARGET_HDR_COLOR) == WXL_RHI_INVALID_BINDLESS);
    uint32_t width = 0, height = 0;
    CHECK_FALSE(apis.TargetExtent(WXL_FRAME_TARGET_HDR_COLOR, width, height));

    // A frame without a session records nothing and counts nothing.
    apis.FrameBegun({});
    apis.FrameEnding({});
    apis.FrameSubmitted(5u);
    WXL_FrameStats stats{};
    apis.Stats(stats);
    CHECK(stats.structSize == sizeof(WXL_FrameStats));
    CHECK(stats.executedFrames == 0u);
    CHECK(stats.lastTimelineSubmitted == 5u);

    CHECK_FALSE(apis.ClaimPostProcess(nullptr));
    CHECK_FALSE(apis.ClaimPostProcess(""));
    CHECK(apis.ClaimPostProcess("first"));
    CHECK(apis.ClaimPostProcess("first"));
    CHECK_FALSE(apis.ClaimPostProcess("second"));
    CHECK(apis.PostProcessClaimed());
    apis.ReleasePostProcess("second");
    CHECK(apis.PostProcessClaimed());
    apis.ReleasePostProcess("first");
    CHECK_FALSE(apis.PostProcessClaimed());
    CHECK(apis.ClaimPostProcess("second"));
    apis.Stats(stats);
    CHECK(stats.postProcessClaimed == 1u);
}
