// The plugin messages between the test of the services (PluginIntegrationTest.cpp, x86, on the terminal's side) and the
// consumer plugin (ConsumerTestPlugin.cpp, x64, in the engine). Fixed-size fields only: the same layout in both.
//   kMessageQuery     terminal -> plugin, no payload: the plugin answers with kMessageReply (ConsumerReply)
//   kMessageClaimPost terminal -> plugin, uint32_t: 1 claims the post-process point, 0 releases it
//   kMessageClear     terminal -> plugin, float[4]: the HDR target cleared to that colour at OPAQUE; no payload: off
//   kMessageReply     plugin -> terminal, ConsumerReply
// The numbers are the test's own, outside the Vulkan plugin's (protocol/VulkanOpcodes.hpp).

#pragma once

#include <cstdint>

namespace wxl::vulkan::tests::consumer
{
    inline constexpr uint16_t kMessageQuery     = 950;
    inline constexpr uint16_t kMessageClaimPost = 951;
    inline constexpr uint16_t kMessageClear     = 952;
    inline constexpr uint16_t kMessageReply     = 953;

    inline constexpr const char* kPluginName = "wxl-vulkan-consumer-test";

    /// No bindless slot (WXL_RHI_INVALID_BINDLESS of wxl/VulkanRhiApi.h).
    inline constexpr uint32_t kNoSlot = 0xFFFFFFFFu;

    struct ConsumerReply
    {
        uint32_t hasVulkanService;
        uint32_t hasRhiService;
        uint32_t hasFrameService;
        uint32_t badVersionNull;
        uint32_t adapterOk;
        uint32_t floorMet;
        uint32_t nativeHandlesOk;
        uint32_t bufferOk;
        uint32_t blpOk;
        uint32_t sessionActive;
        uint32_t hookCalls;
        uint32_t prepareCalls;
        uint32_t postHookCalls;
        uint32_t lastFrame;
        uint32_t lastWidth;
        uint32_t lastHeight;
        uint32_t hookCount;
        uint32_t sawCmdAndDevice;
        uint32_t sharedHdrValid;
        uint32_t sharedWidth;
        uint32_t sharedHeight;
        uint32_t postClaimed;
        uint64_t executedFrames;
        uint64_t neutralFallbackRuns;
        uint64_t lastTimelineCompleted;
        uint64_t bufferDeviceAddress;
        uint32_t bufferBindlessSlot;
        uint32_t blpBindlessSlot;
        float    gammaLevel;
        uint32_t reserved;
        char     adapterName[128];
    };
    static_assert(sizeof(ConsumerReply) == 264, "the same layout on both sides");
}
