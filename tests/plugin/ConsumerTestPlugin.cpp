// wxl-vulkan-consumer-test64.dll: an x64 host plugin that uses the Vulkan plugin's services as another plugin would
// (wxl.host.vulkan, wxl.host.rhi, wxl.host.frame), for the end-to-end test (PluginIntegrationTest.cpp). In its OnStart it
// finds the three tables, reads the GPU and registers hooks at PREPARE, OPAQUE and POST_PROCESS. The device exists only
// in a session: at its first PREPARE it reads the native handles, makes a buffer (uploaded, with its device address) and
// a BLP2 image (uploaded, with its bindless slot). It answers the test's messages (ConsumerProtocol.hpp).

#include "ConsumerProtocol.hpp"

#include "wxl/HostPluginApi.h"
#include "wxl/VulkanFrameApi.h"
#include "wxl/VulkanHostApi.h"
#include "wxl/VulkanRhiApi.h"

#include <volk.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace
{
    namespace consumer = wxl::vulkan::tests::consumer;

    struct ConsumerState
    {
        const WXL_HostApi*        host  = nullptr;
        const WXL_VulkanHostApi*  vk    = nullptr;
        const WXL_VulkanRhiApi*   rhi   = nullptr;
        const WXL_VulkanFrameApi* frame = nullptr;
        bool                      badVersionNull = false;
        int                       adapterOk      = 0;
        WXL_VkHostAdapterInfo     adapter{};

        // Made at the first PREPARE of a session (the session's thread), read by the reply (the host's thread).
        std::mutex           resourcesLock;
        bool                 resourcesTried  = false;
        uint32_t             nativeHandlesOk = 0;
        WXL_RhiBufferHandle  buffer{};
        uint64_t             bufferAddress = 0;
        uint32_t             bufferSlot    = WXL_RHI_INVALID_BINDLESS;
        WXL_RhiImageHandle   blpImage{};
        uint32_t             blpSlot = WXL_RHI_INVALID_BINDLESS;
        uint32_t             blpOk   = 0;

        std::atomic<uint32_t> hookCalls{ 0 };
        std::atomic<uint32_t> prepareCalls{ 0 };
        std::atomic<uint32_t> postHookCalls{ 0 };
        std::atomic<uint32_t> lastFrame{ 0 };
        std::atomic<uint32_t> lastWidth{ 0 };
        std::atomic<uint32_t> lastHeight{ 0 };
        std::atomic<uint32_t> sawCmdAndDevice{ 0 };
        std::mutex            clearLock;
        bool                  clearArmed = false;
        float                 clearRgba[4]{};
    };

    ConsumerState g_state;

    /// A 4x4 BLP2 of raw BGRA8 texels.
    std::vector<uint8_t> Build4x4BgraBlp2()
    {
        const uint32_t       width = 4u, height = 4u, pixelBytes = width * height * 4u, offset0 = 0x94u;
        std::vector<uint8_t> out(offset0 + pixelBytes, 0u);
        const uint32_t       magic = 0x32504C42u;
        std::memcpy(out.data() + 0x00u, &magic, 4u);
        out[0x08u] = 3u;
        out[0x09u] = 8u;
        std::memcpy(out.data() + 0x0Cu, &width, 4u);
        std::memcpy(out.data() + 0x10u, &height, 4u);
        std::memcpy(out.data() + 0x14u, &offset0, 4u);
        std::memcpy(out.data() + 0x54u, &pixelBytes, 4u);
        for (uint32_t i = 0; i < width * height; ++i)
        {
            out[offset0 + i * 4u + 0u] = 0xAAu;
            out[offset0 + i * 4u + 1u] = 0xBBu;
            out[offset0 + i * 4u + 2u] = 0xCCu;
            out[offset0 + i * 4u + 3u] = 0xFFu;
        }
        return out;
    }

    /// The device's checks, once per plugin, in the first frame of a session.
    void MakeResources(ConsumerState& state)
    {
        std::lock_guard guard(state.resourcesLock);
        if (state.resourcesTried) return;
        state.resourcesTried = true;

        WXL_RhiNativeHandles handles{};
        handles.structSize = sizeof(handles);
        if (state.rhi->GetNativeHandles(&handles) && handles.vkInstance && handles.vkPhysicalDevice && handles.vkDevice &&
            handles.volkDeviceTable && handles.vmaAllocator && handles.graphicsQueue && handles.bindlessSetLayout &&
            handles.bindlessPipelineLayout && handles.bindlessSet)
            state.nativeHandlesOk = 1u;

        WXL_RhiBufferDesc desc{};
        desc.structSize    = sizeof(desc);
        desc.byteSize      = 1024u;
        desc.usageFlags    = WXL_RHI_BUFFER_STORAGE | WXL_RHI_BUFFER_TRANSFER_DST;
        desc.memoryUsage   = WXL_RHI_MEMORY_GPU_ONLY;
        desc.bindlessFlags = WXL_RHI_BINDLESS_STORAGE_BUFFER;
        desc.debugName     = "ConsumerTestBuffer";
        state.buffer       = state.rhi->CreateBuffer(&desc);
        if (state.buffer.id != 0ull)
        {
            const uint32_t payload[4] = { 1u, 2u, 3u, 4u };
            state.rhi->UploadBuffer(state.buffer, 0u, payload, sizeof(payload));
            state.rhi->GetRawBuffer(state.buffer, &state.bufferAddress);
            state.bufferSlot = state.rhi->GetBindlessIndex(state.buffer.id);
        }

        const auto blp = Build4x4BgraBlp2();
        if (state.rhi->UploadBlp2Image(blp.data(), static_cast<uint32_t>(blp.size()), "ConsumerTestBlp", &state.blpImage,
                                       &state.blpSlot))
        {
            void* view  = nullptr;
            void* image = state.rhi->GetRawImage(state.blpImage, &view);
            if (image && view && state.blpSlot != WXL_RHI_INVALID_BINDLESS) state.blpOk = 1u;
        }
    }

    void __cdecl OnPrepareHook(void* user, const WXL_VkFrameContext* context)
    {
        auto* state = static_cast<ConsumerState*>(user);
        if (!state || !context) return;
        MakeResources(*state);
        state->prepareCalls.fetch_add(1u, std::memory_order_release);
    }

    void __cdecl OnOpaqueHook(void* user, const WXL_VkFrameContext* context)
    {
        auto* state = static_cast<ConsumerState*>(user);
        if (!state || !context) return;
        state->lastFrame.store(context->frameIndex, std::memory_order_relaxed);
        state->lastWidth.store(context->width, std::memory_order_relaxed);
        state->lastHeight.store(context->height, std::memory_order_relaxed);
        if (context->commandBuffer && context->vkDevice && context->volkDeviceTable)
            state->sawCmdAndDevice.store(1u, std::memory_order_relaxed);

        bool  clear = false;
        float rgba[4]{};
        {
            std::lock_guard guard(state->clearLock);
            clear = state->clearArmed;
            std::memcpy(rgba, state->clearRgba, sizeof(rgba));
        }
        if (clear && context->commandBuffer && context->volkDeviceTable)
        {
            const WXL_RhiImageHandle hdr   = state->frame->GetSharedTarget(WXL_FRAME_TARGET_HDR_COLOR);
            const auto               image = static_cast<VkImage>(state->rhi->GetRawImage(hdr, nullptr));
            if (image != VK_NULL_HANDLE)
            {
                state->frame->TransitionTarget(context->commandBuffer, WXL_FRAME_TARGET_HDR_COLOR, WXL_FRAME_USE_TRANSFER_DST);
                const auto*                   vk = static_cast<const VolkDeviceTable*>(context->volkDeviceTable);
                const VkClearColorValue       colour{ { rgba[0], rgba[1], rgba[2], rgba[3] } };
                const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
                vk->vkCmdClearColorImage(static_cast<VkCommandBuffer>(context->commandBuffer), image,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &colour, 1u, &range);
            }
        }
        state->hookCalls.fetch_add(1u, std::memory_order_release);
    }

    void __cdecl OnPostProcessHook(void* user, const WXL_VkFrameContext* context)
    {
        auto* state = static_cast<ConsumerState*>(user);
        if (!state || !context || !context->commandBuffer) return;
        state->frame->TransitionTarget(context->commandBuffer, WXL_FRAME_TARGET_HDR_COLOR, WXL_FRAME_USE_READ_SAMPLED_FRAG);
        state->frame->TransitionTarget(context->commandBuffer, WXL_FRAME_TARGET_PRESENT_OUTPUT, WXL_FRAME_USE_WRITE_COLOR);
        state->postHookCalls.fetch_add(1u, std::memory_order_release);
    }

    void __cdecl OnQuery(void* user, uint16_t, const void*, uint32_t)
    {
        auto*                   state = static_cast<ConsumerState*>(user);
        consumer::ConsumerReply reply{};
        reply.hasVulkanService = state->vk ? 1u : 0u;
        reply.hasRhiService    = state->rhi ? 1u : 0u;
        reply.hasFrameService  = state->frame ? 1u : 0u;
        reply.badVersionNull   = state->badVersionNull ? 1u : 0u;
        reply.adapterOk        = state->adapterOk ? 1u : 0u;
        {
            std::lock_guard guard(state->resourcesLock);
            reply.nativeHandlesOk     = state->nativeHandlesOk;
            reply.bufferOk            = state->buffer.id != 0ull ? 1u : 0u;
            reply.bufferDeviceAddress = state->bufferAddress;
            reply.bufferBindlessSlot  = state->bufferSlot;
            reply.blpOk               = state->blpOk;
            reply.blpBindlessSlot     = state->blpSlot;
        }
        reply.hookCalls       = state->hookCalls.load(std::memory_order_acquire);
        reply.prepareCalls    = state->prepareCalls.load(std::memory_order_acquire);
        reply.postHookCalls   = state->postHookCalls.load(std::memory_order_acquire);
        reply.lastFrame       = state->lastFrame.load(std::memory_order_relaxed);
        reply.lastWidth       = state->lastWidth.load(std::memory_order_relaxed);
        reply.lastHeight      = state->lastHeight.load(std::memory_order_relaxed);
        reply.sawCmdAndDevice = state->sawCmdAndDevice.load(std::memory_order_relaxed);
        // The GPU read again: the probe may have ended after OnStart.
        state->adapter.structSize = sizeof(state->adapter);
        reply.adapterOk           = state->vk && state->vk->GetAdapterInfo(&state->adapter) ? 1u : 0u;
        reply.floorMet            = state->adapter.floorMet;
        std::memcpy(reply.adapterName, state->adapter.name, sizeof(reply.adapterName));
        if (state->vk)
        {
            reply.sessionActive = state->vk->IsSessionActive() ? 1u : 0u;
            reply.hookCount     = state->vk->GetHookCount(WXL_VK_HOST_POINT_OPAQUE);
            reply.gammaLevel    = state->vk->GetGammaLevel();
        }
        if (state->frame)
        {
            reply.sharedHdrValid = state->frame->GetSharedTarget(WXL_FRAME_TARGET_HDR_COLOR).id != 0ull ? 1u : 0u;
            state->frame->GetTargetExtent(WXL_FRAME_TARGET_HDR_COLOR, &reply.sharedWidth, &reply.sharedHeight);
            reply.postClaimed = state->frame->IsPostProcessClaimed() ? 1u : 0u;
            WXL_FrameStats stats{};
            stats.structSize = sizeof(stats);
            if (state->frame->GetLastFrameStats(&stats))
            {
                reply.executedFrames        = stats.executedFrames;
                reply.neutralFallbackRuns   = stats.neutralFallbackRuns;
                reply.lastTimelineCompleted = stats.lastTimelineCompleted;
            }
        }
        state->host->PostToTerminal(consumer::kMessageReply, &reply, sizeof(reply));
    }

    void __cdecl OnClaimPost(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*    state = static_cast<ConsumerState*>(user);
        uint32_t claim = 0u;
        if (payload && bytes >= sizeof(claim)) std::memcpy(&claim, payload, sizeof(claim));
        if (!state->frame) return;
        if (claim)
            state->frame->ClaimPostProcessPresent(consumer::kPluginName);
        else
            state->frame->ReleasePostProcessPresent(consumer::kPluginName);
    }

    void __cdecl OnClear(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*           state = static_cast<ConsumerState*>(user);
        std::lock_guard guard(state->clearLock);
        state->clearArmed = payload && bytes >= sizeof(state->clearRgba);
        if (state->clearArmed) std::memcpy(state->clearRgba, payload, sizeof(state->clearRgba));
    }

    int __cdecl OnStart(void* user)
    {
        auto* state = static_cast<ConsumerState*>(user);
        state->vk   = static_cast<const WXL_VulkanHostApi*>(state->host->GetService(WXL_VULKAN_HOST_API_NAME, WXL_VULKAN_HOST_API_VERSION));
        state->rhi  = static_cast<const WXL_VulkanRhiApi*>(state->host->GetService(WXL_VULKAN_RHI_API_NAME, WXL_VULKAN_RHI_API_VERSION));
        state->frame =
            static_cast<const WXL_VulkanFrameApi*>(state->host->GetService(WXL_VULKAN_FRAME_API_NAME, WXL_VULKAN_FRAME_API_VERSION));
        state->badVersionNull = state->host->GetService(WXL_VULKAN_HOST_API_NAME, WXL_VULKAN_HOST_API_VERSION + 99u) == nullptr;
        if (!state->vk || !state->rhi || !state->frame)
        {
            state->host->Log(WXL_HOST_LOG_INFO, consumer::kPluginName, "the Vulkan plugin's services are not published");
            return 0;
        }
        state->adapter.structSize = sizeof(state->adapter);
        state->adapterOk          = state->vk->GetAdapterInfo(&state->adapter);

        const WXL_VkRenderHookDesc prepare{ sizeof(WXL_VkRenderHookDesc), WXL_VK_HOST_POINT_PREPARE, 100u, 0u, "consumer.prepare",
                                            state, &OnPrepareHook };
        const WXL_VkRenderHookDesc opaque{ sizeof(WXL_VkRenderHookDesc), WXL_VK_HOST_POINT_OPAQUE, 100u, 0u, "consumer.opaque",
                                           state, &OnOpaqueHook };
        const WXL_VkRenderHookDesc post{ sizeof(WXL_VkRenderHookDesc), WXL_VK_HOST_POINT_POST_PROCESS, 100u, 0u, "consumer.post",
                                         state, &OnPostProcessHook };
        if (!state->vk->RegisterRenderHook(&prepare) || !state->vk->RegisterRenderHook(&opaque) || !state->vk->RegisterRenderHook(&post))
            return 0;
        return state->host->RegisterMessage(consumer::kMessageQuery, &OnQuery, state) &&
                       state->host->RegisterMessage(consumer::kMessageClaimPost, &OnClaimPost, state) &&
                       state->host->RegisterMessage(consumer::kMessageClear, &OnClear, state)
                   ? 1
                   : 0;
    }

    void __cdecl OnStop(void* user)
    {
        auto* state = static_cast<ConsumerState*>(user);
        if (state->rhi)
        {
            // Stale once their session ended: the calls then do nothing.
            if (state->buffer.id) state->rhi->DestroyBuffer(state->buffer);
            if (state->blpImage.id) state->rhi->DestroyImage(state->blpImage);
        }
        if (state->frame) state->frame->ReleasePostProcessPresent(consumer::kPluginName);
        if (state->vk)
        {
            state->vk->UnregisterRenderHook(WXL_VK_HOST_POINT_PREPARE, "consumer.prepare");
            state->vk->UnregisterRenderHook(WXL_VK_HOST_POINT_OPAQUE, "consumer.opaque");
            state->vk->UnregisterRenderHook(WXL_VK_HOST_POINT_POST_PROCESS, "consumer.post");
        }
    }
}

extern "C" __declspec(dllexport) int __cdecl WXL_HostPluginEntry(const WXL_HostApi* host, WXL_HostPluginDesc* outDesc)
{
    if (!host || host->apiVersion != WXL_HOST_PLUGIN_API_VERSION || !outDesc) return 0;
    g_state.host = host;
    // After the Vulkan plugin (order 300), whose OnStart publishes the services.
    outDesc->name    = wxl::vulkan::tests::consumer::kPluginName;
    outDesc->order   = 400u;
    outDesc->user    = &g_state;
    outDesc->OnStart = &OnStart;
    outDesc->OnStop  = &OnStop;
    return 1;
}
