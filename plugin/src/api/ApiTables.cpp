// SPDX-License-Identifier: GPL-3.0-or-later
// The C tables of the plugin's services for other plugins (ApiTables.hpp).

#include "api/ApiTables.hpp"

#include "HostAccess.hpp"
#include "api/VulkanApis.hpp"

#include <atomic>
#include <utility>

namespace wxl::vulkan::plugin::api
{
    namespace
    {
        std::atomic<VulkanApis*> g_apis{ nullptr };

        VulkanApis* Apis() { return g_apis.load(std::memory_order_acquire); }

        // wxl.host.vulkan v1

        int __cdecl HostGetAdapterInfo(WXL_VkHostAdapterInfo* out)
        {
            if (!out || out->structSize < sizeof(WXL_VkHostAdapterInfo)) return 0;
            VulkanApis* apis = Apis();
            return apis && apis->AdapterInfo(*out) ? 1 : 0;
        }

        int __cdecl HostIsSessionActive()
        {
            VulkanApis* apis = Apis();
            return apis && apis->SessionActive() ? 1 : 0;
        }

        int __cdecl HostRegisterRenderHook(const WXL_VkRenderHookDesc* desc)
        {
            VulkanApis* apis = Apis();
            return apis && desc && apis->Hooks().Register(*desc) ? 1 : 0;
        }

        int __cdecl HostUnregisterRenderHook(uint32_t point, const char* name)
        {
            VulkanApis* apis = Apis();
            return apis && apis->Hooks().Unregister(point, name) ? 1 : 0;
        }

        uint32_t __cdecl HostGetHookCount(uint32_t point)
        {
            VulkanApis* apis = Apis();
            return apis ? apis->Hooks().Count(point) : 0u;
        }

        float __cdecl HostGetGammaLevel() { return 1.0f; }

        const WXL_VulkanHostApi kHostApi{
            sizeof(WXL_VulkanHostApi), WXL_VULKAN_HOST_API_VERSION, &HostGetAdapterInfo,   &HostIsSessionActive,
            &HostRegisterRenderHook,   &HostUnregisterRenderHook,   &HostGetHookCount,     &HostGetGammaLevel,
        };

        // wxl.host.rhi v1

        /// Runs @p fn on the session's resources, or returns @p none.
        template <class R, class Fn>
        R OnResources(R none, Fn&& fn)
        {
            VulkanApis* apis = Apis();
            return apis ? apis->WithResources(none, std::forward<Fn>(fn)) : none;
        }

        int __cdecl RhiGetNativeHandles(WXL_RhiNativeHandles* out)
        {
            if (!out || out->structSize < sizeof(WXL_RhiNativeHandles)) return 0;
            return OnResources(0, [out](Resources& r) {
                r.FillNativeHandles(*out);
                return 1;
            });
        }

        WXL_RhiBufferHandle __cdecl RhiCreateBuffer(const WXL_RhiBufferDesc* desc)
        {
            if (!desc) return { 0ull };
            return OnResources(WXL_RhiBufferHandle{ 0ull }, [desc](Resources& r) { return r.CreateBuffer(*desc); });
        }

        void __cdecl RhiDestroyBuffer(WXL_RhiBufferHandle handle)
        {
            OnResources(0, [handle](Resources& r) {
                r.DestroyBuffer(handle);
                return 0;
            });
        }

        WXL_RhiImageHandle __cdecl RhiCreateImage(const WXL_RhiImageDesc* desc)
        {
            if (!desc) return { 0ull };
            return OnResources(WXL_RhiImageHandle{ 0ull }, [desc](Resources& r) { return r.CreateImage(*desc); });
        }

        void __cdecl RhiDestroyImage(WXL_RhiImageHandle handle)
        {
            OnResources(0, [handle](Resources& r) {
                r.DestroyImage(handle);
                return 0;
            });
        }

        void* __cdecl RhiGetRawBuffer(WXL_RhiBufferHandle handle, uint64_t* outDeviceAddress)
        {
            if (outDeviceAddress) *outDeviceAddress = 0ull;
            return OnResources<void*>(nullptr, [&](Resources& r) { return r.GetRawBuffer(handle, outDeviceAddress); });
        }

        void* __cdecl RhiGetRawImage(WXL_RhiImageHandle handle, void** outDefaultView)
        {
            if (outDefaultView) *outDefaultView = nullptr;
            return OnResources<void*>(nullptr, [&](Resources& r) { return r.GetRawImage(handle, outDefaultView); });
        }

        WXL_RhiBindlessIndex __cdecl RhiGetBindlessIndex(uint64_t handleId)
        {
            return OnResources(WXL_RHI_INVALID_BINDLESS, [handleId](Resources& r) { return r.GetBindlessIndex(handleId); });
        }

        WXL_RhiSamplerHandle __cdecl RhiGetStockSampler(uint32_t preset, WXL_RhiBindlessIndex* outBindless)
        {
            if (outBindless) *outBindless = WXL_RHI_INVALID_BINDLESS;
            return OnResources(WXL_RhiSamplerHandle{ 0ull }, [&](Resources& r) { return r.GetStockSampler(preset, outBindless); });
        }

        int __cdecl RhiUploadBuffer(WXL_RhiBufferHandle dst, uint64_t dstOffset, const void* src, uint64_t byteSize)
        {
            return OnResources(0, [&](Resources& r) { return r.UploadBuffer(dst, dstOffset, src, byteSize) ? 1 : 0; });
        }

        int __cdecl RhiUploadBlp2Image(const void* bytes, uint32_t byteSize, const char* debugName, WXL_RhiImageHandle* outImage,
                                       WXL_RhiBindlessIndex* outBindless)
        {
            if (!outImage || !outBindless) return 0;
            *outImage    = { 0ull };
            *outBindless = WXL_RHI_INVALID_BINDLESS;
            return OnResources(0, [&](Resources& r) {
                return r.UploadBlp2Image(bytes, byteSize, debugName, *outImage, *outBindless) ? 1 : 0;
            });
        }

        void __cdecl RhiGetMemoryStats(WXL_RhiMemoryStats* out)
        {
            if (!out || out->structSize < sizeof(WXL_RhiMemoryStats)) return;
            const uint32_t size = out->structSize;
            *out                = {};
            out->structSize     = size;
            OnResources(0, [out](Resources& r) {
                r.FillMemoryStats(*out);
                return 0;
            });
        }

        const WXL_VulkanRhiApi kRhiApi{
            sizeof(WXL_VulkanRhiApi), WXL_VULKAN_RHI_API_VERSION, &RhiGetNativeHandles, &RhiCreateBuffer,     &RhiDestroyBuffer,
            &RhiCreateImage,          &RhiDestroyImage,           &RhiGetRawBuffer,     &RhiGetRawImage,      &RhiGetBindlessIndex,
            &RhiGetStockSampler,      &RhiUploadBuffer,           &RhiUploadBlp2Image,  &RhiGetMemoryStats,
        };

        // wxl.host.frame v1

        WXL_RhiImageHandle __cdecl FrameGetSharedTarget(uint32_t kind)
        {
            VulkanApis* apis = Apis();
            return apis ? apis->SharedTarget(kind) : WXL_RhiImageHandle{ 0ull };
        }

        WXL_RhiBindlessIndex __cdecl FrameGetTargetBindlessIndex(uint32_t kind)
        {
            VulkanApis* apis = Apis();
            return apis ? apis->TargetBindless(kind) : WXL_RHI_INVALID_BINDLESS;
        }

        int __cdecl FrameGetTargetExtent(uint32_t kind, uint32_t* outWidth, uint32_t* outHeight)
        {
            VulkanApis* apis = Apis();
            return apis && outWidth && outHeight && apis->TargetExtent(kind, *outWidth, *outHeight) ? 1 : 0;
        }

        void __cdecl FrameTransitionTarget(void* commands, uint32_t kind, uint32_t use)
        {
            if (VulkanApis* apis = Apis()) apis->TransitionTarget(static_cast<VkCommandBuffer>(commands), kind, use);
        }

        int __cdecl FrameClaimPostProcessPresent(const char* owner)
        {
            VulkanApis* apis = Apis();
            return apis && apis->ClaimPostProcess(owner) ? 1 : 0;
        }

        void __cdecl FrameReleasePostProcessPresent(const char* owner)
        {
            if (VulkanApis* apis = Apis()) apis->ReleasePostProcess(owner);
        }

        int __cdecl FrameIsPostProcessClaimed()
        {
            VulkanApis* apis = Apis();
            return apis && apis->PostProcessClaimed() ? 1 : 0;
        }

        void __cdecl FrameBeginGpuZone(void*, const char*) {}

        void __cdecl FrameEndGpuZone(void*) {}

        int __cdecl FrameGetLastStats(WXL_FrameStats* out)
        {
            VulkanApis* apis = Apis();
            if (!apis || !out || out->structSize < sizeof(WXL_FrameStats)) return 0;
            apis->Stats(*out);
            return 1;
        }

        const WXL_VulkanFrameApi kFrameApi{
            sizeof(WXL_VulkanFrameApi),     WXL_VULKAN_FRAME_API_VERSION, &FrameGetSharedTarget,         &FrameGetTargetBindlessIndex,
            &FrameGetTargetExtent,          &FrameTransitionTarget,       &FrameClaimPostProcessPresent, &FrameReleasePostProcessPresent,
            &FrameIsPostProcessClaimed,     &FrameBeginGpuZone,           &FrameEndGpuZone,              &FrameGetLastStats,
        };

        void PublishOne(const WXL_HostApi& host, const char* name, uint32_t version, const void* table)
        {
            if (!host.PublishService(name, version, table))
                Log::Info("render api: the host refused to publish {} v{}: other plugins will not find it", name, version);
        }
    }

    void Publish(const WXL_HostApi& host, VulkanApis& apis, bool withDevice)
    {
        g_apis.store(&apis, std::memory_order_release);
        PublishOne(host, WXL_VULKAN_HOST_API_NAME, WXL_VULKAN_HOST_API_VERSION, &kHostApi);
        if (!withDevice) return;
        PublishOne(host, WXL_VULKAN_RHI_API_NAME, WXL_VULKAN_RHI_API_VERSION, &kRhiApi);
        PublishOne(host, WXL_VULKAN_FRAME_API_NAME, WXL_VULKAN_FRAME_API_VERSION, &kFrameApi);
    }

    void Withdraw() { g_apis.store(nullptr, std::memory_order_release); }
}
