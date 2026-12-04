/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The C ABI the Vulkan plugin (wxl-host-vulkan64.dll) publishes inside the host under "wxl.host.rhi": GPU buffers and
 * images on the switch session's device, with the native handles for plugins that record their own Vulkan commands.
 *
 * Published when the plugin starts with Vulkan selected (Render.VulkanBackend). The device exists only while a switch
 * session runs (wxl.host.vulkan IsSessionActive): outside one, creation fails (handle 0), GetNativeHandles returns 0,
 * and when a session ends every buffer, image and bindless slot made through this table is destroyed, its handle
 * stale from then on. Destruction is deferred until the GPU is past the last frame that may use the resource.
 * Uploads are queued and recorded at the next frame's beginning, before the PREPARE hooks.
 *
 * Bindless: one descriptor set of the plugin's own (set 0 of bindlessPipelineLayout): binding 0 the sampled images,
 * binding 1 the samplers, 128 bytes of push constants. There is no storage image or storage buffer binding: a shader
 * reads a buffer by its device address (GetRawBuffer), and WXL_RHI_BINDLESS_STORAGE_IMAGE / _STORAGE_BUFFER give no
 * slot (GetBindlessIndex returns WXL_RHI_INVALID_BINDLESS). */

#ifndef WXL_VULKAN_RHI_API_H
#define WXL_VULKAN_RHI_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WXL_VULKAN_RHI_API_NAME    "wxl.host.rhi"
#define WXL_VULKAN_RHI_API_VERSION 1u
#define WXL_RHI_INVALID_BINDLESS   0xFFFFFFFFu

/** Opaque generational GPU buffer handle (0 = invalid). */
typedef struct WXL_RhiBufferHandle { uint64_t id; } WXL_RhiBufferHandle;

/** Opaque generational GPU image handle (0 = invalid). */
typedef struct WXL_RhiImageHandle { uint64_t id; } WXL_RhiImageHandle;

/** Opaque GPU sampler handle (0 = invalid). */
typedef struct WXL_RhiSamplerHandle { uint64_t id; } WXL_RhiSamplerHandle;

typedef uint32_t WXL_RhiBindlessIndex;

/** Buffer usage flags (combinable bitmask). Every buffer also has a device address. */
typedef enum WXL_RhiBufferUsageFlags
{
    WXL_RHI_BUFFER_VERTEX       = 1u << 0,
    WXL_RHI_BUFFER_INDEX        = 1u << 1,
    WXL_RHI_BUFFER_UNIFORM      = 1u << 2,
    WXL_RHI_BUFFER_STORAGE      = 1u << 3,
    WXL_RHI_BUFFER_INDIRECT     = 1u << 4,
    WXL_RHI_BUFFER_TRANSFER_SRC = 1u << 5,
    WXL_RHI_BUFFER_TRANSFER_DST = 1u << 6
} WXL_RhiBufferUsageFlags;

/** Allocation placement hint. */
typedef enum WXL_RhiMemoryUsage
{
    WXL_RHI_MEMORY_GPU_ONLY   = 0,
    WXL_RHI_MEMORY_CPU_TO_GPU = 1,
    WXL_RHI_MEMORY_GPU_TO_CPU = 2
} WXL_RhiMemoryUsage;

/** Image usage flags (combinable bitmask). */
typedef enum WXL_RhiImageUsageFlags
{
    WXL_RHI_IMAGE_SAMPLED          = 1u << 0,
    WXL_RHI_IMAGE_COLOR_ATTACHMENT = 1u << 1,
    WXL_RHI_IMAGE_DEPTH_STENCIL    = 1u << 2,
    WXL_RHI_IMAGE_STORAGE          = 1u << 3,
    WXL_RHI_IMAGE_TRANSFER_SRC     = 1u << 4,
    WXL_RHI_IMAGE_TRANSFER_DST     = 1u << 5
} WXL_RhiImageUsageFlags;

/** Bindless registration flags (only SAMPLED_IMAGE gives a slot, see above). */
typedef enum WXL_RhiBindlessFlags
{
    WXL_RHI_BINDLESS_NONE           = 0u,
    WXL_RHI_BINDLESS_SAMPLED_IMAGE  = 1u << 0,
    WXL_RHI_BINDLESS_STORAGE_IMAGE  = 1u << 1,
    WXL_RHI_BINDLESS_STORAGE_BUFFER = 1u << 2
} WXL_RhiBindlessFlags;

/** Stock sampler presets, in the samplers' binding (1). */
typedef enum WXL_RhiStockSampler
{
    WXL_RHI_SAMPLER_LINEAR_CLAMP   = 0,
    WXL_RHI_SAMPLER_LINEAR_REPEAT  = 1,
    WXL_RHI_SAMPLER_NEAREST_CLAMP  = 2,
    WXL_RHI_SAMPLER_NEAREST_REPEAT = 3,
    WXL_RHI_SAMPLER_ANISO16_REPEAT = 4,
    WXL_RHI_SAMPLER_SHADOW_COMPARE = 5,
    WXL_RHI_SAMPLER_COUNT          = 6
} WXL_RhiStockSampler;

/** Read-only Vulkan 1.3 and VMA handles of the session's device. graphicsQueue is the queue the session submits to
 *  from its own thread: a plugin that submits to it must do so only from a render hook. */
typedef struct WXL_RhiNativeHandles
{
    uint32_t    structSize;
    uint32_t    graphicsQueueFamily;
    void*       vkInstance;
    void*       vkPhysicalDevice;
    void*       vkDevice;
    const void* volkDeviceTable;
    void*       vmaAllocator;
    void*       graphicsQueue;
    void*       bindlessSetLayout;
    void*       bindlessPipelineLayout;
    void*       bindlessSet;
} WXL_RhiNativeHandles;

typedef struct WXL_RhiBufferDesc
{
    uint32_t    structSize;
    uint32_t    usageFlags;    /**< WXL_RhiBufferUsageFlags */
    uint64_t    byteSize;
    uint32_t    memoryUsage;   /**< WXL_RhiMemoryUsage */
    uint32_t    bindlessFlags; /**< WXL_RhiBindlessFlags */
    const char* debugName;
} WXL_RhiBufferDesc;

typedef struct WXL_RhiImageDesc
{
    uint32_t    structSize;
    uint32_t    width;
    uint32_t    height;
    uint32_t    depth;
    uint32_t    mipLevels;
    uint32_t    arrayLayers;
    uint32_t    vkFormat;      /**< VkFormat value */
    uint32_t    usageFlags;    /**< WXL_RhiImageUsageFlags */
    uint32_t    sampleCount;   /**< 1, 2, 4, or 8 */
    uint32_t    bindlessFlags; /**< WXL_RhiBindlessFlags */
    uint32_t    reserved;
    const char* debugName;
} WXL_RhiImageDesc;

/** The staging figures count the bytes of uploads queued and not yet released (each upload has a staging buffer of
 *  its own: stagingCapacityBytes is 0). */
typedef struct WXL_RhiMemoryStats
{
    uint32_t structSize;
    uint32_t liveBuffers;
    uint32_t liveImages;
    uint32_t retiredPending;
    uint64_t allocatedBytes;
    uint64_t stagingUsedBytes;
    uint64_t stagingHighWaterBytes;
    uint64_t stagingCapacityBytes;
} WXL_RhiMemoryStats;

/** Service table published under WXL_VULKAN_RHI_API_NAME v1. */
typedef struct WXL_VulkanRhiApi
{
    uint32_t structSize;
    uint32_t apiVersion;

    int (__cdecl* GetNativeHandles)(WXL_RhiNativeHandles* outHandles);

    WXL_RhiBufferHandle (__cdecl* CreateBuffer)(const WXL_RhiBufferDesc* desc);
    void (__cdecl* DestroyBuffer)(WXL_RhiBufferHandle handle);

    WXL_RhiImageHandle (__cdecl* CreateImage)(const WXL_RhiImageDesc* desc);
    void (__cdecl* DestroyImage)(WXL_RhiImageHandle handle);

    void* (__cdecl* GetRawBuffer)(WXL_RhiBufferHandle handle, uint64_t* outDeviceAddress);
    void* (__cdecl* GetRawImage)(WXL_RhiImageHandle handle, void** outDefaultView);

    WXL_RhiBindlessIndex (__cdecl* GetBindlessIndex)(uint64_t resourceHandleId);
    WXL_RhiSamplerHandle (__cdecl* GetStockSampler)(uint32_t samplerPreset, WXL_RhiBindlessIndex* outBindless);

    int (__cdecl* UploadBuffer)(WXL_RhiBufferHandle dst, uint64_t dstOffset, const void* src, uint64_t byteSize);
    int (__cdecl* UploadBlp2Image)(const void* blpBytes, uint32_t blpByteSize, const char* debugName,
                                   WXL_RhiImageHandle* outImage, WXL_RhiBindlessIndex* outBindless);

    void (__cdecl* GetMemoryStats)(WXL_RhiMemoryStats* outStats);
} WXL_VulkanRhiApi;

#ifdef __cplusplus
}
#endif

#endif /* WXL_VULKAN_RHI_API_H */
