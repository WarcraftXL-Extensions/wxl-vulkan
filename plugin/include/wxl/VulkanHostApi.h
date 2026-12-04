/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The C ABI the Vulkan plugin (wxl-host-vulkan64.dll) publishes inside the host under "wxl.host.vulkan", for the x64
 * plugins that render into the switch's frames: the GPU the probe chose, whether a session runs, and the render hooks.
 *
 * The table is published from the plugin's OnStart (plugin order 300) when it starts with Vulkan selected or the probe
 * asked (Render.VulkanBackend, Render.Probe): a plugin that reads it in its own OnStart is ordered after. Its functions
 * may be called from any thread. A Vulkan device exists only while a switch session runs
 * (IsSessionActive): the hooks are called on the session's thread, inside its frames, and never between sessions. */

#ifndef WXL_VULKAN_HOST_API_H
#define WXL_VULKAN_HOST_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WXL_VULKAN_HOST_API_NAME    "wxl.host.vulkan"
#define WXL_VULKAN_HOST_API_VERSION 1u

/** Render insertion points inside a frame. PREPARE runs where the frame begins, before the game's stream is replayed;
 *  the others run after the stream's last pass, in this order: SHADOW_CASTERS, OPAQUE, AFTER_OPAQUE, TRANSPARENT,
 *  POST_PROCESS (only while a plugin claims it, wxl.host.frame), UI. */
typedef enum WXL_VkHostRenderPoint
{
    /** Pre-pass compute or culling work outside any render pass. */
    WXL_VK_HOST_POINT_PREPARE = 0,
    /** Primary opaque geometry. */
    WXL_VK_HOST_POINT_OPAQUE = 1,
    /** Depth-only shadow casters. */
    WXL_VK_HOST_POINT_SHADOW_CASTERS = 2,
    /** Screen-space or volumetric work after the opaque world (depth available). */
    WXL_VK_HOST_POINT_AFTER_OPAQUE = 3,
    /** Sorted blended geometry before post-processing. */
    WXL_VK_HOST_POINT_TRANSPARENT = 4,
    /** Full-screen post-processing into the present target, owned by the plugin that claims it (wxl.host.frame);
     *  unclaimed, the HDR target is copied into the present target as it is. */
    WXL_VK_HOST_POINT_POST_PROCESS = 5,
    /** Final overlay onto the present target. */
    WXL_VK_HOST_POINT_UI = 6,
    /** Number of insertion points. */
    WXL_VK_HOST_POINT_COUNT = 7
} WXL_VkHostRenderPoint;

/** The GPU the probe chose. */
typedef struct WXL_VkHostAdapterInfo
{
    uint32_t structSize;
    uint32_t floorMet;
    uint32_t keyedMutex;
    uint32_t externalMemoryWin32;
    uint32_t vendorId;
    uint32_t deviceId;
    uint32_t apiVersion;
    uint32_t driverVersion;  /**< 0: the probe does not keep it (the driver's text is in the host's log) */
    uint32_t luidValid;
    uint8_t  deviceLuid[8];
    char     name[128];
} WXL_VkHostAdapterInfo;

/** What a render hook is given. */
typedef struct WXL_VkFrameContext
{
    uint32_t structSize;
    uint32_t frameIndex;      /**< the client's frame number; at PREPARE, the session's count of frames begun */
    uint32_t frameSlot;
    uint32_t width;
    uint32_t height;
    uint32_t point;
    uint32_t cascadeIndex;
    uint32_t reserved;
    void*       commandBuffer;   /**< VkCommandBuffer, recording, outside any render pass. */
    void*       renderPass;      /**< NULL: dynamic rendering. */
    void*       vkDevice;        /**< VkDevice of the session. */
    const void* volkDeviceTable; /**< const VolkDeviceTable* of that device. */
} WXL_VkFrameContext;

/** Render hook callback invoked when the frame reaches the hook's insertion point. */
typedef void (__cdecl* WXL_VkRenderHookFn)(void* user, const WXL_VkFrameContext* context);

/** Registration descriptor passed to RegisterRenderHook. */
typedef struct WXL_VkRenderHookDesc
{
    uint32_t           structSize;
    uint32_t           point;    /**< WXL_VkHostRenderPoint */
    uint32_t           order;    /**< Ascending execution order within the point. */
    uint32_t           reserved;
    const char*        name;     /**< Stable hook identifier, unique within its point. */
    void*              user;
    WXL_VkRenderHookFn Callback;
} WXL_VkRenderHookDesc;

/** Service table published under WXL_VULKAN_HOST_API_NAME v1. */
typedef struct WXL_VulkanHostApi
{
    uint32_t structSize;
    uint32_t apiVersion;

    /** Fills outInfo with the GPU the probe chose. Returns 1 when one meets the floor, 0 otherwise (also while the
     *  probe still runs). */
    int (__cdecl* GetAdapterInfo)(WXL_VkHostAdapterInfo* outInfo);

    /** Returns 1 while a switch session runs (a Vulkan device exists), 0 otherwise. */
    int (__cdecl* IsSessionActive)(void);

    /** Registers a hook at an insertion point. Returns 1 on success, 0 on a duplicate name or invalid arguments. */
    int (__cdecl* RegisterRenderHook)(const WXL_VkRenderHookDesc* desc);

    /** Unregisters the hook of that point and name. Returns 1 if removed, 0 if not found. */
    int (__cdecl* UnregisterRenderHook)(uint32_t point, const char* name);

    /** Returns the count of hooks at the point, or across all points when point >= WXL_VK_HOST_POINT_COUNT. */
    uint32_t (__cdecl* GetHookCount)(uint32_t point);

    /** Returns the client's gamma level: 1.0, the level does not reach the x64 side. */
    float (__cdecl* GetGammaLevel)(void);
} WXL_VulkanHostApi;

#ifdef __cplusplus
}
#endif

#endif /* WXL_VULKAN_HOST_API_H */
