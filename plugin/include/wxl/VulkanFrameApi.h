/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The C ABI the Vulkan plugin (wxl-host-vulkan64.dll) publishes inside the host under "wxl.host.frame": the shared
 * screen-space targets the render hooks draw into, their barriers, and who owns the post-process point.
 *
 * Published with wxl.host.rhi. The targets are images of wxl.host.rhi at the session's size, made at the first frame
 * of a session in which a hook is registered or the post-process point is claimed, and made again after a resize.
 * They are the plugins' own: the game's image (the replayed stream's back buffer) is neither one of them nor composed
 * with them. */

#ifndef WXL_VULKAN_FRAME_API_H
#define WXL_VULKAN_FRAME_API_H

#include "wxl/VulkanRhiApi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WXL_VULKAN_FRAME_API_NAME    "wxl.host.frame"
#define WXL_VULKAN_FRAME_API_VERSION 1u

/** The shared screen-space targets. */
typedef enum WXL_FrameTargetKind
{
    WXL_FRAME_TARGET_HDR_COLOR      = 0, /**< R16G16B16A16_SFLOAT scene color, cleared to opaque black each frame */
    WXL_FRAME_TARGET_DEPTH_STENCIL  = 1, /**< D32_SFLOAT_S8_UINT depth and stencil */
    WXL_FRAME_TARGET_VIEW_NORMALS   = 2, /**< A2B10G10R10_UNORM view-space normals */
    WXL_FRAME_TARGET_PRESENT_OUTPUT = 3, /**< B8G8R8A8_UNORM SDR output */
    WXL_FRAME_TARGET_COUNT          = 4
} WXL_FrameTargetKind;

/** Logical usage passed to TransitionTarget (layout, stage and access of synchronization2). */
typedef enum WXL_FrameResourceUse
{
    WXL_FRAME_USE_UNDEFINED            = 0,
    WXL_FRAME_USE_WRITE_COLOR          = 1,
    WXL_FRAME_USE_WRITE_DEPTH          = 2,
    WXL_FRAME_USE_READ_SAMPLED_FRAG    = 3,
    WXL_FRAME_USE_READ_SAMPLED_COMPUTE = 4,
    WXL_FRAME_USE_STORAGE_COMPUTE      = 5,
    WXL_FRAME_USE_TRANSFER_SRC         = 6,
    WXL_FRAME_USE_TRANSFER_DST         = 7
} WXL_FrameResourceUse;

/** The frames' figures (executedFrames counts the frames of the sessions, with or without hooks). */
typedef struct WXL_FrameStats
{
    uint32_t structSize;
    uint32_t lastFrameIndex;
    uint32_t width;
    uint32_t height;
    uint32_t postProcessClaimed;
    uint64_t executedFrames;
    uint64_t neutralFallbackRuns;
    uint64_t lastTimelineSubmitted;
    uint64_t lastTimelineCompleted;
} WXL_FrameStats;

/** Service table published under WXL_VULKAN_FRAME_API_NAME v1. */
typedef struct WXL_VulkanFrameApi
{
    uint32_t structSize;
    uint32_t apiVersion;

    WXL_RhiImageHandle (__cdecl* GetSharedTarget)(uint32_t targetKind);
    WXL_RhiBindlessIndex (__cdecl* GetTargetBindlessIndex)(uint32_t targetKind);
    int (__cdecl* GetTargetExtent)(uint32_t targetKind, uint32_t* outWidth, uint32_t* outHeight);

    /** Records the barrier to resourceUse; from a render hook only, on its command buffer. */
    void (__cdecl* TransitionTarget)(void* cmdBuffer, uint32_t targetKind, uint32_t resourceUse);

    /**
     * Claims WXL_VK_HOST_POINT_POST_PROCESS -> WXL_FRAME_TARGET_PRESENT_OUTPUT for one plugin. While unclaimed, the
     * HDR target is copied into the present target as it is (neutralFallbackRuns).
     */
    int (__cdecl* ClaimPostProcessPresent)(const char* ownerPluginName);
    void (__cdecl* ReleasePostProcessPresent)(const char* ownerPluginName);
    int (__cdecl* IsPostProcessClaimed)(void);

    /** No-ops: kept for the table's layout. */
    void (__cdecl* BeginGpuZone)(void* cmdBuffer, const char* zoneName);
    void (__cdecl* EndGpuZone)(void* cmdBuffer);

    int (__cdecl* GetLastFrameStats)(WXL_FrameStats* outStats);
} WXL_VulkanFrameApi;

#ifdef __cplusplus
}
#endif

#endif /* WXL_VULKAN_FRAME_API_H */
