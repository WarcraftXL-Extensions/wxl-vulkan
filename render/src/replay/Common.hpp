// Small helpers shared by every file of the replay executor: the clock, the GX color words, and the two barriers the
// executor writes everywhere. Used by the live switch session and by wxl-vulkan-gx-replay alike.

#pragma once

#include <windows.h>

#include <chrono>
#include <cstdint>
#include <cstring>

#include "wxl/host/capture/Format.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::replay {

    namespace cap = wxl::host::capture;

    inline double NowUs() {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
    }

    inline void UnpackColor(uint32_t argb, shaders::float4& out) {
        out.x = static_cast<float>((argb >> 16) & 0xFFu) / 255.0f;
        out.y = static_cast<float>((argb >> 8) & 0xFFu) / 255.0f;
        out.z = static_cast<float>(argb & 0xFFu) / 255.0f;
        out.w = static_cast<float>((argb >> 24) & 0xFFu) / 255.0f;
    }

    inline void UnpackColor(uint32_t argb, float out[4]) {
        out[0] = static_cast<float>((argb >> 16) & 0xFFu) / 255.0f;
        out[1] = static_cast<float>((argb >> 8) & 0xFFu) / 255.0f;
        out[2] = static_cast<float>(argb & 0xFFu) / 255.0f;
        out[3] = static_cast<float>((argb >> 24) & 0xFFu) / 255.0f;
    }

    inline float BitsToFloat(uint32_t u) {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    inline void ImageBarrier(const VolkDeviceTable& vk, VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                      VkImageLayout oldLayout, VkImageLayout newLayout, VkPipelineStageFlags2 srcStage,
                      VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                      uint32_t mips = 1, uint32_t layers = 1, uint32_t baseMip = 0, uint32_t baseLayer = 0) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask        = srcStage;
        b.srcAccessMask       = srcAccess;
        b.dstStageMask        = dstStage;
        b.dstAccessMask       = dstAccess;
        b.oldLayout           = oldLayout;
        b.newLayout           = newLayout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image               = image;
        b.subresourceRange    = { aspect, baseMip, mips, baseLayer, layers };
        VkDependencyInfo dep  = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers    = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

    inline void BufferTransferBarrier(const VolkDeviceTable& vk, VkCommandBuffer cmd) {
        VkMemoryBarrier2 b = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        b.srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask  = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
        b.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace wxl::vulkan::render::replay
