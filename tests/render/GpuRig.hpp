// What the render tests that draw share: a log sink that counts warnings and errors, an image barrier,
// the dynamic state every pipeline of the core asks for, and the triangle of Triangle.hlsl.
#pragma once

#include "kTrianglePs.hpp"
#include "kTriangleVs.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"

#include <cstdio>
#include <cstring>

namespace wxl::vulkan::render::test {

    struct Counters {
        uint32_t errors = 0;
        uint32_t warnings = 0;
        bool quiet = false; ///< info lines not printed
    };

    inline void Print(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<Counters*>(user);
        counters->errors += level == LogLevel::Error;
        counters->warnings += level == LogLevel::Warning;

        if (level == LogLevel::Info && counters->quiet) {
            return;
        }

        const char* prefix = level == LogLevel::Error ? "error: " : level == LogLevel::Warning ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    inline void Barrier(const VolkDeviceTable& vk, VkCommandBuffer commands, VkImage image, VkImageLayout from, VkImageLayout to,
                        VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = srcStage;
        barrier.srcAccessMask = srcAccess;
        barrier.dstStageMask = dstStage;
        barrier.dstAccessMask = dstAccess;
        barrier.oldLayout = from;
        barrier.newLayout = to;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vk.vkCmdPipelineBarrier2(commands, &dependency);
    }

    struct TrianglePush {
        uint64_t vertices;
        uint32_t textureSlot;
        uint32_t samplerSlot;
        float tint[4];
    };
    static_assert(sizeof(TrianglePush) == 32, "Triangle.hlsl's push constants");

    inline core::GraphicsPipelineDesc TrianglePipeline(VkFormat format) {
        core::GraphicsPipelineDesc desc;
        desc.vertex = { kTriangleVs, sizeof(kTriangleVs), "VsMain" };
        desc.fragment = { kTrianglePs, sizeof(kTrianglePs), "PsMain" };
        desc.colorFormats[0] = format;
        desc.name = "render test triangle";
        return desc;
    }

    /// Clears @p view (in COLOR_ATTACHMENT_OPTIMAL) and draws one triangle that covers all of it: textured through
    /// @p textureSlot (kNoSlot for the tint alone) and tinted by @p tint.
    inline bool DrawFull(const VolkDeviceTable& vk, core::FrameSlot& slot, core::Pipelines& pipelines, const core::Bindless& bindless, VkImageView view,
                         VkFormat format, uint32_t width, uint32_t height, uint32_t textureSlot, uint32_t samplerSlot, const float (&tint)[4]) {
        VkCommandBuffer commands = slot.commands;
        VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color.imageView = view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        rendering.renderArea = { { 0, 0 }, { width, height } };
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        vk.vkCmdBeginRendering(commands, &rendering);

        const VkViewport viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        const VkRect2D scissor = { { 0, 0 }, { width, height } };
        vk.vkCmdSetViewport(commands, 0, 1, &viewport);
        vk.vkCmdSetScissor(commands, 0, 1, &scissor);
        vk.vkCmdSetCullMode(commands, VK_CULL_MODE_NONE);
        vk.vkCmdSetFrontFace(commands, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        vk.vkCmdSetPrimitiveTopology(commands, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        vk.vkCmdSetDepthTestEnable(commands, VK_FALSE);
        vk.vkCmdSetDepthWriteEnable(commands, VK_FALSE);
        vk.vkCmdSetDepthCompareOp(commands, VK_COMPARE_OP_ALWAYS);
        vk.vkCmdSetDepthBiasEnable(commands, VK_FALSE);
        vk.vkCmdSetDepthBias(commands, 0.0f, 0.0f, 0.0f);
        const float constants[4] = {};
        vk.vkCmdSetBlendConstants(commands, constants);
        vk.vkCmdSetStencilTestEnable(commands, VK_FALSE);
        vk.vkCmdSetStencilOp(commands, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
        vk.vkCmdSetStencilWriteMask(commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
        vk.vkCmdSetStencilReference(commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);

        const VkPipeline pipeline = pipelines.Get(TrianglePipeline(format));

        if (pipeline) {
            // One triangle over the whole target: (-1,-1), (3,-1), (-1,3); uv 0..1 across the target.
            const float corners[3][4] = { { -1.0f, -1.0f, 0.0f, 0.0f }, { 3.0f, -1.0f, 2.0f, 0.0f }, { -1.0f, 3.0f, 0.0f, 2.0f } };
            core::RingSpan vertices = slot.constants->Allocate(sizeof(corners));

            if (!vertices.data) {
                vk.vkCmdEndRendering(commands);
                return false;
            }

            std::memcpy(vertices.data, corners, sizeof(corners));
            TrianglePush push = { vertices.address, textureSlot, samplerSlot, { tint[0], tint[1], tint[2], tint[3] } };
            vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            bindless.Bind(commands);
            vk.vkCmdPushConstants(commands, bindless.PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            vk.vkCmdDraw(commands, 3, 1, 0, 0);
        }

        vk.vkCmdEndRendering(commands);
        return pipeline != VK_NULL_HANDLE;
    }

} // namespace wxl::vulkan::render::test
