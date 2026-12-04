// The stream's copies: the current color target (or the backbuffer) copied or stretched into a texture, the ways the
// client captures its screen to a texture (the minimap, the portraits' composition).
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnCopy(uint64_t destId, const int32_t (&params)[8]) {
        m_report.copies++;
        m_gapBits |= kGapCopy;
        EndRendering();
        auto it = m_textures.find(destId);
        if (it == m_textures.end()) return true;

        VkImage srcImg = VK_NULL_HANDLE;
        VkImageLayout* srcLayout = nullptr;
        uint32_t srcW = m_report.width, srcH = m_report.height;
        if (m_currentColorTex == 0) {
            srcImg    = ActiveBackbuffer().handle;
            srcLayout = &ActiveBackbufferLayout();
        } else {
            auto sit = m_textures.find(m_currentColorTex);
            if (sit == m_textures.end()) return true;
            srcImg    = sit->second.image.handle;
            srcLayout = &sit->second.layout;
            srcW      = sit->second.record.width;
            srcH      = sit->second.record.height;
        }

        GpuTexture& dst = it->second;
        const auto& vk  = m_device->Vk();
        TransitionTexture(srcImg, VK_IMAGE_ASPECT_COLOR_BIT, *srcLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
        TransitionTexture(dst.image.handle, VK_IMAGE_ASPECT_COLOR_BIT, dst.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          dst.mipCount, dst.layerCount);

        const int32_t w = params[4] > 0 ? params[4] : static_cast<int32_t>(std::min(srcW, dst.record.width));
        const int32_t h = params[5] > 0 ? params[5] : static_cast<int32_t>(std::min(srcH, dst.record.height));
        const uint32_t level = params[6] >= 0 ? static_cast<uint32_t>(params[6]) : 0u;
        const uint32_t plane = params[7] >= 0 ? static_cast<uint32_t>(params[7]) : 0u;

        VkImageCopy region = {};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, m_currentColorPlane, 1 };
        region.srcOffset      = { (std::max)(params[2], 0), (std::max)(params[3], 0), 0 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level, plane, 1 };
        region.dstOffset      = { (std::max)(params[0], 0), (std::max)(params[1], 0), 0 };
        region.extent         = { static_cast<uint32_t>((std::max)(w, 1)), static_cast<uint32_t>((std::max)(h, 1)), 1 };
        {
            // A region outside either image is undefined in Vulkan (validation off in the game): said.
            const uint32_t dw = (std::max)(dst.record.width >> level, 1u), dh = (std::max)(dst.record.height >> level, 1u);
            if (level >= dst.mipCount || plane >= dst.layerCount || region.srcOffset.x + region.extent.width > srcW ||
                region.srcOffset.y + region.extent.height > srcH || region.dstOffset.x + region.extent.width > dw ||
                region.dstOffset.y + region.extent.height > dh)
                Suspect("a copy outside its images",
                        std::format("into texture {:#x} level {} of {} plane {} of {} ({}x{} there) from {} {}x{}: {}x{} from ({},{}) to ({},{})", destId,
                                    level, dst.mipCount, plane, dst.layerCount, dw, dh, m_currentColorTex ? "a target" : "the backbuffer", srcW,
                                    srcH, region.extent.width, region.extent.height, region.srcOffset.x, region.srcOffset.y, region.dstOffset.x,
                                    region.dstOffset.y));
        }
        Trail(core::TrailKind::Copy, static_cast<uint32_t>(destId), 0);
        vk.vkCmdCopyImage(m_slot->commands, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image.handle,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        TransitionTexture(dst.image.handle, VK_IMAGE_ASPECT_COLOR_BIT, dst.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          dst.mipCount, dst.layerCount);
        return true;
    }

    bool ReplayExecutor::OnStretch(uint64_t destId, const int32_t (&destRect)[4], const int32_t (&srcRect)[4],
                                   uint32_t level, uint32_t face) {
        m_report.stretches++;
        m_gapBits |= kGapCopy;
        EndRendering();
        auto it = m_textures.find(destId);
        if (it == m_textures.end()) return true;

        VkImage srcImg = ActiveBackbuffer().handle;
        VkImageLayout* srcLayout = &ActiveBackbufferLayout();
        uint32_t srcW = m_report.width, srcH = m_report.height;
        if (m_currentColorTex != 0) {
            auto sit = m_textures.find(m_currentColorTex);
            if (sit == m_textures.end()) return true;
            srcImg    = sit->second.image.handle;
            srcLayout = &sit->second.layout;
            srcW      = sit->second.record.width;
            srcH      = sit->second.record.height;
        }

        GpuTexture& dst = it->second;
        TransitionTexture(srcImg, VK_IMAGE_ASPECT_COLOR_BIT, *srcLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
        TransitionTexture(dst.image.handle, VK_IMAGE_ASPECT_COLOR_BIT, dst.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          dst.mipCount, dst.layerCount);

        VkImageBlit blit = {};
        blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, m_currentColorPlane, 1 };
        blit.srcOffsets[0]  = { srcRect[1] >= 0 ? srcRect[1] : 0, srcRect[0] >= 0 ? srcRect[0] : 0, 0 };
        blit.srcOffsets[1]  = { srcRect[3] >= 0 ? srcRect[3] : static_cast<int32_t>(srcW),
                                srcRect[2] >= 0 ? srcRect[2] : static_cast<int32_t>(srcH), 1 };
        blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level, face, 1 };
        blit.dstOffsets[0]  = { destRect[1] >= 0 ? destRect[1] : 0, destRect[0] >= 0 ? destRect[0] : 0, 0 };
        blit.dstOffsets[1]  = { destRect[3] >= 0 ? destRect[3] : static_cast<int32_t>(dst.record.width),
                                destRect[2] >= 0 ? destRect[2] : static_cast<int32_t>(dst.record.height), 1 };
        {
            // A blit outside either image is undefined in Vulkan (validation off in the game): said.
            const int32_t dw = static_cast<int32_t>((std::max)(dst.record.width >> level, 1u));
            const int32_t dh = static_cast<int32_t>((std::max)(dst.record.height >> level, 1u));
            auto outside = [](const VkOffset3D (&o)[2], int32_t w, int32_t h) {
                return (std::max)(o[0].x, o[1].x) > w || (std::max)(o[0].y, o[1].y) > h || o[0].x == o[1].x || o[0].y == o[1].y;
            };
            if (level >= dst.mipCount || face >= dst.layerCount || outside(blit.srcOffsets, static_cast<int32_t>(srcW), static_cast<int32_t>(srcH)) ||
                outside(blit.dstOffsets, dw, dh))
                Suspect("a stretch outside its images (or empty)",
                        std::format("into texture {:#x} level {} of {} face {} of {} ({}x{} there) from {}x{}: ({},{})-({},{}) to ({},{})-({},{})", destId,
                                    level, dst.mipCount, face, dst.layerCount, dw, dh, srcW, srcH, blit.srcOffsets[0].x, blit.srcOffsets[0].y,
                                    blit.srcOffsets[1].x, blit.srcOffsets[1].y, blit.dstOffsets[0].x, blit.dstOffsets[0].y, blit.dstOffsets[1].x,
                                    blit.dstOffsets[1].y));
        }
        Trail(core::TrailKind::Copy, static_cast<uint32_t>(destId), 1);
        m_device->Vk().vkCmdBlitImage(m_slot->commands, srcImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image.handle,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        TransitionTexture(dst.image.handle, VK_IMAGE_ASPECT_COLOR_BIT, dst.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          dst.mipCount, dst.layerCount);
        return true;
    }

} // namespace wxl::vulkan::render::replay
