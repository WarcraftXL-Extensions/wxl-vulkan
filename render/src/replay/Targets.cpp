// Render targets, render passes and the geometry of a pass: target binding, clears, the dynamic rendering pass
// (opened before a draw, closed before anything that needs no pass), the targets' depth buffer, the pass shapes the
// statistics name, the viewport and the scissor as D3D9 sets them.
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnTarget(uint32_t buffer, uint32_t plane, uint64_t textureId) {
        m_report.targets++;
        ++m_frameTargets;
        EndRendering();
        if (buffer == 0) {
            m_currentColorTex   = textureId;
            m_currentColorPlane = plane;
        } else {
            m_currentDepthTex   = textureId;
        }
        return true;
    }

    bool ReplayExecutor::OnClear(uint32_t mask, uint32_t argb) {
        m_report.clears++;
        m_gapBits |= kGapClear;
        EnsureRendering();
        if (!m_inRenderPass) return true;

        VkClearAttachment atts[2] = {};
        uint32_t          count   = 0;
        if (mask & gxconst::kBufferColor) {
            float rgba[4] = {};
            UnpackColor(argb, rgba);
            atts[count].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            atts[count].colorAttachment = 0;
            std::memcpy(atts[count].clearValue.color.float32, rgba, sizeof(rgba));
            count++;
        }
        if ((mask & gxconst::kBufferDepth) && m_activeHasDepth) {
            atts[count].aspectMask = DepthHasStencil() ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                                       : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT);
            atts[count].clearValue.depthStencil = { 1.0f, 0 };
            count++;
            if (m_currentColorTex == 0) m_sceneDepthStale = true;
        }
        if (count > 0) {
            const VkRect2D vpRect = ViewportScissorRect();
            if (vpRect.extent.width > 0 && vpRect.extent.height > 0) {
                const VkClearRect rect = { vpRect, 0, 1 };
                m_device->Vk().vkCmdClearAttachments(m_slot->commands, count, atts, 1, &rect);
            }
        }
        return true;
    }

    VkViewport ReplayExecutor::CurrentViewport() const {
        uint32_t w = 1, h = 1;
        TargetDimensions(w, h);
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        const float xl = m_state.viewport[0];
        const float xh = m_state.viewport[1];
        const float yl = m_state.viewport[2];
        const float yh = m_state.viewport[3];
        const float zl = m_state.viewport[4];
        const float zh = m_state.viewport[5];

        const float vx = std::floor(xl * fw + 0.5f);
        const float vy = (m_currentColorTex == 0) ? std::floor((1.0f - yh) * fh + 0.5f) : std::floor(yl * fh);
        const float vw = (std::max)(1.0f, std::floor(xh * fw - vx + 0.5f));
        const float vh = (std::max)(1.0f, std::floor((1.0f - yl) * fh - vy + 0.5f));
        const float hp = m_opt.halfPixelOffset ? 0.5f : 0.0f;

        VkViewport vp = {};
        vp.x        = vx + hp;
        vp.y        = vy + hp;
        vp.width    = vw;
        vp.height   = vh;
        vp.minDepth = zl;
        vp.maxDepth = zh;
        return vp;
    }

    VkRect2D ReplayExecutor::ViewportScissorRect() const {
        uint32_t w = 1, h = 1;
        TargetDimensions(w, h);
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        const int32_t x0 = std::clamp(static_cast<int32_t>(m_state.viewport[0] * fw + 0.5f), 0, static_cast<int32_t>(w));
        const int32_t y0 = std::clamp(static_cast<int32_t>((1.0f - m_state.viewport[3]) * fh + 0.5f), 0, static_cast<int32_t>(h));
        const int32_t x1 = std::clamp(static_cast<int32_t>(m_state.viewport[1] * fw + 0.5f), x0, static_cast<int32_t>(w));
        const int32_t y1 = std::clamp(static_cast<int32_t>((1.0f - m_state.viewport[2]) * fh + 0.5f), y0, static_cast<int32_t>(h));
        return { { x0, y0 }, { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0) } };
    }

    VkRect2D ReplayExecutor::CurrentScissor() const {
        uint32_t w = 1, h = 1;
        TargetDimensions(w, h);
        if (!m_renderStates[gxconst::kRsScissorTest].words[0]) {
            return { { 0, 0 }, { w, h } };
        }
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        const int32_t left  = std::clamp(static_cast<int32_t>(m_state.scissor[1] * fw + 0.5f), 0, static_cast<int32_t>(w));
        const int32_t right = std::clamp(static_cast<int32_t>(m_state.scissor[3] * fw + 1.0f), left, static_cast<int32_t>(w));
        int32_t top = 0, bottom = 0;
        if (m_currentColorTex != 0) {
            top    = std::clamp(static_cast<int32_t>(m_state.scissor[0] * fh + 0.5f), 0, static_cast<int32_t>(h));
            bottom = std::clamp(static_cast<int32_t>(1.0f + m_state.scissor[2] * fh), top, static_cast<int32_t>(h));
        } else {
            top    = std::clamp(static_cast<int32_t>((1.0f - m_state.scissor[2]) * fh + 0.5f), 0, static_cast<int32_t>(h));
            bottom = std::clamp(static_cast<int32_t>(1.0f + (1.0f - m_state.scissor[0]) * fh), top, static_cast<int32_t>(h));
        }
        return { { left, top }, { static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top) } };
    }

    bool ReplayExecutor::EnsureTargetDepth(uint32_t w, uint32_t h) {
        if (m_rtDepthView && w <= m_rtDepthW && h <= m_rtDepthH) return true;
        RetireTargetDepth();
        rhi::ImageDesc desc;
        desc.format = m_depthFormat;
        desc.width  = (std::max)(w, m_rtDepthW);
        desc.height = (std::max)(h, m_rtDepthH);
        desc.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = "replay-target-depth";
        auto res    = m_allocator->CreateImage(desc);
        if (!res) {
            m_report.error = std::format("CreateImage target depth: {}", res.Failure().what);
            return false;
        }
        m_rtDepth = res.Value();
        VkImageViewCreateInfo dv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        dv.image            = m_rtDepth.handle;
        dv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        dv.format           = m_depthFormat;
        dv.subresourceRange = { DepthAspectMask(), 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &dv, nullptr, &m_rtDepthView) != VK_SUCCESS) {
            m_allocator->Destroy(m_rtDepth);
            m_rtDepth      = {};
            m_rtDepthView  = VK_NULL_HANDLE;
            m_report.error = "vkCreateImageView target depth";
            return false;
        }
        m_rtDepthW = desc.width;
        m_rtDepthH = desc.height;
        ImageBarrier(m_device->Vk(), m_slot->commands, m_rtDepth.handle, DepthAspectMask(), VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        ++m_rtDepthMade;
        return true;
    }

    void ReplayExecutor::RetireTargetDepth() {
        if (!m_rtDepth.handle && !m_rtDepthView) return;
        rhi::Device*    dev   = m_device;
        rhi::Allocator* alloc = m_allocator;
        rhi::Image      img   = m_rtDepth;
        VkImageView     view  = m_rtDepthView;
        m_rtDepth             = {};
        m_rtDepthView         = VK_NULL_HANDLE;
        auto destroyFn = [dev, alloc, img, view]() mutable {
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames && m_slot) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

    void ReplayExecutor::EnsureRendering() {
        if (m_inRenderPass) return;

        VkImageView   colorView = VK_NULL_HANDLE;
        VkImage       colorImg  = VK_NULL_HANDLE;
        VkImageLayout* colorLay = nullptr;
        uint32_t      mips = 1, layers = 1;
        uint32_t      w = m_report.width, h = m_report.height;

        if (m_currentColorTex == 0) {
            colorView = ActiveBackbufferView();
            colorImg  = ActiveBackbuffer().handle;
            colorLay  = &ActiveBackbufferLayout();
        } else {
            auto it = m_textures.find(m_currentColorTex);
            if (it == m_textures.end() || !it->second.rtView) return;
            colorView = it->second.rtView;
            colorImg  = it->second.image.handle;
            colorLay  = &it->second.layout;
            mips      = it->second.mipCount;
            layers    = it->second.layerCount;
            w         = (std::max)(it->second.record.width, 1u);
            h         = (std::max)(it->second.record.height, 1u);
        }

        TransitionTexture(colorImg, VK_IMAGE_ASPECT_COLOR_BIT, *colorLay, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, mips, layers);

        if (m_currentColorTex != 0 && m_currentDepthTex == 0 && !EnsureTargetDepth(w, h)) {
            return;
        }
        m_activeHasDepth = ActiveHasDepth();
        // A depth texture as the depth target (the client's shadow maps with PCF, CShadowCache::Init
        // 0x00875D30, a D24X8 texture drawn with color writes off and read by the world's shaders): the pass
        // writes it, as CGxDeviceD3d::DeviceSetRenderTarget 0x0068F770 sets it as the depth-stencil surface.
        VkImageView depthTextureView = VK_NULL_HANDLE;
        if (m_currentDepthTex != 0 && m_activeHasDepth) {
            auto it = m_textures.find(m_currentDepthTex);
            GpuTexture& depth = it->second;
            TransitionTexture(depth.image.handle, DepthAspectMask(), depth.layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              depth.mipCount, depth.layerCount);
            depthTextureView = depth.rtView;
        }

        VkRenderingAttachmentInfo colorAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView   = colorView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
        colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        const VkImageView backbufferDepthView = (DepthHasStencil() && m_depthStencilView) ? m_depthStencilView : m_depthView;
        VkRenderingAttachmentInfo depthAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depthAtt.imageView   = depthTextureView ? depthTextureView : m_currentColorTex != 0 ? m_rtDepthView : backbufferDepthView;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
        depthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        info.renderArea           = { { 0, 0 }, { w, h } };
        info.layerCount           = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments    = &colorAtt;
        info.pDepthAttachment     = m_activeHasDepth ? &depthAtt : nullptr;
        info.pStencilAttachment   = (m_activeHasDepth && DepthHasStencil()) ? &depthAtt : nullptr;

        Trail(core::TrailKind::Pass, static_cast<uint32_t>(m_currentDepthTex), static_cast<uint32_t>(m_activeHasDepth ? 1 : 0),
              (w << 16) | (h & 0xFFFFu), m_frameDraws, m_currentColorTex);
        m_device->Vk().vkCmdBeginRendering(m_slot->commands, &info);
        m_inRenderPass = true;
        if (m_passPool && m_tsCurrent >= 0 && m_tsSlots[m_tsCurrent] == m_slot && m_framePasses.size() < kPassStamps) {
            const uint32_t k = static_cast<uint32_t>(m_framePasses.size());
            m_device->Vk().vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_passPool,
                                                static_cast<uint32_t>(m_tsCurrent) * kPassStamps * 2 + 2 * k);
            m_framePasses.push_back({ 0, w, h, m_currentColorTex == 0, PassShape() });
            m_passOpen       = static_cast<int32_t>(k);
            m_passDrawsStart = m_frameDrawsExecuted;
        }
    }

    void ReplayExecutor::EndRendering() {
        if (!m_inRenderPass) return;
        if (m_passOpen >= 0) {
            if (m_tsCurrent >= 0 && m_tsSlots[m_tsCurrent] == m_slot) {
                m_device->Vk().vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_passPool,
                                                    static_cast<uint32_t>(m_tsCurrent) * kPassStamps * 2 + 2 * m_passOpen + 1);
                m_framePasses[m_passOpen].draws = m_frameDrawsExecuted - m_passDrawsStart;
            } else {
                m_framePasses.resize(m_passOpen);  // its end would land in another slot
            }
            m_passOpen = -1;
        }
        m_device->Vk().vkCmdEndRendering(m_slot->commands);
        Trail(core::TrailKind::PassEnd, 0, 0, 0, m_frameDraws);
        m_gapBits |= kGapPass;
        m_inRenderPass = false;
        ++m_frameBreaks;
    }

    uint32_t ReplayExecutor::PassShape() {
        uint32_t    colorFmt = 0, depthFmt = 0;
        bool        depthIsDepth = false;
        if (m_currentColorTex) {
            auto it = m_textures.find(m_currentColorTex);
            if (it != m_textures.end()) colorFmt = it->second.record.format;
        }
        if (m_currentDepthTex) {
            auto it = m_textures.find(m_currentDepthTex);
            if (it != m_textures.end()) {
                depthFmt     = it->second.record.format;
                depthIsDepth = it->second.isDepth;
            }
        }
        const char* depth = !m_activeHasDepth ? (m_currentDepthTex ? "none: the depth target texture is not attached" : "none")
                            : m_currentDepthTex ? "the depth target texture"
                            : (m_currentColorTex ? "the targets' depth buffer" : "the window's depth buffer");
        const std::string shape = std::format("color {} (GX format {}), depth target {}{}, depth {}",
                                              m_currentColorTex ? "texture" : "backbuffer", colorFmt,
                                              m_currentDepthTex ? std::format("texture of GX format {}", depthFmt) : std::string("none"),
                                              m_currentDepthTex && !depthIsDepth ? " (not a depth image)" : "", depth);
        for (uint32_t i = 0; i < m_passShapes.size(); ++i)
            if (m_passShapes[i] == shape) return i;
        m_passShapes.push_back(shape);
        m_passNote += (m_passNote.empty() ? "" : "; ") + shape;
        return static_cast<uint32_t>(m_passShapes.size() - 1);
    }

} // namespace wxl::vulkan::render::replay
