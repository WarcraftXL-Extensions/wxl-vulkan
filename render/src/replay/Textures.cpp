// The stream's textures: the Vulkan image of each one and its views and samplers, the upload of its levels through the
// frame's staging ring (in system memory when the session asks) and the PCIe link readings that go with
// large uploads, the deferred destruction of a destroyed one.
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

#include <cwchar>
#include <format>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) {
        if (m_steady && m_textures.contains(rec.id)) return true;  // a steady frame: uploaded already
        const double start       = NowUs();
        const double flushBefore = m_frameFlushUs;
        for (const auto& l : levels) m_frameTextureBytes += l.header.size;
        ++m_frameLoading.textures;
        const bool ok = TextureOne(rec, levels);
        m_frameTextureUs += NowUs() - start - (m_frameFlushUs - flushBefore);  // a mid-frame submit has its own figure
        return ok;
    }

    bool ReplayExecutor::TextureOne(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels) {
        m_report.textures++;
        if (rec.unreadable) {
            return true;
        }
        if (levels.size() == 1 && levels[0].header.format == 0x534B4E31u) {
            return ComposeSkinSheet(rec, levels[0].bytes, levels[0].header.size);
        }

        const FormatMapping fmt = MapTexFormat(rec.format, m_depthFormat);
        if (fmt.vk == VK_FORMAT_UNDEFINED) {
            m_report.texturesUnsupported++;
            if (m_report.formatNotes.size() < 32) {
                m_report.formatNotes.push_back(std::format("EGxTexFormat {}", rec.format));
            }
            return true;
        }

        GpuTexture* tex = GetOrCreateTexture(rec, levels, fmt);
        if (!tex) {
            return false;
        }
        if (!levels.empty() && !UploadTextureLevels(*tex, levels, fmt)) {
            return false;
        }
        m_report.texturesUploaded++;
        if (m_liveMode && m_slot && SlotRingBytes() > (48u << 20)) {
            if (!FlushMidFrame()) return false;
        }
        return true;
    }

    bool ReplayExecutor::OnDestroyTexture(uint64_t textureId) {
        CancelSkinSheet(textureId);
        auto it = m_textures.find(textureId);
        if (it != m_textures.end()) {
            if (m_currentColorTex == textureId || m_currentDepthTex == textureId) {
                EndRendering();
                if (m_currentColorTex == textureId) m_currentColorTex = 0;
                if (m_currentDepthTex == textureId) m_currentDepthTex = 0;
            }
            RetireTexture(std::move(it->second));
            m_textures.erase(it);
            ++m_texturesVersion;
        }
        return true;
    }

    void ReplayExecutor::RetireTexture(GpuTexture&& tex) {
        if (!m_device || !m_allocator) return;
        if (m_bindless && tex.bindlessSlot != core::kNoSlot && tex.bindlessSlot != m_dummySlot) {
            if (m_frames && m_slot) {
                m_bindless->RemoveImage(tex.bindlessSlot, *m_frames);
            }
        }
        rhi::Image        img     = tex.image;
        const VkImageView sampled = tex.sampledView;
        const VkImageView rt      = tex.rtView;
        tex.image        = {};
        tex.sampledView  = VK_NULL_HANDLE;
        tex.rtView       = VK_NULL_HANDLE;
        tex.bindlessSlot = core::kNoSlot;

        rhi::Device*    dev   = m_device;
        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [dev, alloc, img, sampled, rt]() mutable {
            if (sampled) dev->Vk().vkDestroyImageView(dev->Handle(), sampled, nullptr);
            if (rt) dev->Vk().vkDestroyImageView(dev->Handle(), rt, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames && m_slot) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    GpuTexture* ReplayExecutor::GetOrCreateTexture(const cap::TextureRecord& rec, const std::vector<cap::TextureLevelView>& levels,
                                                   const FormatMapping& fmt) {
        uint32_t maxMip = 0, maxFace = 0;
        for (const auto& l : levels) {
            maxMip  = (std::max)(maxMip, l.header.mip);
            maxFace = (std::max)(maxFace, l.header.face);
        }
        const uint32_t newMips   = maxMip + 1;
        const uint32_t newLayers = (rec.target == 1) ? 6u : (maxFace + 1);

        auto it = m_textures.find(rec.id);
        if (it != m_textures.end()) {
            if (it->second.image.width == (std::max)(rec.width, 1u) &&
                it->second.image.height == (std::max)(rec.height, 1u) &&
                it->second.image.format == fmt.vk &&
                it->second.mipCount == newMips &&
                it->second.layerCount == newLayers &&
                it->second.isDepth == fmt.isDepth) {
                it->second.record      = rec;
                core::SamplerKey samplerKey = BuildSamplerKey(rec.flags);
                if (fmt.isDepth) samplerKey.compare = static_cast<uint8_t>(VK_COMPARE_OP_LESS_OR_EQUAL + 1);
                it->second.samplerSlot = m_bindless->Sampler(samplerKey);
                return &it->second;
            }
            RetireTexture(std::move(it->second));
            m_textures.erase(it);
            ++m_texturesVersion;
        }

        const double makeStart = NowUs();
        struct MakeClock {
            double& total; uint32_t& count; double start;
            ~MakeClock() { total += NowUs() - start; ++count; }
        } makeClock{ m_frameLoading.imageMakeUs, m_frameLoading.imagesMade, makeStart };
        GpuTexture tex;
        tex.record     = rec;
        tex.isDepth    = fmt.isDepth;
        tex.mipCount   = newMips;
        tex.layerCount = newLayers;

        rhi::ImageDesc desc;
        desc.format = fmt.vk;
        desc.width  = (std::max)(rec.width, 1u);
        desc.height = (std::max)(rec.height, 1u);
        desc.mips   = tex.mipCount;
        desc.layers = tex.layerCount;
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        // A block-compressed image cannot be a target (VK_ERROR_FORMAT_NOT_SUPPORTED): the switch
        // sends the client's DXT texels as they are, where the D3D9 capture read them back decompressed.
        if (fmt.isDepth) desc.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        else if (!fmt.compressed) desc.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (rec.target == 1) desc.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        desc.name = "replay-tex";

        auto res = m_allocator->CreateImage(desc);
        if (!res) {
            m_report.error = std::format("CreateImage texture: {}", res.Failure().what);
            return nullptr;
        }
        tex.image = res.Value();

        const VkImageAspectFlags aspect = tex.isDepth ? DepthAspectMask() : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = tex.image.handle;
        iv.viewType         = (rec.target == 1) ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = fmt.vk;
        iv.subresourceRange = { fmt.isDepth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT) : aspect, 0, tex.mipCount, 0, tex.layerCount };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &tex.sampledView) != VK_SUCCESS) {
            m_report.error = "vkCreateImageView texture";
            m_allocator->Destroy(tex.image);
            return nullptr;
        }

        if (!fmt.isDepth) {
            VkImageViewCreateInfo rtv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            rtv.image            = tex.image.handle;
            rtv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
            rtv.format           = fmt.vk;
            rtv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            m_device->Vk().vkCreateImageView(m_device->Handle(), &rtv, nullptr, &tex.rtView);
            tex.bindlessSlot = m_bindless->AddImage(tex.sampledView);
        } else {
            // A depth texture (D24X8): its attachment view (depth and stencil aspects) for the passes
            // that write it, its depth view in the bindless images for the shaders that read it, through a
            // comparison sampler as D3D9 reads a depth texture (hardware shadow map: the texel is the
            // comparison of the coordinate's z with the stored depth, filtered over 2x2 when linear: PCF).
            VkImageViewUsageCreateInfo dsUsage = { VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO };
            dsUsage.usage                      = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            VkImageViewCreateInfo dsv          = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            dsv.pNext                          = DepthHasStencil() ? &dsUsage : nullptr;
            dsv.image                          = tex.image.handle;
            dsv.viewType                       = VK_IMAGE_VIEW_TYPE_2D;
            dsv.format                         = fmt.vk;
            dsv.subresourceRange               = { DepthAspectMask(), 0, 1, 0, 1 };
            m_device->Vk().vkCreateImageView(m_device->Handle(), &dsv, nullptr, &tex.rtView);
            tex.bindlessSlot = m_bindless->AddImage(tex.sampledView);
        }
        core::SamplerKey samplerKey = BuildSamplerKey(rec.flags);
        if (fmt.isDepth) samplerKey.compare = static_cast<uint8_t>(VK_COMPARE_OP_LESS_OR_EQUAL + 1);
        tex.samplerSlot = m_bindless->Sampler(samplerKey);

        auto [ins, ok] = m_textures.emplace(rec.id, std::move(tex));
        ++m_texturesVersion;
        return &ins->second;
    }

    bool ReplayExecutor::UploadTextureLevels(GpuTexture& tex, const std::vector<cap::TextureLevelView>& levels, const FormatMapping& fmt) {
        EndRendering();
        const VkImageAspectFlags aspect = tex.isDepth ? DepthAspectMask() : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
        TransitionTexture(tex.image.handle, aspect, tex.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          tex.mipCount, tex.layerCount);
        if (m_trail) {
            uint64_t bytes = 0;
            for (const auto& lvl : levels) bytes += lvl.header.size;
            m_trail->Mark(core::TrailKind::Texels, static_cast<uint32_t>(tex.record.id), tex.record.format,
                          (tex.record.width << 16) | (tex.record.height & 0xFFFFu), static_cast<uint32_t>(levels.size()),
                          bytes | (m_slot->system ? (1ull << 63) : 0));
        }

        std::vector<uint8_t> expanded;
        for (const auto& lvl : levels) {
            if (lvl.header.mip >= tex.mipCount || lvl.header.face >= tex.layerCount || !lvl.header.width || !lvl.header.height) {
                continue;
            }
            const uint8_t* srcData = lvl.bytes;
            size_t         srcSize = lvl.header.size;
            if (fmt.expand16) {
                Expand16ToBgra8(lvl.header.format, lvl.bytes, lvl.header.width, lvl.header.height, lvl.header.pitch, expanded);
                srcData = expanded.data();
                srcSize = expanded.size();
            }
            // Into the slot's ring in the system's memory when there is one (Render.SwitchTexelStaging).
            core::Ring&  ring         = m_slot->system ? *m_slot->system : *m_slot->staging;
            const double copyStart    = NowUs();
            const size_t chunksBefore = ring.Chunks();
            const core::RingSpan sp   = ring.Allocate(srcSize, 16);
            if (!sp.data) {
                m_report.error = "staging ring full (texture level)";
                return false;
            }
            const double allocEnd = NowUs();
            if (ring.Chunks() != chunksBefore) {
                m_frameLoading.ringChunksMade += static_cast<uint32_t>(ring.Chunks() - chunksBefore);
                m_frameLoading.ringGrowUs += allocEnd - copyStart;
            }
            std::memcpy(sp.data, srcData, srcSize);
            const double copyEnd = NowUs();
            m_frameLoading.texelCopyUs += copyEnd - copyStart;
            m_frameLoading.texelsInSystemMemory = m_slot->system != nullptr;
            if (ring.LastFresh()) {
                m_frameLoading.texelFreshBytes += srcSize;
                m_frameLoading.texelFreshUs += copyEnd - allocEnd;
            }
            TexelsCopied(srcSize, copyEnd - allocEnd);

            VkBufferImageCopy cp = {};
            cp.bufferOffset     = sp.offset;
            cp.imageSubresource = { tex.isDepth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                                : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT),
                                    lvl.header.mip, lvl.header.face, 1 };
            cp.imageExtent      = { lvl.header.width, lvl.header.height, 1 };
            m_device->Vk().vkCmdCopyBufferToImage(m_slot->commands, sp.buffer, tex.image.handle,
                                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        }

        TransitionTexture(tex.image.handle, aspect, tex.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          tex.mipCount, tex.layerCount);
        return true;
    }

    uint64_t ReplayExecutor::SystemFlushShare() {
        static const uint64_t share = [] {
            wchar_t text[16] = {};
            const DWORD n    = GetEnvironmentVariableW(L"WXL_HOST_GX_SYSTEM_FLUSH_SHARE", text, 16);
            const unsigned long v = n && n < 16 ? std::wcstoul(text, nullptr, 10) : 0;
            return static_cast<uint64_t>(v ? v : kSystemFlushShare);
        }();
        return share;
    }

    void ReplayExecutor::TexelsCopied(uint64_t bytes, double us) {
        auto& l = m_frameLoading;
        l.texelBytes += bytes;
        l.texelMemcpyUs += us;
        m_texelStepBytes += bytes;
        m_texelStepUs += us;
        const uint64_t next = l.linkReadings ? kTexelLinkFirst + kTexelLinkStep * l.linkReadings : kTexelLinkFirst;
        if (l.texelBytes < next) return;
        const telemetry::PcieLink link = telemetry::CurrentLink();
        NoteLink(link);
        if (l.linkReadings == 1) l.linkFirst = link;
        if (l.texelSteps.size() < 900) {
            l.texelSteps += std::format("{}{:.0f} MiB: {:.2f} GB/s then {}", l.linkReadings == 1 ? "" : "; ",
                                        static_cast<double>(l.texelBytes) / 1048576.0,
                                        m_texelStepUs > 0 ? static_cast<double>(m_texelStepBytes) / m_texelStepUs / 1000.0 : 0.0,
                                        telemetry::FormatLink(link));
        }
        m_texelStepBytes = 0;
        m_texelStepUs    = 0;
    }

    void ReplayExecutor::NoteLink(const telemetry::PcieLink& link) {
        auto& l = m_frameLoading;
        ++l.linkReadings;
        l.linkReadUs += link.readUs;
        if (!link.known) return;
        l.linkGenMin = l.linkGenMin ? (std::min)(l.linkGenMin, link.gen) : link.gen;
        l.linkGenMax = (std::max)(l.linkGenMax, link.gen);
    }

} // namespace wxl::vulkan::render::replay
