// Native images and static data file uploads (KTX2 and DDS) for native passes.
//
// Scene state (frame block, linear depth, Hi-Z, history) lives in NativeScene.cpp; image and file management lives here.

#include "replay/ReplayExecutor.hpp"

#include "wxl/vulkan/render/legacy/Hash64.hpp"
#include "wxl/vulkan/render/native/NativeFiles.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    namespace {
        /// The bytes the files may hold together (an estimate, not measured: many times the mist's 30 MB).
        constexpr uint64_t kNativeFileBudget = 1ull << 30;
    }

    bool ReplayExecutor::MakeNativeImage(NativeImage& out, VkImageType type, VkFormat format, uint32_t w, uint32_t h, uint32_t d, uint32_t levels,
                                         VkImageUsageFlags usage, bool levelViews, const char* name, std::string& why) {
        rhi::ImageDesc desc;
        desc.type   = type;
        desc.format = format;
        desc.width  = w;
        desc.height = h;
        desc.depth  = d;
        desc.mips   = levels;
        desc.usage  = usage;
        desc.name   = name;
        auto res    = m_allocator->CreateImage(desc);
        if (!res) {
            why = std::format("its image {} could not be made: {}", name, res.Failure().what);
            return false;
        }
        out.image  = res.Value();
        out.width  = w;
        out.height = h;
        out.depth  = d;
        out.levels = levels;
        out.format = format;
        out.layouts.assign(levels, VK_IMAGE_LAYOUT_UNDEFINED);
        uint32_t texel = 4;
        switch (format) {
        case VK_FORMAT_R32G32_SFLOAT: texel = 8; break;
        default: break;
        }
        out.bytes = static_cast<uint64_t>(w) * h * d * texel * (levels > 1 ? 4 : 3) / 3;
        const auto& vk = m_device->Vk();
        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = out.image.handle;
        iv.viewType         = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1 };
        if (vk.vkCreateImageView(m_device->Handle(), &iv, nullptr, &out.view) != VK_SUCCESS) {
            out.view = VK_NULL_HANDLE;
            why      = std::format("its image {}'s view could not be made", name);
            DestroyNativeImageNow(out);
            return false;
        }
        out.slot = m_bindless->AddImage(out.view);
        if (out.slot == core::kNoSlot) {
            why = "no image slot left";
            DestroyNativeImageNow(out);
            return false;
        }
        for (uint32_t l = 0; levelViews && l < levels; ++l) {
            VkImageViewCreateInfo lv = iv;
            lv.subresourceRange      = { VK_IMAGE_ASPECT_COLOR_BIT, l, 1, 0, 1 };
            VkImageView view         = VK_NULL_HANDLE;
            if (vk.vkCreateImageView(m_device->Handle(), &lv, nullptr, &view) != VK_SUCCESS) {
                why = std::format("its image {}'s level {} view could not be made", name, l);
                DestroyNativeImageNow(out);
                return false;
            }
            out.levelViews.push_back(view);
            out.levelSlots.push_back(m_bindless->AddImage(view));
            if (out.levelSlots.back() == core::kNoSlot) {
                why = "no image slot left";
                DestroyNativeImageNow(out);
                return false;
            }
        }
        return true;
    }

    void ReplayExecutor::DestroyNativeImageNow(NativeImage& image) {
        const auto& vk = m_device->Vk();
        if (m_bindless && m_frames) {
            if (image.slot != core::kNoSlot) m_bindless->RemoveImage(image.slot, *m_frames);
            for (uint32_t s : image.levelSlots)
                if (s != core::kNoSlot) m_bindless->RemoveImage(s, *m_frames);
        }
        for (VkImageView v : image.levelViews)
            if (v) vk.vkDestroyImageView(m_device->Handle(), v, nullptr);
        if (image.view) vk.vkDestroyImageView(m_device->Handle(), image.view, nullptr);
        if (image.image.handle) m_allocator->Destroy(image.image);
        image = {};
    }

    void ReplayExecutor::RetireNativeImage(NativeImage& image) {
        if (!image.image.handle && !image.view) return;
        if (m_bindless && m_frames) {
            if (image.slot != core::kNoSlot) m_bindless->RemoveImage(image.slot, *m_frames);
            for (uint32_t s : image.levelSlots)
                if (s != core::kNoSlot) m_bindless->RemoveImage(s, *m_frames);
        }
        rhi::Device*             dev    = m_device;
        rhi::Allocator*          alloc  = m_allocator;
        rhi::Image               img    = image.image;
        VkImageView              view   = image.view;
        std::vector<VkImageView> levels = image.levelViews;
        image                           = {};
        auto destroyFn = [dev, alloc, img, view, levels]() mutable {
            for (VkImageView v : levels)
                if (v) dev->Vk().vkDestroyImageView(dev->Handle(), v, nullptr);
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

    void ReplayExecutor::NativeImageLayout(NativeImage& image, uint32_t first, uint32_t count, VkImageLayout layout) {
        VkImageMemoryBarrier2 barriers[16];
        uint32_t              n = 0;
        for (uint32_t l = first; l < first + count && l < image.levels; ++l) {
            if (image.layouts[l] == layout) continue;
            VkImageMemoryBarrier2& b = barriers[n++];
            b                        = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            const bool undefined     = image.layouts[l] == VK_IMAGE_LAYOUT_UNDEFINED;
            b.srcStageMask           = undefined ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask          = undefined ? 0 : VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.dstStageMask           = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask          = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.oldLayout              = image.layouts[l];
            b.newLayout              = layout;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image                  = image.image.handle;
            b.subresourceRange       = { VK_IMAGE_ASPECT_COLOR_BIT, l, 1, 0, 1 };
            image.layouts[l]         = layout;
            if (n == 16) {
                VkDependencyInfo dep        = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep.imageMemoryBarrierCount = n;
                dep.pImageMemoryBarriers    = barriers;
                m_device->Vk().vkCmdPipelineBarrier2(m_slot->commands, &dep);
                n = 0;
            }
        }
        if (!n) return;
        ++m_frameLayoutChanges;
        m_gapBits |= kGapLayout;
        VkDependencyInfo dep        = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = n;
        dep.pImageMemoryBarriers    = barriers;
        m_device->Vk().vkCmdPipelineBarrier2(m_slot->commands, &dep);
    }

    NativeFile* ReplayExecutor::NativeFileFor(const std::string& extension, const std::string& path) {
        const std::string key = extension + "|" + path;
        if (const auto found = m_nativeFiles.find(key); found != m_nativeFiles.end()) return found->second.get();
        auto        owned = std::make_unique<NativeFile>();
        NativeFile& file  = *owned;
        m_nativeFiles.emplace(key, std::move(owned));
        file.ok = NativeUploadFile(file, extension, path);
        if (!file.ok) {
            std::string note = std::format("native file {} {}: {}; the passes that read it are skipped", extension, path, file.why);
            m_report.nativePassNotes.push_back(note);
            m_nativeNotes.push_back(std::move(note));
        }
        return &file;
    }

    bool ReplayExecutor::NativeUploadFile(NativeFile& file, const std::string& extension, const std::string& path) {
        if (!m_native) {
            file.why = "not read: the engine has no registry of native programs (and so no data chain)";
            return false;
        }
        std::vector<uint8_t> bytes;
        std::string          where;
        if (!m_native->ReadData(extension, path, bytes, where, native::kMaxFileBytes)) {
            file.why = "not found (looked in the " + where + ")";
            return false;
        }
        native::FileImage parsed;
        std::string       why;
        if (!native::ParseImageFile(bytes, parsed, why)) {
            file.why = "refused (" + where + "): " + why;
            return false;
        }
        const VkFormat format = static_cast<VkFormat>(parsed.format);
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(m_device->Adapter().handle, format, &props);
        if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
            file.why = std::format("refused: this GPU cannot sample {}", native::FileFormatName(parsed.format));
            return false;
        }
        if (m_nativeFileBytes + parsed.texelBytes > kNativeFileBudget) {
            file.why = std::format("refused: its {} bytes past the {} MiB the files may hold ({} held)", parsed.texelBytes, kNativeFileBudget >> 20, m_nativeFileBytes);
            return false;
        }
        const bool three = parsed.depth > 1;
        if (!MakeNativeImage(file.image, three ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, format, parsed.width, parsed.height, parsed.depth,
                             static_cast<uint32_t>(parsed.levels.size()), VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false, "native-file",
                             why)) {
            file.why = "not uploaded: " + why;
            return false;
        }
        file.image.bytes = parsed.texelBytes;
        uint64_t staged = 0;
        std::vector<VkBufferImageCopy> regions;
        for (uint32_t l = 0; l < parsed.levels.size(); ++l) {
            const native::FileLevel& level = parsed.levels[l];
            VkBufferImageCopy        r     = {};
            r.bufferOffset                 = staged;
            r.imageSubresource             = { VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1 };
            r.imageExtent                  = { level.width, level.height, level.depth };
            regions.push_back(r);
            staged += (level.bytes + 15) & ~15ull;
        }
        rhi::BufferDesc bd;
        bd.size     = staged;
        bd.usage    = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bd.use      = rhi::MemoryUse::CpuToGpu;
        bd.name     = "native-file-staging";
        auto buffer = m_allocator->CreateBuffer(bd);
        if (!buffer || !buffer.Value().mapped) {
            file.why = "not uploaded: its staging memory could not be made";
            DestroyNativeImageNow(file.image);
            return false;
        }
        rhi::Buffer staging = buffer.Value();
        for (uint32_t l = 0; l < parsed.levels.size(); ++l)
            std::memcpy(static_cast<uint8_t*>(staging.mapped) + regions[l].bufferOffset, bytes.data() + parsed.levels[l].offset, parsed.levels[l].bytes);
        NativeImageLayout(file.image, 0, file.image.levels, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        m_device->Vk().vkCmdCopyBufferToImage(m_slot->commands, staging.handle, file.image.image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                              static_cast<uint32_t>(regions.size()), regions.data());
        NativeImageLayout(file.image, 0, file.image.levels, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        rhi::Allocator* alloc = m_allocator;
        if (m_frames) m_frames->Defer([alloc, staging]() mutable { alloc->Destroy(staging); });
        m_nativeFileBytes += parsed.texelBytes;
        const uint64_t hash = legacy::XxHash64(bytes.data(), bytes.size());
        std::string    note = std::format("native file {} {} loaded from the {}: {} {} {}x{}x{} {}, {} levels, {} bytes of texels, {} bytes, XXH64 {:016X}",
                                          extension, path, where, parsed.container, three ? "3D" : "2D", parsed.width, parsed.height, parsed.depth,
                                          native::FileFormatName(parsed.format), parsed.levels.size(), parsed.texelBytes, bytes.size(), hash);
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
        return true;
    }

} // namespace wxl::vulkan::render::replay
