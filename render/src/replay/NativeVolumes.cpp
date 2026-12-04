// Native passes' volumes and input bindings: storage/sampled 2D and 3D volumes kept per extension,
// shared volumes across extensions, and input binding into NativePush.
//
// Pass execution lives in NativePasses.cpp and scene state in NativeScene.cpp; volumes and input bindings live here.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    namespace {
        uint32_t Slot(uint32_t image, uint32_t sampler) { return (image & 0xFFFFu) | ((sampler & 0xFFFFu) << 16); }

        /// The bytes every volume may hold together (memory and images), and the volumes of one extension.
        /// An estimate: four froxel volumes of 240 x 135 x 128 half floats (four channels) fit, twice over.
        constexpr uint64_t kNativeVolumeBudget        = 512ull << 20;
        constexpr size_t   kNativeVolumesPerExtension = 32;

        VkFormat VolumeFormat(uint32_t format) {
            switch (format) {
            case cap::kNativeVolumeRgba16f: return VK_FORMAT_R16G16B16A16_SFLOAT;
            case cap::kNativeVolumeRg16f: return VK_FORMAT_R16G16_SFLOAT;
            case cap::kNativeVolumeR32f: return VK_FORMAT_R32_SFLOAT;
            case cap::kNativeVolumeRgba8: return VK_FORMAT_R8G8B8A8_UNORM;
            default: return VK_FORMAT_UNDEFINED;
            }
        }

        const char* VolumeFormatName(uint32_t format) {
            switch (format) {
            case cap::kNativeVolumeRgba16f: return "RGBA16F";
            case cap::kNativeVolumeRg16f: return "RG16F";
            case cap::kNativeVolumeR32f: return "R32F";
            case cap::kNativeVolumeRgba8: return "RGBA8";
            default: return "?";
            }
        }

        uint32_t VolumeSizeWord(const cap::NativeVolumeShape& s) {
            return ((s.depth & 0x3FFu) << 22) | ((s.height & 0x7FFu) << 11) | (s.width & 0x7FFu);
        }

        void MemoryBarrier(const VolkDeviceTable& vk, VkCommandBuffer cmd) {
            VkMemoryBarrier2 b = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            b.srcStageMask     = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask    = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstStageMask     = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask    = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dep   = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &b;
            vk.vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    bool ReplayExecutor::NativeBindInputs(const NativeRun& run, shaders::NativePush& push, std::vector<NativeVolume*>& stored, uint32_t& missing,
                                          std::string& why) {
        const cap::NativePassRecord& r = run.record;
        const std::string extension = run.name.substr(0, run.name.find('/'));
        for (uint32_t i = 0; i < r.inputCount; ++i) {
            const cap::NativePassInput& in = run.inputs[i];
            if (in.kind == cap::kNativeInputFile) {
                NativeFile* file = NativeFileFor(extension, run.strings[i]);
                if (!file || !file->ok) {
                    why = std::format("its file {} {}", run.strings[i], file ? file->why : std::string("could not be read"));
                    return false;
                }
                const uint32_t sampler = m_nativeSamplers[in.sampler];
                push.inputs[i] = Slot(file->image.slot, sampler != core::kNoSlot ? sampler : m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
                continue;
            }
            if (in.kind == cap::kNativeInputVolume || in.kind == cap::kNativeInputSharedVolume) {
                bool made = false;
                if (in.kind == cap::kNativeInputSharedVolume) {
                    std::string absent;
                    NativeVolume* shared = NativeSharedVolume(run.strings[i], static_cast<uint32_t>(in.id >> 32), absent);
                    if (!shared) {
                        ++missing;
                        if (m_nativeAbsent.empty()) m_nativeAbsent = absent;
                        continue;
                    }
                    if (in.sampler == cap::kNativeSamplerStorage) {
                        push.buffers[i] = shared->buffer.address;
                        stored.push_back(shared);
                        continue;
                    }
                    if (shared->written) NativeCopyVolume(*shared);
                    TransitionTexture(shared->image.handle, VK_IMAGE_ASPECT_COLOR_BIT, shared->layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
                    const uint32_t sampler = m_nativeSamplers[in.sampler];
                    push.inputs[i] = Slot(shared->slot, sampler != core::kNoSlot ? sampler : m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
                    continue;
                }
                NativeVolume* volume = NativeVolumeFor(extension, cap::NativeVolumeOf(in.id), made, why);
                if (!volume) return false;
                if (made) push.fresh |= 1u << i;
                if (in.sampler == cap::kNativeSamplerStorage) {
                    push.buffers[i] = volume->buffer.address;
                    stored.push_back(volume);
                    continue;
                }
                if (volume->written) NativeCopyVolume(*volume);
                TransitionTexture(volume->image.handle, VK_IMAGE_ASPECT_COLOR_BIT, volume->layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
                const uint32_t sampler = m_nativeSamplers[in.sampler];
                push.inputs[i]         = Slot(volume->slot, sampler != core::kNoSlot ? sampler : m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
                continue;
            }
            const auto it = m_textures.find(in.id);
            if (it == m_textures.end() || it->second.bindlessSlot == core::kNoSlot || in.id == r.target) {
                ++missing;
                continue;
            }
            GpuTexture& t = it->second;
            TransitionTexture(t.image.handle, t.isDepth ? DepthAspectMask() : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT), t.layout,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, t.mipCount, t.layerCount);
            const uint32_t sampler = m_nativeSamplers[in.sampler];
            push.inputs[i]         = Slot(t.bindlessSlot, sampler != core::kNoSlot ? sampler : m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
        }
        return true;
    }

    NativeVolume* ReplayExecutor::NativeVolumeFor(const std::string& extension, const cap::NativeVolumeShape& shape, bool& made,
                                                  std::string& why) {
        made        = false;
        size_t mine = 0;
        for (size_t k = 0; k < m_nativeVolumes.size(); ++k) {
            NativeVolume& v = *m_nativeVolumes[k];
            if (v.extension != extension) continue;
            ++mine;
            if (v.shape.number != shape.number) continue;
            if (v.shape.format == shape.format && v.shape.width == shape.width && v.shape.height == shape.height && v.shape.depth == shape.depth)
                return &v;
            NativeSay(extension, std::format("reshaped {} {}x{}x{} {}", shape.number, shape.width, shape.height, shape.depth, shape.format),
                      std::format("native volume {} {} made again: {}x{}x{} {} -> {}x{}x{} {} (filled with zeros)", extension, shape.number, v.shape.width,
                                  v.shape.height, v.shape.depth, VolumeFormatName(v.shape.format), shape.width, shape.height, shape.depth,
                                  VolumeFormatName(shape.format)));
            RetireNativeVolume(v);
            m_nativeVolumes.erase(m_nativeVolumes.begin() + static_cast<std::ptrdiff_t>(k));
            --mine;
            break;
        }
        const VkFormat format = VolumeFormat(shape.format);
        const uint64_t bytes  = static_cast<uint64_t>(shape.width) * shape.height * shape.depth * cap::NativeVolumeTexelBytes(shape.format);
        if (format == VK_FORMAT_UNDEFINED || !bytes) {
            why = "a volume of an unknown format or an empty size";
            return nullptr;
        }
        if (mine >= kNativeVolumesPerExtension) {
            why = std::format("its extension holds {} volumes already (the most)", kNativeVolumesPerExtension);
            return nullptr;
        }
        if (m_nativeVolumeBytes + 2 * bytes > kNativeVolumeBudget) {
            why = std::format("volume {} ({} bytes, twice: memory and image) past the {} MiB the volumes may hold ({} held)", shape.number, bytes,
                              kNativeVolumeBudget >> 20, m_nativeVolumeBytes);
            return nullptr;
        }

        auto volume       = std::make_unique<NativeVolume>();
        volume->extension = extension;
        volume->shape     = shape;
        volume->bytes     = bytes;
        rhi::BufferDesc bd;
        bd.size  = bytes;
        bd.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bd.use   = rhi::MemoryUse::GpuOnly;
        bd.name  = "native-volume";
        auto buffer = m_allocator->CreateBuffer(bd);
        if (!buffer) {
            why = std::format("volume {}'s memory could not be made: {}", shape.number, buffer.Failure().what);
            return nullptr;
        }
        volume->buffer = buffer.Value();
        rhi::ImageDesc id;
        id.type   = shape.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        id.format = format;
        id.width  = shape.width;
        id.height = shape.height;
        id.depth  = shape.depth;
        id.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        id.name   = "native-volume";
        auto image = m_allocator->CreateImage(id);
        if (!image) {
            why = std::format("volume {}'s image could not be made: {}", shape.number, image.Failure().what);
            RetireNativeVolume(*volume);
            return nullptr;
        }
        volume->image = image.Value();
        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = volume->image.handle;
        iv.viewType         = shape.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &volume->view) != VK_SUCCESS) {
            volume->view = VK_NULL_HANDLE;
            why          = std::format("volume {}'s view could not be made", shape.number);
            RetireNativeVolume(*volume);
            return nullptr;
        }
        volume->slot = m_bindless->AddImage(volume->view);
        if (volume->slot == core::kNoSlot) {
            why = "no image slot left for a volume";
            RetireNativeVolume(*volume);
            return nullptr;
        }
        const auto& vk = m_device->Vk();
        vk.vkCmdFillBuffer(m_slot->commands, volume->buffer.handle, 0, VK_WHOLE_SIZE, 0);
        MemoryBarrier(vk, m_slot->commands);
        volume->written = true;
        m_nativeVolumeBytes += 2 * bytes;
        made = true;
        std::string note = std::format("native volume {} {} made: {}x{}x{} {} ({} image), {} bytes of memory and as many of image, filled with zeros; "
                                       "the volumes hold {} bytes",
                                       extension, shape.number, shape.width, shape.height, shape.depth, VolumeFormatName(shape.format),
                                       shape.depth > 1 ? "3D" : "2D", bytes, m_nativeVolumeBytes);
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
        m_nativeVolumes.push_back(std::move(volume));
        return m_nativeVolumes.back().get();
    }

    void ReplayExecutor::NativeCopyVolume(NativeVolume& volume) {
        // Ensure prior compute/fill writes to volume.buffer are visible to the copy stage.
        VkBufferMemoryBarrier2 bb = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        bb.srcStageMask           = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        bb.srcAccessMask          = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bb.dstStageMask           = VK_PIPELINE_STAGE_2_COPY_BIT;
        bb.dstAccessMask          = VK_ACCESS_2_TRANSFER_READ_BIT;
        bb.srcQueueFamilyIndex    = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex    = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer                 = volume.buffer.handle;
        bb.offset                 = 0;
        bb.size                   = VK_WHOLE_SIZE;
        VkDependencyInfo dep      = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers    = &bb;
        m_device->Vk().vkCmdPipelineBarrier2(m_slot->commands, &dep);

        TransitionTexture(volume.image.handle, VK_IMAGE_ASPECT_COLOR_BIT, volume.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 1);
        VkBufferImageCopy copy = {};
        copy.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent       = { volume.shape.width, volume.shape.height, volume.shape.depth };
        m_device->Vk().vkCmdCopyBufferToImage(m_slot->commands, volume.buffer.handle, volume.image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        volume.written = false;
    }

    void ReplayExecutor::RetireNativeVolume(NativeVolume& volume) {
        if (m_bindless && m_frames && volume.slot != core::kNoSlot) m_bindless->RemoveImage(volume.slot, *m_frames);
        volume.slot = core::kNoSlot;
        if (volume.image.handle || volume.buffer.handle) m_nativeVolumeBytes -= (std::min)(m_nativeVolumeBytes, 2 * volume.bytes);
        rhi::Device*    dev    = m_device;
        rhi::Allocator* alloc  = m_allocator;
        rhi::Image      img    = volume.image;
        rhi::Buffer     buffer = volume.buffer;
        VkImageView     view   = volume.view;
        volume.image  = {};
        volume.buffer = {};
        volume.view   = VK_NULL_HANDLE;
        auto destroyFn = [dev, alloc, img, buffer, view]() mutable {
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
            if (buffer.handle) alloc->Destroy(buffer);
        };
        if (m_frames) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

    NativeVolume* ReplayExecutor::NativeSharedVolume(const std::string& name, uint32_t expectedSize, std::string& why) {
        std::string_view extension;
        uint32_t         number = 0;
        if (!cap::NativeSharedVolumeName(name, &extension, &number)) {
            why = std::format("its shared volume's name {} is not \"<extension>:<number>\"", name);
            return nullptr;
        }
        for (auto& volume : m_nativeVolumes) {
            if (volume->extension != extension || volume->shape.number != number) continue;
            if (expectedSize && expectedSize != VolumeSizeWord(volume->shape)) {
                why = std::format("its shared volume {} is {}x{}x{}, not the size it expects", name, volume->shape.width, volume->shape.height, volume->shape.depth);
                return nullptr;
            }
            return volume.get();
        }
        why = std::format("its shared volume {} is not made yet (its extension makes it at its own first pass that names it)", name);
        return nullptr;
    }

} // namespace wxl::vulkan::render::replay
