// Off-screen render target pool implementation.

#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <algorithm>
#include <format>

namespace wxl::vulkan::render::frame {

    namespace {
        VkImageAspectFlags PrimaryViewAspectOf(const TargetDesc& desc) {
            if (!desc.isDepth) {
                return VK_IMAGE_ASPECT_COLOR_BIT;
            }
            if (FormatHasDepth(desc.format)) {
                return VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        }

        VkImageAspectFlags BarrierAspectOf(const TargetDesc& desc) {
            if (!desc.isDepth) {
                return VK_IMAGE_ASPECT_COLOR_BIT;
            }
            VkImageAspectFlags aspect = 0;
            if (FormatHasDepth(desc.format)) {
                aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            if (FormatHasStencil(desc.format)) {
                aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            return aspect ? aspect : VK_IMAGE_ASPECT_DEPTH_BIT;
        }

        bool IsWriteAccess(VkAccessFlags2 access) {
            constexpr VkAccessFlags2 kWriteBits =
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_WRITE_BIT;
            return (access & kWriteBits) != 0;
        }
    }

    BarrierState StateForUse(ResourceUse use, bool isDepth) {
        switch (use) {
            case ResourceUse::Undefined:
                return {};
            case ResourceUse::WriteColor:
                return {
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                };
            case ResourceUse::WriteDepth:
                return {
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                };
            case ResourceUse::ReadSampledFragment:
                return {
                    isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                };
            case ResourceUse::ReadSampledCompute:
                return {
                    isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                };
            case ResourceUse::ReadWriteStorageCompute:
                return {
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                };
            case ResourceUse::TransferSrc:
                return {
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                };
            case ResourceUse::TransferDst:
                return {
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                };
        }
        return {};
    }

    TargetPool::TargetPool(rhi::Device& device, rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames)
        : m_device(&device), m_allocator(&allocator), m_bindless(&bindless), m_frames(frames) {}

    TargetPool::~TargetPool() {
        Clear();
    }

    TargetHandle TargetPool::Find(std::string_view name) const {
        for (uint32_t i = 0; i < m_targets.size(); ++i) {
            if (m_targets[i].name == name) {
                return i;
            }
        }
        return kInvalidTarget;
    }

    const Target* TargetPool::Get(TargetHandle handle) const {
        return handle < m_targets.size() ? &m_targets[handle] : nullptr;
    }

    Target* TargetPool::Get(TargetHandle handle) {
        return handle < m_targets.size() ? &m_targets[handle] : nullptr;
    }

    VkFormat TargetPool::ResolveFormat(const TargetDesc& desc) const {
        if (!m_device) {
            return desc.format;
        }

        auto supports = [&](VkFormat fmt) -> bool {
            VkFormatProperties props = {};
            vkGetPhysicalDeviceFormatProperties(m_device->Adapter().handle, fmt, &props);
            const VkFormatFeatureFlags f = props.optimalTilingFeatures;
            if ((desc.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
                !(f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                return false;
            }
            if ((desc.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
                !(f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
                return false;
            }
            if ((desc.usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
                !(f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
                return false;
            }
            if ((desc.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                !(f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
                return false;
            }
            return true;
        };

        if (supports(desc.format)) {
            return desc.format;
        }

        if (desc.isDepth && FormatHasStencil(desc.format)) {
            constexpr VkFormat kDepthStencilFallbacks[] = {
                VK_FORMAT_D32_SFLOAT_S8_UINT,
                VK_FORMAT_D24_UNORM_S8_UINT,
                VK_FORMAT_D16_UNORM_S8_UINT,
            };
            for (VkFormat candidate : kDepthStencilFallbacks) {
                if (candidate != desc.format && supports(candidate)) {
                    return candidate;
                }
            }
        } else if (desc.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && supports(VK_FORMAT_R16G16B16A16_SFLOAT)) {
            return VK_FORMAT_R16G16B16A16_SFLOAT;
        }

        return desc.format;
    }

    Result<TargetHandle> TargetPool::Ensure(std::string_view name, const TargetDesc& rawDesc) {
        TargetDesc desc = rawDesc;
        desc.width = (std::max)(desc.width, 1u);
        desc.height = (std::max)(desc.height, 1u);
        desc.mips = (std::max)(desc.mips, 1u);
        desc.layers = (std::max)(desc.layers, 1u);
        desc.format = ResolveFormat(desc);
        if (desc.isDepth) {
            desc.hasStencil = FormatHasStencil(desc.format);
        }

        const TargetHandle existing = Find(name);
        if (existing != kInvalidTarget) {
            Target& slot = m_targets[existing];
            if (slot.image.handle && slot.desc.SameAllocation(desc)) {
                return existing;
            }
            RetireTarget(slot);
            auto res = AllocateTarget(slot, desc);
            if (!res) {
                return res.Failure();
            }
            return existing;
        }

        Target slot;
        slot.name = std::string(name);
        auto res = AllocateTarget(slot, desc);
        if (!res) {
            return res.Failure();
        }
        const TargetHandle handle = static_cast<TargetHandle>(m_targets.size());
        m_targets.push_back(std::move(slot));
        return handle;
    }

    Result<bool> TargetPool::AllocateTarget(Target& slot, const TargetDesc& desc) {
        rhi::ImageDesc imgDesc;
        imgDesc.format = desc.format;
        imgDesc.width = desc.width;
        imgDesc.height = desc.height;
        imgDesc.mips = desc.mips;
        imgDesc.layers = desc.layers;
        imgDesc.usage = desc.usage;
        imgDesc.name = desc.name ? desc.name : slot.name.c_str();

        auto imgRes = m_allocator->CreateImage(imgDesc);
        if (!imgRes) {
            return Error(std::format("TargetPool::Ensure({}): {}", slot.name, imgRes.Failure().what));
        }

        const VkImageViewType viewType = desc.layers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;

        VkImageViewCreateInfo viewInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        viewInfo.image = imgRes.Value().handle;
        viewInfo.viewType = viewType;
        viewInfo.format = desc.format;
        viewInfo.subresourceRange = { PrimaryViewAspectOf(desc), 0, desc.mips, 0, desc.layers };

        VkImageView view = VK_NULL_HANDLE;
        VkImageView stencilView = VK_NULL_HANDLE;
        VkImageView depthStencilView = VK_NULL_HANDLE;

        auto cleanupOnError = [&]() {
            if (depthStencilView) {
                m_device->Vk().vkDestroyImageView(m_device->Handle(), depthStencilView, nullptr);
            }
            if (stencilView) {
                m_device->Vk().vkDestroyImageView(m_device->Handle(), stencilView, nullptr);
            }
            if (view) {
                m_device->Vk().vkDestroyImageView(m_device->Handle(), view, nullptr);
            }
            rhi::Image tmp = imgRes.Value();
            m_allocator->Destroy(tmp);
        };

        VkResult vr = m_device->Vk().vkCreateImageView(m_device->Handle(), &viewInfo, nullptr, &view);
        if (vr != VK_SUCCESS) {
            cleanupOnError();
            return Error(std::format("TargetPool::Ensure({}): vkCreateImageView failed ({})", slot.name, static_cast<int>(vr)));
        }

        if (desc.isDepth && FormatHasStencil(desc.format)) {
            if (FormatHasDepth(desc.format)) {
                // Separate stencil-only view for bindless 8-bit stencil sampling.
                VkImageViewCreateInfo stencilInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
                stencilInfo.image = imgRes.Value().handle;
                stencilInfo.viewType = viewType;
                stencilInfo.format = desc.format;
                stencilInfo.subresourceRange = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, desc.mips, 0, desc.layers };
                vr = m_device->Vk().vkCreateImageView(m_device->Handle(), &stencilInfo, nullptr, &stencilView);
                if (vr != VK_SUCCESS) {
                    cleanupOnError();
                    return Error(std::format("TargetPool::Ensure({}): stencil vkCreateImageView failed ({})", slot.name, static_cast<int>(vr)));
                }

                // Combined depth+stencil attachment view restricted to DEPTH_STENCIL_ATTACHMENT usage for dynamic rendering.
                VkImageViewUsageCreateInfo dsUsage = { VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO };
                dsUsage.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                VkImageViewCreateInfo dsInfo = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
                dsInfo.pNext = &dsUsage;
                dsInfo.image = imgRes.Value().handle;
                dsInfo.viewType = viewType;
                dsInfo.format = desc.format;
                dsInfo.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, desc.mips, 0, desc.layers };
                vr = m_device->Vk().vkCreateImageView(m_device->Handle(), &dsInfo, nullptr, &depthStencilView);
                if (vr != VK_SUCCESS) {
                    cleanupOnError();
                    return Error(std::format("TargetPool::Ensure({}): depthStencil vkCreateImageView failed ({})", slot.name, static_cast<int>(vr)));
                }
            }
        }

        uint32_t bindlessSlot = core::kNoSlot;
        uint32_t stencilBindlessSlot = core::kNoSlot;
        if (desc.bindlessSampled && (desc.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
            bindlessSlot = m_bindless->AddImage(view);
            if (stencilView) {
                stencilBindlessSlot = m_bindless->AddImage(stencilView);
            }
        }

        slot.desc = desc;
        slot.image = imgRes.Value();
        slot.view = view;
        slot.stencilView = stencilView;
        slot.depthStencilView = depthStencilView;
        slot.bindlessSlot = bindlessSlot;
        slot.stencilBindlessSlot = stencilBindlessSlot;
        slot.state = {};
        return true;
    }

    void TargetPool::RetireTarget(Target& slot) {
        if (!slot.image.handle && !slot.view && !slot.stencilView && !slot.depthStencilView &&
            slot.bindlessSlot == core::kNoSlot && slot.stencilBindlessSlot == core::kNoSlot) {
            return;
        }
        if (slot.bindlessSlot != core::kNoSlot && m_bindless && m_frames) {
            m_bindless->RemoveImage(slot.bindlessSlot, *m_frames);
        }
        if (slot.stencilBindlessSlot != core::kNoSlot && m_bindless && m_frames) {
            m_bindless->RemoveImage(slot.stencilBindlessSlot, *m_frames);
        }

        rhi::Image img = slot.image;
        VkImageView view = slot.view;
        VkImageView stencilView = slot.stencilView;
        VkImageView depthStencilView = slot.depthStencilView;
        slot.image = {};
        slot.view = VK_NULL_HANDLE;
        slot.stencilView = VK_NULL_HANDLE;
        slot.depthStencilView = VK_NULL_HANDLE;
        slot.bindlessSlot = core::kNoSlot;
        slot.stencilBindlessSlot = core::kNoSlot;
        slot.state = {};

        rhi::Device* dev = m_device;
        rhi::Allocator* alloc = m_allocator;
        auto destroyFn = [dev, alloc, img, view, stencilView, depthStencilView]() mutable {
            if (depthStencilView) {
                dev->Vk().vkDestroyImageView(dev->Handle(), depthStencilView, nullptr);
            }
            if (stencilView) {
                dev->Vk().vkDestroyImageView(dev->Handle(), stencilView, nullptr);
            }
            if (view) {
                dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            }
            if (img.handle) {
                alloc->Destroy(img);
            }
        };

        if (m_frames) {
            m_frames->Defer(std::move(destroyFn));
        } else {
            destroyFn();
        }
    }

    bool TargetPool::Transition(VkCommandBuffer cmd, TargetHandle handle, ResourceUse next) {
        return TransitionBatch(cmd, &handle, &next, 1u) > 0u;
    }

    uint32_t TargetPool::TransitionBatch(VkCommandBuffer cmd, const TargetHandle* handles, const ResourceUse* uses, uint32_t count) {
        if (!cmd || !handles || !uses || count == 0) {
            return 0u;
        }

        std::vector<VkImageMemoryBarrier2> barriers;
        barriers.reserve(count);

        for (uint32_t i = 0; i < count; ++i) {
            Target* t = Get(handles[i]);
            if (!t || !t->image.handle) {
                continue;
            }
            const BarrierState dst = StateForUse(uses[i], t->desc.isDepth);
            const BarrierState src = t->state;

            // Skip redundant read-to-same-read transitions with identical layout and stage.
            const bool layoutChanged = src.layout != dst.layout;
            const bool writeHazard = IsWriteAccess(src.access) || IsWriteAccess(dst.access);
            if (!layoutChanged && !writeHazard && src.stage == dst.stage && src.access == dst.access) {
                continue;
            }

            VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            b.srcStageMask = src.stage ? src.stage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            b.srcAccessMask = src.access;
            b.dstStageMask = dst.stage ? dst.stage : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
            b.dstAccessMask = dst.access;
            b.oldLayout = src.layout;
            b.newLayout = dst.layout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = t->image.handle;
            b.subresourceRange = { BarrierAspectOf(t->desc), 0, t->desc.mips, 0, t->desc.layers };
            barriers.push_back(b);

            t->state = dst;
        }

        if (barriers.empty()) {
            return 0u;
        }

        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
        dep.pImageMemoryBarriers = barriers.data();
        m_device->Vk().vkCmdPipelineBarrier2(cmd, &dep);
        return static_cast<uint32_t>(barriers.size());
    }

    void TargetPool::ResetLayouts() {
        for (Target& t : m_targets) {
            t.state = {};
        }
    }

    void TargetPool::Clear() {
        for (Target& t : m_targets) {
            RetireTarget(t);
        }
        m_targets.clear();
    }

} // namespace wxl::vulkan::render::frame
