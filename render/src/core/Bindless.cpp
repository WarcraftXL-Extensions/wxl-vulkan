// The bindless descriptor set (Bindless.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Bindless.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::render::core {

    size_t Bindless::SamplerHash::operator()(const SamplerKey& key) const {
        // FNV-1a over the key's bytes: a few dozen keys, hashed when a sampler is asked for.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&key);
        uint64_t hash = 14695981039346656037ull;

        for (size_t i = 0; i < sizeof(key); i++) {
            hash = (hash ^ bytes[i]) * 1099511628211ull;
        }

        return static_cast<size_t>(hash);
    }

    Result<std::unique_ptr<Bindless>> Bindless::Create(rhi::Device& device, const BindlessDesc& desc) {
        static_assert(sizeof(SamplerKey) == 16, "SamplerKey has no padding");
        std::unique_ptr<Bindless> bindless(new Bindless());
        bindless->m_device = &device;
        const VolkDeviceTable& vk = device.Vk();

        VkPhysicalDeviceVulkan12Properties v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
        VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties.pNext = &v12;
        vkGetPhysicalDeviceProperties2(device.Adapter().handle, &properties);

        bindless->m_imageCapacity = std::min({ desc.images, v12.maxDescriptorSetUpdateAfterBindSampledImages,
                                               v12.maxPerStageDescriptorUpdateAfterBindSampledImages });
        bindless->m_samplerCapacity = std::min({ desc.samplers, v12.maxDescriptorSetUpdateAfterBindSamplers,
                                                 v12.maxPerStageDescriptorUpdateAfterBindSamplers, properties.properties.limits.maxSamplerAllocationCount });

        VkDescriptorSetLayoutBinding bindings[2] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[0].descriptorCount = bindless->m_imageCapacity;
        bindings[0].stageFlags = VK_SHADER_STAGE_ALL;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        bindings[1].descriptorCount = bindless->m_samplerCapacity;
        bindings[1].stageFlags = VK_SHADER_STAGE_ALL;

        // Both arrays have a fixed size; slots not written yet are never read (PARTIALLY_BOUND).
        const VkDescriptorBindingFlags flags[2] = {
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
        };
        VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlags = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
        bindingFlags.bindingCount = 2;
        bindingFlags.pBindingFlags = flags;

        VkDescriptorSetLayoutCreateInfo layout = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        layout.pNext = &bindingFlags;
        layout.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        layout.bindingCount = 2;
        layout.pBindings = bindings;
        VkResult result = vk.vkCreateDescriptorSetLayout(device.Handle(), &layout, nullptr, &bindless->m_layout);

        if (result == VK_SUCCESS) {
            VkPushConstantRange push = { kPushStages, 0, kPushBytes };
            VkPipelineLayoutCreateInfo pipeline = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
            pipeline.setLayoutCount = 1;
            pipeline.pSetLayouts = &bindless->m_layout;
            pipeline.pushConstantRangeCount = 1;
            pipeline.pPushConstantRanges = &push;
            result = vk.vkCreatePipelineLayout(device.Handle(), &pipeline, nullptr, &bindless->m_pipelineLayout);
        }

        if (result == VK_SUCCESS) {
            const VkDescriptorPoolSize sizes[2] = {
                { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, bindless->m_imageCapacity },
                { VK_DESCRIPTOR_TYPE_SAMPLER, bindless->m_samplerCapacity },
            };
            VkDescriptorPoolCreateInfo pool = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            pool.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
            pool.maxSets = 1;
            pool.poolSizeCount = 2;
            pool.pPoolSizes = sizes;
            result = vk.vkCreateDescriptorPool(device.Handle(), &pool, nullptr, &bindless->m_pool);
        }

        if (result == VK_SUCCESS) {
            VkDescriptorSetAllocateInfo allocate = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            allocate.descriptorPool = bindless->m_pool;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &bindless->m_layout;
            result = vk.vkAllocateDescriptorSets(device.Handle(), &allocate, &bindless->m_set);
        }

        if (result != VK_SUCCESS) {
            return Error { std::format("the bindless set could not be made: {}", rhi::ResultString(result)), result };
        }

        device.Log().Info("render: bindless set: {} image slots, {} sampler slots, {} bytes of push constants", bindless->m_imageCapacity,
                          bindless->m_samplerCapacity, kPushBytes);
        return bindless;
    }

    Bindless::~Bindless() {
        const VolkDeviceTable& vk = m_device->Vk();

        for (VkSampler sampler : m_samplers) {
            vk.vkDestroySampler(m_device->Handle(), sampler, nullptr);
        }

        if (m_pool) {
            vk.vkDestroyDescriptorPool(m_device->Handle(), m_pool, nullptr);
        }

        if (m_pipelineLayout) {
            vk.vkDestroyPipelineLayout(m_device->Handle(), m_pipelineLayout, nullptr);
        }

        if (m_layout) {
            vk.vkDestroyDescriptorSetLayout(m_device->Handle(), m_layout, nullptr);
        }
    }

    uint32_t Bindless::AddImage(VkImageView view) {
        uint32_t slot;

        if (!m_freeImages.empty()) {
            slot = m_freeImages.back();
            m_freeImages.pop_back();
        } else if (m_imageNext < m_imageCapacity) {
            slot = m_imageNext++;
        } else {
            return kNoSlot;
        }

        VkDescriptorImageInfo image = {};
        image.imageView = view;
        image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_set;
        write.dstBinding = 0;
        write.dstArrayElement = slot;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &image;
        m_device->Vk().vkUpdateDescriptorSets(m_device->Handle(), 1, &write, 0, nullptr);
        return slot;
    }

    void Bindless::RemoveImage(uint32_t slot, Frames& frames) {
        if (slot == kNoSlot) {
            return;
        }

        frames.Defer([this, slot] { m_freeImages.push_back(slot); });
    }

    void Bindless::FreeImage(uint32_t slot) {
        if (slot != kNoSlot) {
            m_freeImages.push_back(slot);
        }
    }

    uint32_t Bindless::Sampler(const SamplerKey& key) {
        auto found = m_samplerSlots.find(key);

        if (found != m_samplerSlots.end()) {
            return found->second;
        }

        if (m_samplers.size() >= m_samplerCapacity) {
            return kNoSlot;
        }

        VkSamplerCreateInfo info = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        info.magFilter = static_cast<VkFilter>(key.magFilter);
        info.minFilter = static_cast<VkFilter>(key.minFilter);
        info.mipmapMode = static_cast<VkSamplerMipmapMode>(key.mipmapMode);
        info.addressModeU = static_cast<VkSamplerAddressMode>(key.addressU);
        info.addressModeV = static_cast<VkSamplerAddressMode>(key.addressV);
        info.addressModeW = static_cast<VkSamplerAddressMode>(key.addressW);
        info.mipLodBias = key.mipBias;
        info.anisotropyEnable = key.anisotropy > 1 && m_device->Enabled().samplerAnisotropy;
        info.maxAnisotropy = static_cast<float>(key.anisotropy);
        info.compareEnable = key.compare != 0;
        info.compareOp = key.compare ? static_cast<VkCompareOp>(key.compare - 1) : VK_COMPARE_OP_NEVER;
        info.minLod = 0.0f;
        info.maxLod = key.maxLod;
        info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

        VkSampler sampler = VK_NULL_HANDLE;

        if (m_device->Vk().vkCreateSampler(m_device->Handle(), &info, nullptr, &sampler) != VK_SUCCESS) {
            return kNoSlot;
        }

        const uint32_t slot = static_cast<uint32_t>(m_samplers.size());
        m_samplers.push_back(sampler);
        m_samplerSlots.emplace(key, slot);

        VkDescriptorImageInfo image = {};
        image.sampler = sampler;
        VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_set;
        write.dstBinding = 1;
        write.dstArrayElement = slot;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        write.pImageInfo = &image;
        m_device->Vk().vkUpdateDescriptorSets(m_device->Handle(), 1, &write, 0, nullptr);
        return slot;
    }

    void Bindless::Bind(VkCommandBuffer commands) const {
        m_device->Vk().vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &m_set, 0, nullptr);
    }

    void Bindless::Bind(VkCommandBuffer commands, VkPipelineBindPoint point) const {
        m_device->Vk().vkCmdBindDescriptorSets(commands, point, m_pipelineLayout, 0, 1, &m_set, 0, nullptr);
    }

} // namespace wxl::vulkan::render::core
