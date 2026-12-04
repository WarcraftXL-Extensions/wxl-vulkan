// The one descriptor set every pipeline binds: an array of sampled images and an array of samplers,
// written once per texture and once per distinct sampler, never per draw. A draw names its textures by
// their slot (a 32-bit index) in its push constants.
//
// Binding 0: sampled images, UPDATE_AFTER_BIND, PARTIALLY_BOUND, VARIABLE_DESCRIPTOR_COUNT.
// Binding 1: samplers, UPDATE_AFTER_BIND, PARTIALLY_BOUND.
// Push constants: kPushBytes, visible to every stage.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_CORE_BINDLESS_HPP
#define WXL_VULKAN_RENDER_CORE_BINDLESS_HPP

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::core {

    constexpr uint32_t kPushBytes = 128; ///< the minimum every Vulkan device guarantees
    /// Explicit active stages for push constants (avoids VK_SHADER_STAGE_ALL quirks on NVIDIA drivers).
    constexpr VkShaderStageFlags kPushStages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
    constexpr uint32_t kNoSlot = UINT32_MAX;

    struct BindlessDesc {
        uint32_t images = 65536; ///< an estimate, not tuned; clamped to the device's limits
        uint32_t samplers = 256; ///< an estimate, not tuned; distinct sampler states are few
    };

    /// A sampler's state, compared as bytes: keep it free of padding.
    struct SamplerKey {
        uint8_t magFilter = VK_FILTER_LINEAR;
        uint8_t minFilter = VK_FILTER_LINEAR;
        uint8_t mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        uint8_t addressU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        uint8_t addressV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        uint8_t addressW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        uint8_t anisotropy = 1; ///< 1 for none, up to 16
        uint8_t compare = 0;    ///< 0 for none, else VkCompareOp + 1
        float mipBias = 0.0f;
        float maxLod = VK_LOD_CLAMP_NONE;

        bool operator==(const SamplerKey&) const = default;
    };

    class Bindless {
        public:
        static Result<std::unique_ptr<Bindless>> Create(rhi::Device& device, const BindlessDesc& desc);

        ~Bindless();
        Bindless(const Bindless&) = delete;
        Bindless& operator=(const Bindless&) = delete;

        VkDescriptorSetLayout Layout() const {
            return m_layout;
        }

        VkPipelineLayout PipelineLayout() const {
            return m_pipelineLayout;
        }

        VkDescriptorSet Set() const {
            return m_set;
        }

        /// Writes @p view (in SHADER_READ_ONLY_OPTIMAL) into a free slot; kNoSlot when full.
        uint32_t AddImage(VkImageView view);

        /// Frees @p slot once the GPU is past the frame being recorded.
        void RemoveImage(uint32_t slot, Frames& frames);

        /// Frees @p slot now: the caller knows the GPU no longer reads it (a set of its own with its own frames).
        void FreeImage(uint32_t slot);

        /// The slot of the sampler for @p key, made the first time. kNoSlot when full.
        uint32_t Sampler(const SamplerKey& key);

        /// Binds the set and the layout for graphics on @p commands.
        void Bind(VkCommandBuffer commands) const;
        /// The set bound at @p point (VK_PIPELINE_BIND_POINT_COMPUTE for the native compute passes).
        void Bind(VkCommandBuffer commands, VkPipelineBindPoint point) const;

        uint32_t ImageCapacity() const {
            return m_imageCapacity;
        }

        uint32_t ImagesInUse() const {
            return m_imageNext - static_cast<uint32_t>(m_freeImages.size());
        }

        private:
        Bindless() = default;

        struct SamplerHash {
            size_t operator()(const SamplerKey& key) const;
        };

        rhi::Device* m_device = nullptr;
        VkDescriptorSetLayout m_layout = VK_NULL_HANDLE;
        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkDescriptorPool m_pool = VK_NULL_HANDLE;
        VkDescriptorSet m_set = VK_NULL_HANDLE;
        uint32_t m_imageCapacity = 0;
        uint32_t m_samplerCapacity = 0;
        uint32_t m_imageNext = 0;
        std::vector<uint32_t> m_freeImages;
        std::vector<VkSampler> m_samplers;
        std::unordered_map<SamplerKey, uint32_t, SamplerHash> m_samplerSlots;
    };

} // namespace wxl::vulkan::render::core

#endif
