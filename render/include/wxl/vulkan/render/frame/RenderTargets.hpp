// Off-screen render target pool for Vulkan 1.3:
// manages named GPU targets (HDR RGBA16F color, SDR color, lightweight G-Buffer normals/roughness
// and motion vectors, depth) with VMA allocation, bindless sampled slots, automatic resize,
// deferred safe destruction through core::Frames, and synchronization2 layout tracking.

#ifndef WXL_VULKAN_RENDER_FRAME_RENDERTARGETS_HPP
#define WXL_VULKAN_RENDER_FRAME_RENDERTARGETS_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::frame {

    using TargetHandle = uint32_t;
    constexpr TargetHandle kInvalidTarget = UINT32_MAX;
    constexpr uint32_t kMaxBloomMips = 5u;

    struct Extent2D {
        uint32_t width = 1;
        uint32_t height = 1;

        bool operator==(const Extent2D&) const = default;
    };

    /// Returns true if @p format contains a depth aspect.
    constexpr bool FormatHasDepth(VkFormat format) {
        switch (format) {
            case VK_FORMAT_D16_UNORM:
            case VK_FORMAT_X8_D24_UNORM_PACK32:
            case VK_FORMAT_D32_SFLOAT:
            case VK_FORMAT_D16_UNORM_S8_UINT:
            case VK_FORMAT_D24_UNORM_S8_UINT:
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
                return true;
            default:
                return false;
        }
    }

    /// Returns true if @p format contains a stencil aspect (for semantic 8-bit stencil sampling).
    constexpr bool FormatHasStencil(VkFormat format) {
        switch (format) {
            case VK_FORMAT_S8_UINT:
            case VK_FORMAT_D16_UNORM_S8_UINT:
            case VK_FORMAT_D24_UNORM_S8_UINT:
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
                return true;
            default:
                return false;
        }
    }

    /// Computes dimensions of bloom/pyramid level @p level (0 = half-res, 1 = quarter-res, ...), clamped to >= 1x1.
    constexpr Extent2D BloomMipExtent(uint32_t fullWidth, uint32_t fullHeight, uint32_t level) {
        const uint32_t shift = level + 1u;
        const uint32_t w = shift >= 32u ? 1u : (fullWidth >> shift);
        const uint32_t h = shift >= 32u ? 1u : (fullHeight >> shift);
        return { w > 0u ? w : 1u, h > 0u ? h : 1u };
    }

    /// Computes the effective number of bloom mip levels for @p fullWidth x @p fullHeight (clamped to 0..kMaxBloomMips).
    constexpr uint32_t ComputeBloomMipCount(uint32_t fullWidth, uint32_t fullHeight, uint32_t requested) {
        if (requested == 0u) {
            return 0u;
        }
        const uint32_t cap = requested > kMaxBloomMips ? kMaxBloomMips : requested;
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < cap; ++i) {
            ++count;
            const Extent2D ext = BloomMipExtent(fullWidth, fullHeight, i);
            if (ext.width <= 1u && ext.height <= 1u) {
                break;
            }
        }
        return count;
    }

    /// Logical usage of a frame target inside a render pass (maps to Vulkan 1.3 layout, stage, and access masks).
    enum class ResourceUse : uint8_t {
        Undefined = 0,
        WriteColor,
        WriteDepth,
        ReadSampledFragment,
        ReadSampledCompute,
        ReadWriteStorageCompute,
        TransferSrc,
        TransferDst,
    };

    struct BarrierState {
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;

        bool operator==(const BarrierState&) const = default;
    };

    /// Translates a logical @p use and whether the target is depth into exact Vulkan 1.3 synchronization2 state.
    BarrierState StateForUse(ResourceUse use, bool isDepth);

    struct TargetDesc {
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        uint32_t width = 1;
        uint32_t height = 1;
        uint32_t mips = 1;
        uint32_t layers = 1;
        VkImageUsageFlags usage = 0;
        bool isDepth = false;
        bool hasStencil = false;
        bool bindlessSampled = true;
        const char* name = nullptr;

        bool SameAllocation(const TargetDesc& o) const {
            return format == o.format && width == o.width && height == o.height && mips == o.mips &&
                   layers == o.layers && usage == o.usage && isDepth == o.isDepth &&
                   hasStencil == o.hasStencil && bindlessSampled == o.bindlessSampled;
        }

        /// HDR scene color target (RGBA16F, sampled + attachment + storage + transfer).
        static TargetDesc HdrColor(uint32_t w, uint32_t h, const char* label = "scene-hdr") {
            TargetDesc d;
            d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }

        /// Half-resolution HDR target (RGBA16F, sampled + attachment + storage + transfer).
        static TargetDesc HalfResHdr(uint32_t fullW, uint32_t fullH, const char* label = "scene-hdr-half") {
            const Extent2D ext = BloomMipExtent(fullW, fullH, 0u);
            TargetDesc d;
            d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            d.width = ext.width;
            d.height = ext.height;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }

        /// Single mip target in a Dual-Kawase / Jimenez bloom chain (level 0 = half-res, sampled + color attachment).
        static TargetDesc BloomLevel(uint32_t fullW, uint32_t fullH, uint32_t level,
                                     VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT, const char* label = "post-bloom") {
            const Extent2D ext = BloomMipExtent(fullW, fullH, level);
            TargetDesc d;
            d.format = fmt;
            d.width = ext.width;
            d.height = ext.height;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            d.name = label;
            return d;
        }

        /// SDR presentation/post-tonemap target (BGRA8 UNORM, sampled + attachment + transfer).
        static TargetDesc SdrColor(uint32_t w, uint32_t h, const char* label = "scene-sdr") {
            TargetDesc d;
            d.format = VK_FORMAT_B8G8R8A8_UNORM;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }

        /// Lightweight G-Buffer normal + roughness target (A2B10G10R10 UNORM, sampled + attachment).
        static TargetDesc NormalRoughness(uint32_t w, uint32_t h, const char* label = "gbuf-normal-roughness") {
            TargetDesc d;
            d.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }

        /// Screen-space motion vector target (RG16F, sampled + attachment + storage).
        static TargetDesc MotionVectors(uint32_t w, uint32_t h, const char* label = "gbuf-motion") {
            TargetDesc d;
            d.format = VK_FORMAT_R16G16_SFLOAT;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }

        /// Hardware depth target (D32_SFLOAT by default, sampled + depth attachment).
        static TargetDesc Depth(uint32_t w, uint32_t h, VkFormat fmt = VK_FORMAT_D32_SFLOAT, const char* label = "scene-depth") {
            TargetDesc d;
            d.format = fmt;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            d.isDepth = true;
            d.hasStencil = FormatHasStencil(fmt);
            d.name = label;
            return d;
        }

        /// Hardware depth + 8-bit semantic stencil target (D24_UNORM_S8_UINT with automatic GPU fallback to D32_SFLOAT_S8_UINT).
        static TargetDesc DepthStencil(uint32_t w, uint32_t h, VkFormat fmt = VK_FORMAT_D24_UNORM_S8_UINT,
                                       const char* label = "scene-depth-stencil") {
            TargetDesc d;
            d.format = fmt;
            d.width = w;
            d.height = h;
            d.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            d.isDepth = true;
            d.hasStencil = FormatHasStencil(fmt);
            d.name = label;
            return d;
        }

        /// Tileable blue-noise texture (or 2D array when slices > 1) for stochastic dithering, volumetrics, and GTAO.
        static TargetDesc BlueNoise(uint32_t size = 64u, uint32_t slices = 1u, const char* label = "blue-noise") {
            TargetDesc d;
            d.format = VK_FORMAT_R8G8B8A8_UNORM;
            d.width = size;
            d.height = size;
            d.layers = slices > 0u ? slices : 1u;
            d.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            d.name = label;
            return d;
        }
    };

    struct Target {
        std::string name;
        TargetDesc desc;
        rhi::Image image;
        VkImageView view = VK_NULL_HANDLE;             ///< Primary sampled/attachment view (color or depth aspect).
        VkImageView stencilView = VK_NULL_HANDLE;      ///< Optional STENCIL-only view when format has a stencil aspect.
        VkImageView depthStencilView = VK_NULL_HANDLE; ///< Optional DEPTH|STENCIL attachment view for dynamic rendering.
        uint32_t bindlessSlot = core::kNoSlot;         ///< Bindless slot for primary view.
        uint32_t stencilBindlessSlot = core::kNoSlot;  ///< Optional bindless slot for stencilView (8-bit semantic masks).
        BarrierState state;
    };

    /// Owns named off-screen render targets, tracks their Vulkan 1.3 layouts, and retires old images safely on resize.
    class TargetPool {
        public:
        TargetPool(rhi::Device& device, rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames = nullptr);
        ~TargetPool();

        TargetPool(const TargetPool&) = delete;
        TargetPool& operator=(const TargetPool&) = delete;

        /// Finds an existing target by name or creates it; reallocates safely if @p desc changed (size/format/usage).
        Result<TargetHandle> Ensure(std::string_view name, const TargetDesc& desc);

        /// Looks up a target by name (kInvalidTarget when absent).
        TargetHandle Find(std::string_view name) const;

        /// Returns the target record for @p handle (null when invalid).
        const Target* Get(TargetHandle handle) const;
        Target* Get(TargetHandle handle);

        /// Emits a Vulkan 1.3 image barrier if the target's tracked state differs from @p next (or when @p forceWriteHazard).
        /// Returns true if a barrier was recorded into @p cmd.
        bool Transition(VkCommandBuffer cmd, TargetHandle handle, ResourceUse next);

        /// Records a batch of transitions in a single vkCmdPipelineBarrier2 call. Returns the number of barriers emitted.
        uint32_t TransitionBatch(VkCommandBuffer cmd, const TargetHandle* handles, const ResourceUse* uses, uint32_t count);

        /// Resets tracked layouts to UNDEFINED (e.g. if an external pass discarded contents).
        void ResetLayouts();

        /// Releases every target immediately (caller ensures GPU idle) or via Frames::Defer when attached.
        void Clear();

        uint32_t Count() const {
            return static_cast<uint32_t>(m_targets.size());
        }

        private:
        VkFormat ResolveFormat(const TargetDesc& desc) const;
        Result<bool> AllocateTarget(Target& slot, const TargetDesc& desc);
        void RetireTarget(Target& slot);

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        core::Bindless* m_bindless = nullptr;
        core::Frames* m_frames = nullptr;
        std::vector<Target> m_targets;
    };

} // namespace wxl::vulkan::render::frame

#endif
