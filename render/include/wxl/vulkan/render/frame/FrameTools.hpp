// Shared Vulkan 1.3 frame utility passes & noise assets for wxl-vulkan-render-frame:
//   1. Spatio-Temporal Blue Noise (64x64x64 R8_UNORM 2D array, bindless, deterministic CPU generator)
//   2. Half-Res Depth Downsample (R32G32B32A32_SFLOAT: min, max, avg, checker)
//      + 2x2 Joint Bilateral Upsample (depth + optional G-Buffer normal + optional 8-bit stencil guided)
//   3. SceneColorPyramid (13-tap Jimenez prefiltered mip-chain of opaque HDR scene color for SSR / refraction)

#ifndef WXL_VULKAN_RENDER_FRAME_FRAMETOOLS_HPP
#define WXL_VULKAN_RENDER_FRAME_FRAMETOOLS_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::frame {

    constexpr uint32_t kBlueNoiseSize = 64u;
    constexpr uint32_t kBlueNoiseSlices = 64u;
    constexpr uint32_t kMaxScenePyramidMips = kMaxBloomMips;
    constexpr const char* kBlueNoiseTargetName = "stbn-blue-noise";
    constexpr const char* kHalfResDepthTargetName = "half-res-depth";

    /// Computes ceiling half-resolution dimensions ((w+1)/2 x (h+1)/2), clamped to >= 1x1.
    constexpr Extent2D HalfResExtent(uint32_t fullWidth, uint32_t fullHeight) {
        const uint32_t w = fullWidth > 0u ? (fullWidth + 1u) / 2u : 1u;
        const uint32_t h = fullHeight > 0u ? (fullHeight + 1u) / 2u : 1u;
        return { w, h };
    }

    /// Returns the TargetDesc for the half-resolution depth target (RGBA32F: min, max, avg, checker).
    inline TargetDesc HalfResDepthDesc(uint32_t fullW, uint32_t fullH, const char* label = kHalfResDepthTargetName) {
        const Extent2D ext = HalfResExtent(fullW, fullH);
        TargetDesc d;
        d.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        d.width = ext.width;
        d.height = ext.height;
        d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        d.name = label;
        return d;
    }

    /// Returns the TargetPool name for scene color pyramid mip @p level (0..kMaxScenePyramidMips-1).
    const char* ScenePyramidTargetName(uint32_t level);

    /// Deterministic CPU generator for a tileable Spatio-Temporal Blue Noise volume (size x size x slices, R8_UNORM).
    /// Generates independent toroidal Void-and-Cluster blue-noise tiles and expands them across slices via dihedral
    /// symmetries and R2 toroidal offsets so every slice preserves exact uniformity and blue-noise spatial spectrum
    /// while remaining temporally decorrelated across slices.
    void GenerateSpatioTemporalBlueNoise(uint8_t* dst,
                                         uint32_t size = kBlueNoiseSize,
                                         uint32_t slices = kBlueNoiseSlices,
                                         uint32_t seed = 0x57B4868u);

    /// Convenience overload returning a newly allocated size * size * slices buffer.
    std::vector<uint8_t> GenerateSpatioTemporalBlueNoise(uint32_t size = kBlueNoiseSize,
                                                         uint32_t slices = kBlueNoiseSlices,
                                                         uint32_t seed = 0x57B4868u);

    enum class HalfResDepthChannel : uint32_t {
        Avg = 0,
        Min = 1,
        Max = 2,
        Checker = 3,
    };

    struct BilateralUpsampleParams {
        float depthWeight = 32.0f;    ///< Relative depth similarity sharpness (higher = stricter edge preservation).
        float normalPower = 16.0f;    ///< Normal dot-product exponent (0 disables normal weighting).
        uint32_t stencilMask = 0xFFu; ///< Bitmask applied to 8-bit stencil comparison (0 disables stencil test).
        HalfResDepthChannel depthChannel = HalfResDepthChannel::Avg; ///< Which half-res depth channel to compare against.
        bool additiveBlend = false;   ///< When true, additively blends upsampled result onto dstOut.
    };

    struct SceneColorPyramidParams {
        uint32_t mipCount = kMaxScenePyramidMips; ///< Requested pyramid levels (clamped to 1..kMaxScenePyramidMips).
        bool karisFirstMip = false;               ///< Optional Karis firefly suppression on mip 0.
    };

    struct SceneColorPyramidResult {
        uint32_t mipCount = 0u;
        uint32_t passesAdded = 0u;
        std::array<TargetHandle, kMaxScenePyramidMips> mips = {
            kInvalidTarget, kInvalidTarget, kInvalidTarget, kInvalidTarget, kInvalidTarget,
        };
    };

    /// Owns cached Vulkan 1.3 dynamic-rendering pipelines and STBN upload helper for wxl-vulkan-render-frame tools.
    class FrameTools {
        public:
        static Result<std::unique_ptr<FrameTools>> Create(rhi::Device& device,
                                                          rhi::Allocator& allocator,
                                                          core::Bindless& bindless,
                                                          core::Frames* frames = nullptr);
        ~FrameTools();

        FrameTools(const FrameTools&) = delete;
        FrameTools& operator=(const FrameTools&) = delete;

        /// Ensures the 64x64x64 R8_UNORM STBN 2D array exists in @p targets and uploads it on @p cmd if not yet uploaded.
        /// Retires the staging buffer automatically via core::Frames when provided at Create() time (else kept until destruction).
        Result<TargetHandle> EnsureBlueNoise(VkCommandBuffer cmd, TargetPool& targets);

        /// Overload returning the allocated staging buffer in @p stagingOut for explicit caller lifetime management.
        Result<TargetHandle> EnsureBlueNoise(VkCommandBuffer cmd, TargetPool& targets, rhi::Buffer& stagingOut);

        /// Returns the bindless sampled-image slot of the uploaded STBN 2D array (core::kNoSlot if unavailable).
        uint32_t BlueNoiseSlot(const TargetPool& targets) const;

        TargetHandle BlueNoiseTarget() const {
            return m_blueNoiseTarget;
        }

        /// Ensures the half-res RGBA32F depth target (min, max, avg, checker) and appends PsHalfResDepth to @p graph.
        Result<TargetHandle> AddHalfResDepthPass(FrameGraph& graph,
                                                 TargetPool& targets,
                                                 TargetHandle fullDepth,
                                                 std::string_view halfDepthName = kHalfResDepthTargetName);

        /// Appends PsBilateralUpsample to @p graph: 2x2 joint bilateral upsample from @p halfColor to @p dstOut
        /// guided by @p halfDepth, @p fullDepth, optional @p normalRoughness, and optional @p depthStencilForStencil.
        /// If @p depthStencilForStencil is kInvalidTarget and @p fullDepth itself carries a stencil view, that stencil
        /// view is used automatically (unless params.stencilMask == 0).
        Result<uint32_t> AddBilateralUpsamplePass(FrameGraph& graph,
                                                  TargetPool& targets,
                                                  TargetHandle halfColor,
                                                  TargetHandle halfDepth,
                                                  TargetHandle fullDepth,
                                                  TargetHandle dstOut,
                                                  const BilateralUpsampleParams& params = {},
                                                  TargetHandle normalRoughness = kInvalidTarget,
                                                  TargetHandle depthStencilForStencil = kInvalidTarget);

        /// Ensures up to 5 half-res HDR mip targets ("scene-pyramid-mip-0..N") in @p targets and appends
        /// 13-tap Jimenez downsample passes from @p opaqueHdrColor to @p graph.
        Result<SceneColorPyramidResult> AddSceneColorPyramidPasses(FrameGraph& graph,
                                                                   TargetPool& targets,
                                                                   TargetHandle opaqueHdrColor,
                                                                   const SceneColorPyramidParams& params = {});

        VkPipelineLayout PipelineLayout() const {
            return m_pipelineLayout;
        }

        uint32_t LinearSampler() const {
            return m_linearSampler;
        }

        private:
        FrameTools() = default;

        struct PipelineKey {
            VkFormat format = VK_FORMAT_UNDEFINED;
            bool additiveBlend = false;

            bool operator==(const PipelineKey&) const = default;
        };

        struct PipelineKeyHash {
            size_t operator()(const PipelineKey& k) const {
                return (static_cast<size_t>(k.format) << 1u) ^ static_cast<size_t>(k.additiveBlend ? 1u : 0u);
            }
        };

        Result<VkShaderModule> CreateShaderModule(const uint32_t* words, size_t bytes, const char* label);
        Result<VkPipeline> CreateFullscreenPipeline(VkShaderModule vs, VkShaderModule ps, const char* psEntry,
                                                    VkFormat colorFormat, bool additiveBlend, const char* label);
        VkPipeline BilateralPipelineFor(VkFormat format, bool additiveBlend);
        VkPipeline PyramidPipelineFor(VkFormat format);
        Result<TargetHandle> EnsureBlueNoiseInternal(VkCommandBuffer cmd, TargetPool& targets, rhi::Buffer* callerStagingOut);

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        core::Bindless* m_bindless = nullptr;
        core::Frames* m_frames = nullptr;

        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkShaderModule m_vsModule = VK_NULL_HANDLE;
        VkShaderModule m_bilateralModule = VK_NULL_HANDLE;
        VkShaderModule m_pyramidModule = VK_NULL_HANDLE;
        VkPipeline m_halfResDepthPipeline = VK_NULL_HANDLE;
        std::unordered_map<PipelineKey, VkPipeline, PipelineKeyHash> m_bilateralPipelines;
        std::unordered_map<VkFormat, VkPipeline> m_pyramidPipelines;
        uint32_t m_linearSampler = core::kNoSlot;

        TargetHandle m_blueNoiseTarget = kInvalidTarget;
        VkImage m_blueNoiseUploadedImage = VK_NULL_HANDLE;
        std::vector<uint8_t> m_blueNoiseCpuCache;
        std::vector<rhi::Buffer> m_retainedStagingBuffers;
    };

} // namespace wxl::vulkan::render::frame

#endif
