// Modern Vulkan 1.3 HDR Post-Process pipeline:
// Dual-Kawase / Jimenez 13-tap bloom (Karis prefilter + downsample + additive 9-tap tent upsample)
// and ACES / AgX / Khronos PBR Neutral tonemapping with sRGB encode, triangular IGN dithering,
// and G-Buffer / HDR diagnostic debug views.

#ifndef WXL_VULKAN_RENDER_FRAME_POSTPROCESS_HPP
#define WXL_VULKAN_RENDER_FRAME_POSTPROCESS_HPP

#include <cstdint>
#include <memory>
#include <unordered_map>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::frame {

    enum class TonemapOperator : uint32_t {
        None = 0,
        Aces = 1,
        AgX = 2,
        Neutral = 3,
    };

    enum class PostDebugView : uint32_t {
        Final = 0,
        HdrLuminance = 1,
        BloomOnly = 2,
        GBufferNormals = 3,
        GBufferRoughness = 4,
        MotionVectors = 5,
        LinearDepth = 6,
        StencilCategory = 7,
        HiZ = 8,
    };

    using DebugView = PostDebugView;

    struct PostProcessParams {
        float exposure = 1.0f;            ///< Linear exposure multiplier / bias applied to HDR scene color.
        float bloomStrength = 0.05f;      ///< Additive bloom composite weight (0 disables bloom passes).
        float bloomThreshold = 1.0f;      ///< Brightness threshold for bloom extraction.
        float bloomKnee = 0.5f;           ///< Soft-knee transition width around bloomThreshold.
        uint32_t bloomMipCount = 5u;      ///< Number of bloom pyramid levels (clamped to 0..kMaxBloomMips).
        TonemapOperator tonemapOperator = TonemapOperator::Aces;
        float ditherStrength = 1.0f;      ///< Triangular IGN dithering amplitude in 8-bit LSB units (0 disables).
        uint32_t debugView = 0u;          ///< 0=final, 1=HDR lum, 2=bloom, 3=normals, 4=roughness, 5=motion, 6=linear depth, 7=stencil, 8=Hi-Z.
        uint64_t autoExposureAddress = 0u; ///< Optional BDA of GPU ExposureState (when non-zero, multiplies params.exposure).
    };

    /// Computes how many bloom mip levels will be allocated for @p fullWidth x @p fullHeight under @p params.
    constexpr uint32_t EffectiveBloomMips(uint32_t fullWidth, uint32_t fullHeight, const PostProcessParams& params) {
        const bool wantBloom =
            params.bloomMipCount > 0u &&
            (params.bloomStrength > 0.0f || params.debugView == static_cast<uint32_t>(PostDebugView::BloomOnly));
        return wantBloom ? ComputeBloomMipCount(fullWidth, fullHeight, params.bloomMipCount) : 0u;
    }

    /// Computes the exact number of FrameGraph passes PostProcess::AddPasses will emit.
    constexpr uint32_t PostProcessPassCount(uint32_t fullWidth, uint32_t fullHeight, const PostProcessParams& params) {
        const uint32_t mips = EffectiveBloomMips(fullWidth, fullHeight, params);
        return mips > 0u ? (2u * mips) : 1u;
    }

    /// Owns cached Vulkan 1.3 dynamic-rendering pipelines for HDR bloom and ACES/AgX/Neutral tonemapping.
    class PostProcess {
        public:
        static Result<std::unique_ptr<PostProcess>> Create(rhi::Device& device, core::Bindless& bindless);
        ~PostProcess();

        PostProcess(const PostProcess&) = delete;
        PostProcess& operator=(const PostProcess&) = delete;

        /// Ensures bloom mip targets in @p targets and appends Bloom Prefilter -> Downsample -> Upsample -> Tonemap
        /// passes to @p graph. Returns the number of passes added.
        Result<uint32_t> AddPasses(FrameGraph& graph,
                                   TargetPool& targets,
                                   TargetHandle hdrColor,
                                   TargetHandle sdrOut,
                                   const PostProcessParams& params,
                                   TargetHandle normalRoughness = kInvalidTarget,
                                   TargetHandle motionVectors = kInvalidTarget,
                                   TargetHandle linearDepth = kInvalidTarget,
                                   TargetHandle depthStencil = kInvalidTarget);

        VkPipelineLayout PipelineLayout() const {
            return m_pipelineLayout;
        }

        uint32_t LinearSampler() const {
            return m_linearSampler;
        }

        private:
        PostProcess() = default;

        Result<VkShaderModule> CreateShaderModule(const uint32_t* words, size_t bytes, const char* label);
        Result<VkPipeline> CreateFullscreenPipeline(VkShaderModule vs, VkShaderModule ps, const char* psEntry,
                                                    VkFormat colorFormat, bool additiveBlend, const char* label);
        VkPipeline TonemapPipelineFor(VkFormat format);

        rhi::Device* m_device = nullptr;
        core::Bindless* m_bindless = nullptr;
        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkShaderModule m_vsModule = VK_NULL_HANDLE;
        VkShaderModule m_tonemapModule = VK_NULL_HANDLE;
        VkPipeline m_bloomPrefilterPipeline = VK_NULL_HANDLE;
        VkPipeline m_bloomDownsamplePipeline = VK_NULL_HANDLE;
        VkPipeline m_bloomUpsamplePipeline = VK_NULL_HANDLE;
        std::unordered_map<VkFormat, VkPipeline> m_tonemapPipelines;
        uint32_t m_linearSampler = core::kNoSlot;
    };

} // namespace wxl::vulkan::render::frame

#endif
