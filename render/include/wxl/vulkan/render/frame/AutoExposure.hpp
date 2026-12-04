// Adaptive Auto-Exposure compute pipeline for Vulkan 1.3:
// builds a 256-bin log2-luminance histogram from the HDR scene target, computes a percentile-trimmed
// mean log-luminance, converts to physical EV100, and applies frame-rate-independent exponential
// temporal smoothing clamped to [minEv100, maxEv100] to preserve WoW's artistic lighting.

#ifndef WXL_VULKAN_RENDER_FRAME_AUTOEXPOSURE_HPP
#define WXL_VULKAN_RENDER_FRAME_AUTOEXPOSURE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::frame {

    constexpr uint32_t kAutoExposureHistogramBins = 256u;

    /// Persistent GPU auto-exposure state readable by shaders via buffer device address (BDA).
    struct ExposureState {
        float ev100 = 0.0f;         ///< Current temporally adapted EV100 value.
        float exposure = 1.0f;      ///< Linear exposure multiplier applied to HDR scene color.
        float avgLuminance = 0.18f; ///< Trimmed-mean scene luminance computed from the histogram.
        uint32_t validPixels = 0u;  ///< Count of non-black pixels contributing to the histogram.
    };
    static_assert(sizeof(ExposureState) == 16, "ExposureState layout must match AutoExposure.hlsl and PostProcess.hlsl");

    /// Parameters controlling log-luminance histogram binning, trimming, clamping, and temporal smoothing.
    struct AutoExposureParams {
        float minLogLuminance = -8.0f;      ///< Log2 luminance mapped to bin 1 (~0.0039).
        float maxLogLuminance = 6.0f;       ///< Log2 luminance mapped to bin 255 (64.0).
        float lowPercentile = 0.10f;        ///< Lower trimmed-mean percentile [0..1) rejecting dark outliers.
        float highPercentile = 0.90f;       ///< Upper trimmed-mean percentile (low..1] rejecting bright specular outliers.
        float minEv100 = -2.0f;             ///< Minimum adapted EV100 clamp (preserves dark night/dungeon mood).
        float maxEv100 = 8.0f;              ///< Maximum adapted EV100 clamp (preserves bright outdoor contrast).
        float speedUp = 3.0f;               ///< Exponential adaptation speed when scene gets brighter (1/s).
        float speedDown = 1.5f;             ///< Exponential adaptation speed when scene gets darker (1/s).
        float exposureCompensation = 0.0f;  ///< Artistic EV stop bias (+brighter, -darker).
        bool resetAdaptation = false;       ///< When true, snaps immediately to target EV100 (scene cuts/teleports).
    };

    /// Converts linear scene luminance to ISO 100 EV100 (Lagarde/Frostbite K=12.5 calibration).
    inline float LuminanceToEv100(float luminance) {
        const float safeLum = luminance > 1e-5f ? luminance : 1e-5f;
        return std::log2(safeLum * (100.0f / 12.5f));
    }

    /// Converts EV100 (+ optional artistic EV stop compensation) to linear exposure multiplier.
    inline float Ev100ToExposure(float ev100, float exposureCompensation = 0.0f) {
        return 1.0f / (1.2f * std::exp2(ev100 - exposureCompensation));
    }

    /// Frame-rate-independent exponential adaptation step from @p currentEv100 toward @p targetEv100.
    inline float AdaptEv100(float currentEv100, float targetEv100, float deltaSeconds, float speedUp, float speedDown) {
        if (deltaSeconds <= 0.0f) {
            return currentEv100;
        }
        const float speed = targetEv100 > currentEv100 ? speedUp : speedDown;
        const float safeSpeed = speed > 0.0f ? speed : 0.0f;
        const float factor = 1.0f - std::exp(-deltaSeconds * safeSpeed);
        return currentEv100 + (targetEv100 - currentEv100) * factor;
    }

    /// Maps linear luminance into histogram bin [0..255] (bin 0 reserved for near-black pixels).
    inline uint32_t LuminanceToHistogramBin(float luminance, float minLogLum, float maxLogLum) {
        if (luminance < 1e-5f) {
            return 0u;
        }
        const float range = maxLogLum - minLogLum;
        if (range <= 1e-5f) {
            return 1u;
        }
        const float norm = std::clamp((std::log2(luminance) - minLogLum) / range, 0.0f, 1.0f);
        const uint32_t bin = static_cast<uint32_t>(norm * 254.0f + 0.5f) + 1u;
        return (std::min)(bin, kAutoExposureHistogramBins - 1u);
    }

    /// Inverse mapping from histogram bin [1..255] back to log2 luminance.
    inline float HistogramBinToLogLuminance(uint32_t bin, float minLogLum, float maxLogLum) {
        const uint32_t clamped = std::clamp(bin, 1u, kAutoExposureHistogramBins - 1u);
        return minLogLum + (static_cast<float>(clamped - 1u) / 254.0f) * (maxLogLum - minLogLum);
    }

    /// Owns compute pipelines and persistent GPU buffers for 256-bin histogram auto-exposure.
    class AutoExposure {
        public:
        static Result<std::unique_ptr<AutoExposure>> Create(rhi::Device& device,
                                                            rhi::Allocator& allocator,
                                                            core::Bindless& bindless);
        ~AutoExposure();

        AutoExposure(const AutoExposure&) = delete;
        AutoExposure& operator=(const AutoExposure&) = delete;

        /// Appends histogram build + exposure average compute passes to @p graph. Returns passes added (2, or 0 if invalid).
        uint32_t AddPasses(FrameGraph& graph,
                           TargetHandle hdrColor,
                           const AutoExposureParams& params,
                           float deltaSeconds);

        /// Forces the next AddPasses execution to snap directly to target EV100 without temporal lag.
        void Reset() {
            m_initialized = false;
        }

        /// Buffer device address of the persistent GPU ExposureState struct (pass to PostProcessParams::autoExposureAddress).
        uint64_t ExposureBufferAddress() const {
            return m_exposureBuffer.address;
        }

        VkBuffer ExposureBuffer() const {
            return m_exposureBuffer.handle;
        }

        VkBuffer HistogramBuffer() const {
            return m_histogramBuffer.handle;
        }

        static constexpr uint32_t PassCount() {
            return 2u;
        }

        private:
        AutoExposure() = default;

        Result<VkPipeline> CreateComputePipeline(const uint32_t* words, size_t bytes, const char* entry, const char* label);

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        core::Bindless* m_bindless = nullptr;
        VkDescriptorSetLayout m_histSetLayout = VK_NULL_HANDLE;
        VkDescriptorPool m_histPool = VK_NULL_HANDLE;
        VkDescriptorSet m_histSet = VK_NULL_HANDLE;
        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkPipeline m_histogramPipeline = VK_NULL_HANDLE;
        VkPipeline m_averagePipeline = VK_NULL_HANDLE;
        rhi::Buffer m_histogramBuffer;
        rhi::Buffer m_exposureBuffer;
        bool m_initialized = false;
    };

} // namespace wxl::vulkan::render::frame

#endif
