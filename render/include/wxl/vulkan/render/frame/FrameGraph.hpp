// Lightweight Vulkan 1.3 Frame Graph / pass runner:
// gives native renderer modules (terrain, wmo, m2, shadows, atmosphere, HDR/G-Buffer) a single
// pass declaration & barrier execution surface independent of the legacy DX9 replay path.

#ifndef WXL_VULKAN_RENDER_FRAME_FRAMEGRAPH_HPP
#define WXL_VULKAN_RENDER_FRAME_FRAMEGRAPH_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::frame {

    /// Resolved GPU execution duration for a single timed FrameGraph pass.
    struct PassTiming {
        std::string name;
        double gpuMs = 0.0;
    };

    /// Configuration for GpuProfiler's per-slot Vulkan timestamp query pool.
    struct GpuProfilerDesc {
        uint32_t maxPasses = 64u;   ///< Maximum timed passes per frame slot (2 timestamp queries per pass).
        uint32_t frameSlots = 3u;   ///< Ring slots for frames in flight.
    };

    /// Optional Vulkan 1.3 VkQueryPool GPU timestamp profiler for FrameGraph passes.
    class GpuProfiler {
        public:
        static Result<std::unique_ptr<GpuProfiler>> Create(rhi::Device& device, const GpuProfilerDesc& desc = {});
        ~GpuProfiler();

        GpuProfiler(const GpuProfiler&) = delete;
        GpuProfiler& operator=(const GpuProfiler&) = delete;

        /// Resets the query range for @p frameIndex's slot at the start of command recording.
        void BeginFrame(VkCommandBuffer cmd, uint64_t frameIndex);

        /// Writes a start timestamp for @p passName; returns UINT32_MAX when full or unsupported.
        uint32_t BeginPass(VkCommandBuffer cmd, std::string_view passName);

        /// Writes an end timestamp for a pass token returned by BeginPass.
        void EndPass(VkCommandBuffer cmd, uint32_t passToken);

        /// Resolves GPU timings for the most recently recorded frame slot into @p out.
        bool Resolve(std::vector<PassTiming>& out, bool wait = true) const;

        /// Resolves GPU timings for a specific frame slot into @p out.
        bool ResolveSlot(uint32_t slotIndex, std::vector<PassTiming>& out, bool wait = true) const;

        uint32_t MaxPasses() const {
            return m_maxPasses;
        }

        uint32_t SlotCount() const {
            return m_slotCount;
        }

        uint32_t ActiveSlot() const {
            return m_activeSlot;
        }

        double TimestampPeriodNs() const {
            return m_timestampPeriodNs;
        }

        bool Supported() const {
            return m_queryPool != VK_NULL_HANDLE && m_timestampPeriodNs > 0.0;
        }

        private:
        GpuProfiler() = default;

        struct SlotState {
            std::vector<std::string> passNames;
            uint64_t frameIndex = 0;
            bool hasRecorded = false;
        };

        rhi::Device* m_device = nullptr;
        VkQueryPool m_queryPool = VK_NULL_HANDLE;
        uint32_t m_maxPasses = 0;
        uint32_t m_slotCount = 0;
        uint32_t m_activeSlot = 0;
        double m_timestampPeriodNs = 0.0;
        uint64_t m_timestampMask = ~0ull;
        std::vector<SlotState> m_slots;
    };

    /// Declares a pass's expected usage of a named target in TargetPool.
    struct PassUsage {
        TargetHandle target = kInvalidTarget;
        ResourceUse use = ResourceUse::Undefined;
    };

    /// Per-frame execution context handed to every pass callback.
    struct FrameContext {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        TargetPool* targets = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t frameIndex = 0;
        GpuProfiler* profiler = nullptr;
    };

    using PassCallback = std::function<void(const FrameContext&)>;

    struct PassDesc {
        std::string name;
        std::vector<PassUsage> usages;
        PassCallback execute;
        bool enabled = true;
    };

    struct FrameStats {
        uint32_t passesDeclared = 0;
        uint32_t passesExecuted = 0;
        uint32_t barriersEmitted = 0;
    };

    /// Ordered pass list that emits batched Vulkan 1.3 synchronization2 barriers before each enabled pass.
    class FrameGraph {
        public:
        void Clear();

        /// Optionally attaches a GPU timestamp profiler used by Execute when FrameContext::profiler is null.
        void AttachProfiler(GpuProfiler* profiler) {
            m_profiler = profiler;
        }

        GpuProfiler* Profiler() const {
            return m_profiler;
        }

        /// Appends a render or compute pass to this frame's execution list.
        uint32_t AddPass(PassDesc desc);

        /// Enables or disables a previously added pass by index.
        void SetEnabled(uint32_t passIndex, bool enabled);

        /// Executes all enabled passes in declaration order, automatically transitioning declared targets.
        FrameStats Execute(const FrameContext& ctx) const;

        uint32_t PassCount() const {
            return static_cast<uint32_t>(m_passes.size());
        }

        const PassDesc* PassAt(uint32_t index) const {
            return index < m_passes.size() ? &m_passes[index] : nullptr;
        }

        private:
        std::vector<PassDesc> m_passes;
        GpuProfiler* m_profiler = nullptr;
    };

} // namespace wxl::vulkan::render::frame

#endif
