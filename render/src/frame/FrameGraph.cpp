// Lightweight Vulkan 1.3 Frame Graph and optional VkQueryPool GPU profiler implementation.

#include "wxl/vulkan/render/frame/FrameGraph.hpp"

#include <algorithm>
#include <format>

namespace wxl::vulkan::render::frame {

    Result<std::unique_ptr<GpuProfiler>> GpuProfiler::Create(rhi::Device& device, const GpuProfilerDesc& desc) {
        std::unique_ptr<GpuProfiler> profiler(new GpuProfiler());
        profiler->m_device = &device;
        profiler->m_maxPasses = (std::max)(desc.maxPasses, 1u);
        profiler->m_slotCount = (std::max)(desc.frameSlots, 1u);
        profiler->m_slots.resize(profiler->m_slotCount);

        VkPhysicalDeviceProperties props = {};
        vkGetPhysicalDeviceProperties(device.Adapter().handle, &props);
        profiler->m_timestampPeriodNs = static_cast<double>(props.limits.timestampPeriod);

        uint32_t validBits = 0u;
        uint32_t familyCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(device.Adapter().handle, &familyCount, nullptr);
        if (familyCount > 0u) {
            std::vector<VkQueueFamilyProperties> families(familyCount);
            vkGetPhysicalDeviceQueueFamilyProperties(device.Adapter().handle, &familyCount, families.data());
            if (device.GraphicsFamily() < familyCount) {
                validBits = families[device.GraphicsFamily()].timestampValidBits;
            }
        }

        if (validBits == 0u || profiler->m_timestampPeriodNs <= 0.0) {
            profiler->m_timestampPeriodNs = 0.0;
            return profiler;
        }
        profiler->m_timestampMask = validBits >= 64u ? ~0ull : ((1ull << validBits) - 1ull);

        VkQueryPoolCreateInfo info = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = profiler->m_slotCount * profiler->m_maxPasses * 2u;

        const VkResult vr = device.Vk().vkCreateQueryPool(device.Handle(), &info, nullptr, &profiler->m_queryPool);
        if (vr != VK_SUCCESS || !profiler->m_queryPool) {
            return Error(std::format("GpuProfiler::Create: vkCreateQueryPool failed ({})", static_cast<int>(vr)), vr);
        }

        return profiler;
    }

    GpuProfiler::~GpuProfiler() {
        if (m_device && m_queryPool) {
            m_device->Vk().vkDestroyQueryPool(m_device->Handle(), m_queryPool, nullptr);
            m_queryPool = VK_NULL_HANDLE;
        }
    }

    void GpuProfiler::BeginFrame(VkCommandBuffer cmd, uint64_t frameIndex) {
        if (!Supported() || !cmd) {
            return;
        }
        m_activeSlot = static_cast<uint32_t>(frameIndex % m_slotCount);
        SlotState& slot = m_slots[m_activeSlot];
        slot.passNames.clear();
        slot.frameIndex = frameIndex;
        slot.hasRecorded = true;

        const uint32_t firstQuery = m_activeSlot * m_maxPasses * 2u;
        m_device->Vk().vkCmdResetQueryPool(cmd, m_queryPool, firstQuery, m_maxPasses * 2u);
    }

    uint32_t GpuProfiler::BeginPass(VkCommandBuffer cmd, std::string_view passName) {
        if (!Supported() || !cmd) {
            return UINT32_MAX;
        }
        SlotState& slot = m_slots[m_activeSlot];
        if (!slot.hasRecorded || slot.passNames.size() >= m_maxPasses) {
            return UINT32_MAX;
        }
        const uint32_t passIndex = static_cast<uint32_t>(slot.passNames.size());
        slot.passNames.emplace_back(passName);
        const uint32_t queryIndex = m_activeSlot * m_maxPasses * 2u + passIndex * 2u;
        m_device->Vk().vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_queryPool, queryIndex);
        return queryIndex;
    }

    void GpuProfiler::EndPass(VkCommandBuffer cmd, uint32_t passToken) {
        if (!Supported() || !cmd || passToken == UINT32_MAX) {
            return;
        }
        m_device->Vk().vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, passToken + 1u);
    }

    bool GpuProfiler::Resolve(std::vector<PassTiming>& out, bool wait) const {
        return ResolveSlot(m_activeSlot, out, wait);
    }

    bool GpuProfiler::ResolveSlot(uint32_t slotIndex, std::vector<PassTiming>& out, bool wait) const {
        out.clear();
        if (!Supported() || slotIndex >= m_slotCount) {
            return false;
        }
        const SlotState& slot = m_slots[slotIndex];
        if (!slot.hasRecorded) {
            return false;
        }
        if (slot.passNames.empty()) {
            return true;
        }

        const uint32_t queryCount = static_cast<uint32_t>(slot.passNames.size()) * 2u;
        const uint32_t firstQuery = slotIndex * m_maxPasses * 2u;
        std::vector<uint64_t> stamps(queryCount, 0ull);
        const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0u);

        const VkResult vr = m_device->Vk().vkGetQueryPoolResults(
            m_device->Handle(), m_queryPool, firstQuery, queryCount,
            stamps.size() * sizeof(uint64_t), stamps.data(), sizeof(uint64_t), flags);
        if (vr != VK_SUCCESS) {
            return false;
        }

        const double ticksToMs = m_timestampPeriodNs * 1e-6;
        out.reserve(slot.passNames.size());
        for (size_t i = 0; i < slot.passNames.size(); ++i) {
            const uint64_t t0 = stamps[i * 2u] & m_timestampMask;
            const uint64_t t1 = stamps[i * 2u + 1u] & m_timestampMask;
            const uint64_t delta = t1 >= t0 ? (t1 - t0) : 0ull;
            out.push_back({ slot.passNames[i], static_cast<double>(delta) * ticksToMs });
        }
        return true;
    }

    void FrameGraph::Clear() {
        m_passes.clear();
    }

    uint32_t FrameGraph::AddPass(PassDesc desc) {
        const uint32_t idx = static_cast<uint32_t>(m_passes.size());
        m_passes.push_back(std::move(desc));
        return idx;
    }

    void FrameGraph::SetEnabled(uint32_t passIndex, bool enabled) {
        if (passIndex < m_passes.size()) {
            m_passes[passIndex].enabled = enabled;
        }
    }

    FrameStats FrameGraph::Execute(const FrameContext& ctx) const {
        FrameStats stats;
        stats.passesDeclared = static_cast<uint32_t>(m_passes.size());

        GpuProfiler* profiler = ctx.profiler ? ctx.profiler : m_profiler;
        const bool timingActive = profiler != nullptr && ctx.commands != VK_NULL_HANDLE && profiler->Supported();
        if (timingActive) {
            profiler->BeginFrame(ctx.commands, ctx.frameIndex);
        }

        std::vector<TargetHandle> handles;
        std::vector<ResourceUse> uses;

        for (const PassDesc& pass : m_passes) {
            if (!pass.enabled) {
                continue;
            }

            if (ctx.targets && ctx.commands && !pass.usages.empty()) {
                handles.clear();
                uses.clear();
                handles.reserve(pass.usages.size());
                uses.reserve(pass.usages.size());
                for (const PassUsage& u : pass.usages) {
                    if (u.target != kInvalidTarget && u.use != ResourceUse::Undefined) {
                        handles.push_back(u.target);
                        uses.push_back(u.use);
                    }
                }
                if (!handles.empty()) {
                    stats.barriersEmitted += ctx.targets->TransitionBatch(
                        ctx.commands, handles.data(), uses.data(), static_cast<uint32_t>(handles.size()));
                }
            }

            const uint32_t stampToken = timingActive ? profiler->BeginPass(ctx.commands, pass.name) : UINT32_MAX;
            if (pass.execute) {
                pass.execute(ctx);
            }
            if (timingActive) {
                profiler->EndPass(ctx.commands, stampToken);
            }
            ++stats.passesExecuted;
        }

        return stats;
    }

} // namespace wxl::vulkan::render::frame
