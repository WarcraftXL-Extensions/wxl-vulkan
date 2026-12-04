// The GPU time of each frame, and of each of its render passes: pairs of timestamps written per frame slot and read
// back when the slot comes round again (Frames::Begin has waited for it), so the figure is that of the frame before
// (in the shared way the host does not wait for the GPU).
//
// LIVE: the figures go to the gateway's log (GxSessionTimes). The offline tool writes the same stamps and ignores them.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    void ReplayExecutor::TimestampBegin() {
        const auto& vk = m_device->Vk();
        if (!m_tsPool) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(m_device->Adapter().handle, &props);
            m_tsPeriodUs = static_cast<double>(props.limits.timestampPeriod) / 1000.0;
            VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 16;
            VkQueryPoolCreateInfo pi = qi;
            pi.queryCount = 8 * kPassStamps * 2;
            if (vk.vkCreateQueryPool(m_device->Handle(), &pi, nullptr, &m_passPool) != VK_SUCCESS) m_passPool = VK_NULL_HANDLE;
            m_tsPasses.assign(8, {});
            if (vk.vkCreateQueryPool(m_device->Handle(), &qi, nullptr, &m_tsPool) != VK_SUCCESS) {
                m_tsPool = VK_NULL_HANDLE;
                return;
            }
            m_tsWritten.assign(8, 0);
        }
        int32_t idx = -1;
        for (size_t i = 0; i < m_tsSlots.size(); i++) {
            if (m_tsSlots[i] == m_slot) idx = static_cast<int32_t>(i);
        }
        if (idx < 0) {
            if (m_tsSlots.size() >= 8) return;
            m_tsSlots.push_back(m_slot);
            idx = static_cast<int32_t>(m_tsSlots.size() - 1);
        }
        if (m_tsWritten[idx]) {
            uint64_t stamps[2] = {};
            if (vk.vkGetQueryPoolResults(m_device->Handle(), m_tsPool, static_cast<uint32_t>(idx) * 2, 2, sizeof(stamps), stamps,
                                         sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && stamps[1] >= stamps[0]) {
                m_lastGpuUs = static_cast<double>(stamps[1] - stamps[0]) * m_tsPeriodUs;
                // Without the part that overlapped the frame before (its start stamp is written as soon as its command
                // buffer starts, while the GPU may still be on the frame before).
                const uint64_t from      = (std::max)(stamps[0], m_prevEndTick);
                const double   exclusive = stamps[1] > from ? static_cast<double>(stamps[1] - from) * m_tsPeriodUs : 0.0;
                m_prevEndTick            = stamps[1];
                // The render passes, each between two stamps written once all commands before them completed.
                double backbufferUs = 0, targetUs = 0;
                struct Top { double us; const PassInfo* pass; } top[3] = {};
                const auto& passes = m_tsPasses[idx];
                if (m_passPool && !passes.empty()) {
                    std::vector<uint64_t> ps(passes.size() * 2);
                    if (vk.vkGetQueryPoolResults(m_device->Handle(), m_passPool, static_cast<uint32_t>(idx) * kPassStamps * 2,
                                                 static_cast<uint32_t>(ps.size()), ps.size() * 8, ps.data(), 8,
                                                 VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                        for (size_t k = 0; k < passes.size(); ++k) {
                            const double us = ps[2 * k + 1] > ps[2 * k] ? static_cast<double>(ps[2 * k + 1] - ps[2 * k]) * m_tsPeriodUs : 0.0;
                            (passes[k].backbuffer ? backbufferUs : targetUs) += us;
                            if (us > top[2].us) {  // top stays sorted, longest first
                                top[2] = { us, &passes[k] };
                                std::sort(std::begin(top), std::end(top), [](const Top& a, const Top& b) { return a.us > b.us; });
                            }
                        }
                    }
                }
                if (static_cast<size_t>(idx) < m_tsStats.size()) {
                    const FrameGpuStats& f  = m_tsStats[idx];
                    m_gpuFrameKnown         = true;
                    m_gpuFrame              = f.frame;
                    m_gpuFrameDraws         = f.draws;
                    m_gpuExclusiveUs        = exclusive;
                    m_gpuBackbufferPassUs   = backbufferUs;
                    m_gpuTargetPassUs       = targetUs;
                    if (exclusive > 12000.0) {
                        std::string tops;
                        for (const Top& t : top) {
                            if (!t.pass) continue;
                            tops += std::format("{}{} {:.1f} ms for {} draws ({})", tops.empty() ? "" : ", ",
                                                t.pass->backbuffer ? std::string("backbuffer") : std::format("{}x{} target", t.pass->width, t.pass->height),
                                                t.us / 1000.0, t.pass->draws,
                                                t.pass->shape < m_passShapes.size() ? m_passShapes[t.pass->shape] : std::string("?"));
                        }
                        m_gpuSpikeNote = std::format(
                            "frame {} took {:.1f} ms on the GPU ({:.1f} with what overlapped the frame before): {} draws, {} render "
                            "passes ({:.1f} ms on the backbuffer, {:.1f} ms on targets; longest: {}), {} texture layout changes (each "
                            "a barrier from all commands), {} buffer barriers, {} targets bound, {:.1f} MiB of textures and {:.1f} MiB "
                            "of pool data copied",
                            f.frame, exclusive / 1000.0, m_lastGpuUs / 1000.0, f.draws, f.passes, backbufferUs / 1000.0,
                            targetUs / 1000.0, tops.empty() ? "-" : tops, f.layoutChanges, f.bufferBarriers, f.targets,
                            f.textureBytes / 1048576.0, f.poolCopyBytes / 1048576.0);
                    }
                }
            }
        }
        vk.vkCmdResetQueryPool(m_slot->commands, m_tsPool, static_cast<uint32_t>(idx) * 2, 2);
        if (m_passPool) vk.vkCmdResetQueryPool(m_slot->commands, m_passPool, static_cast<uint32_t>(idx) * kPassStamps * 2, kPassStamps * 2);
        m_framePasses.clear();
        m_passOpen = -1;
        vk.vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_tsPool, static_cast<uint32_t>(idx) * 2);
        m_tsCurrent = idx;
    }

    void ReplayExecutor::TimestampEnd() {
        if (!m_tsPool || m_tsCurrent < 0 || m_tsSlots[m_tsCurrent] != m_slot) {
            m_tsCurrent = -1;  // a mid-frame flush moved the frame to another slot: no figure for it
            return;
        }
        m_device->Vk().vkCmdWriteTimestamp2(m_slot->commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_tsPool,
                                            static_cast<uint32_t>(m_tsCurrent) * 2 + 1);
        m_tsWritten[m_tsCurrent] = 1;
        if (m_tsStats.size() < m_tsWritten.size()) m_tsStats.resize(m_tsWritten.size());
        m_tsStats[m_tsCurrent] = { m_endingFrame, m_frameDraws, m_frameBreaks, m_frameLayoutChanges, m_frameBufferBarriers,
                                   m_frameTargets, m_frameTextureBytes, m_framePoolCopyBytes };
        if (static_cast<size_t>(m_tsCurrent) < m_tsPasses.size()) m_tsPasses[m_tsCurrent] = m_framePasses;
        m_tsCurrent              = -1;
    }

} // namespace wxl::vulkan::render::replay
