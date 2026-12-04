// GPU timestamps and offline end-of-capture trigger for native passes.
//
// Pass execution lives in NativePasses.cpp; timestamp telemetry lives here.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    int32_t ReplayExecutor::NativeStampBegin(VkCommandBuffer cmd, const std::string& name) {
        const auto& vk = m_device->Vk();
        if (!m_nativePool) {
            VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 8 * kNativeStamps * 2;
            if (vk.vkCreateQueryPool(m_device->Handle(), &qi, nullptr, &m_nativePool) != VK_SUCCESS) m_nativePool = VK_NULL_HANDLE;
            if (!m_tsPeriodUs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(m_device->Adapter().handle, &props);
                m_tsPeriodUs = static_cast<double>(props.limits.timestampPeriod) / 1000.0;
            }
        }
        uint32_t slotIndex = UINT32_MAX;
        for (uint32_t i = 0; i < m_nativeStampSlots.size(); ++i)
            if (m_nativeStampSlots[i].slot == m_slot) slotIndex = i;
        if (slotIndex == UINT32_MAX && m_nativeStampSlots.size() < 8) {
            m_nativeStampSlots.push_back({ m_slot, {}, true });
            slotIndex = static_cast<uint32_t>(m_nativeStampSlots.size() - 1);
        }
        if (!m_nativePool || slotIndex == UINT32_MAX || m_nativeStampSlots[slotIndex].names.size() >= kNativeStamps) return -1;
        NativeStampSlot& entry = m_nativeStampSlots[slotIndex];
        if (entry.reset) {
            vk.vkCmdResetQueryPool(cmd, m_nativePool, slotIndex * kNativeStamps * 2, kNativeStamps * 2);
            entry.reset = false;
        }
        const int32_t stamp = static_cast<int32_t>(slotIndex * kNativeStamps * 2 + 2 * entry.names.size());
        entry.names.push_back(NativeNameIndex(name));
        vk.vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_nativePool, static_cast<uint32_t>(stamp));
        return stamp;
    }

    void ReplayExecutor::NativeStampEnd(VkCommandBuffer cmd, int32_t stamp) {
        if (stamp >= 0) m_device->Vk().vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_nativePool, static_cast<uint32_t>(stamp + 1));
    }

    void ReplayExecutor::NativeReadSlot(NativeStampSlot& entry, bool wait) {
        if (!m_nativePool || entry.names.empty()) return;
        const uint32_t index = static_cast<uint32_t>(&entry - m_nativeStampSlots.data());
        std::vector<uint64_t> stamps(entry.names.size() * 2);
        const VkResult got = m_device->Vk().vkGetQueryPoolResults(
            m_device->Handle(), m_nativePool, index * kNativeStamps * 2, static_cast<uint32_t>(stamps.size()), stamps.size() * 8, stamps.data(), 8,
            VK_QUERY_RESULT_64_BIT | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0));
        if (got == VK_SUCCESS) {
            for (size_t k = 0; k < entry.names.size(); ++k) {
                const double us = stamps[2 * k + 1] > stamps[2 * k] ? static_cast<double>(stamps[2 * k + 1] - stamps[2 * k]) * m_tsPeriodUs : 0.0;
                const std::string& name = m_nativeNames[entry.names[k]];
                for (std::vector<NativePassFigure>* figures : { &m_nativeFrameFigures, &m_nativeSessionFigures }) {
                    NativePassFigure& f = NativeFigure(*figures, name);
                    ++f.timed;
                    f.gpuUs += us;
                    f.gpuMaxUs = (std::max)(f.gpuMaxUs, us);
                    f.gpuMinUs = f.timed == 1 ? us : (std::min)(f.gpuMinUs, us);
                }
            }
        }
        entry.names.clear();
        entry.reset = true;
    }

    void ReplayExecutor::NativeSlotBegun() {
        for (NativeStampSlot& entry : m_nativeStampSlots)
            if (entry.slot == m_slot) NativeReadSlot(entry, false);
    }

    void ReplayExecutor::NativeCollect() {
        for (NativeStampSlot& entry : m_nativeStampSlots) NativeReadSlot(entry, true);
        for (const NativePassFigure& f : m_nativeSessionFigures)
            m_report.nativePassNotes.push_back(std::format(
                "native pass {}: {} passes timed on the GPU, {:.1f} us each on average (min {:.1f}, max {:.1f}), the scene's copy and the barriers included",
                f.name, f.timed, f.timed ? f.gpuUs / f.timed : 0.0, f.gpuMinUs, f.gpuMaxUs));
    }

    void ReplayExecutor::NativeAtEnd() {
        if (m_opt.nativeAtEnd.empty() || !m_slot) return;
        cap::NativePassRecord record = {};
        record.abi        = cap::kNativePassAbi;
        record.flags      = cap::kNativePassReadsScene | cap::kNativePassReadsDepth;
        record.paramBytes = static_cast<uint32_t>(m_opt.nativeAtEndParams.size() * sizeof(float));
        record.nameBytes  = static_cast<uint32_t>(m_opt.nativeAtEnd.size());
        cap::NativePassView view;
        view.record = record;
        view.params = record.paramBytes ? reinterpret_cast<const uint8_t*>(m_opt.nativeAtEndParams.data()) : nullptr;
        view.name   = m_opt.nativeAtEnd;
        const char* why = cap::NativePassInvalid(record, view.inputs);
        if (why || !cap::NativePassNameValid(view.name)) {
            NativeSay(m_opt.nativeAtEnd, "invalid", std::format("native pass {} (nativeAtEnd) not run: {}", m_opt.nativeAtEnd, why ? why : "not a pass name"));
            return;
        }
        OnNativePass(view);
    }

} // namespace wxl::vulkan::render::replay
