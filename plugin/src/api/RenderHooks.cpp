// SPDX-License-Identifier: GPL-3.0-or-later
// The render hooks' registry (RenderHooks.hpp).

#include "api/RenderHooks.hpp"

#include <algorithm>

namespace wxl::vulkan::plugin::api
{
    bool RenderHooks::Register(const WXL_VkRenderHookDesc& desc)
    {
        if (desc.structSize < sizeof(WXL_VkRenderHookDesc) || desc.point >= kRenderPointCount || !desc.name || !desc.name[0] ||
            !desc.Callback)
            return false;
        std::lock_guard guard(m_lock);
        auto&           list = m_points[desc.point];
        for (const Entry& entry : list)
            if (entry.name == desc.name) return false;
        list.push_back(Entry{ desc.name, desc.order, desc.user, desc.Callback });
        std::stable_sort(list.begin(), list.end(), [](const Entry& a, const Entry& b) { return a.order < b.order; });
        return true;
    }

    bool RenderHooks::Unregister(uint32_t point, const char* name)
    {
        if (point >= kRenderPointCount || !name || !name[0]) return false;
        std::lock_guard guard(m_lock);
        auto&           list  = m_points[point];
        const auto      found = std::find_if(list.begin(), list.end(), [name](const Entry& e) { return e.name == name; });
        if (found == list.end()) return false;
        list.erase(found);
        return true;
    }

    uint32_t RenderHooks::Count(uint32_t point) const
    {
        std::lock_guard guard(m_lock);
        if (point < kRenderPointCount) return static_cast<uint32_t>(m_points[point].size());
        uint32_t total = 0;
        for (const auto& list : m_points) total += static_cast<uint32_t>(list.size());
        return total;
    }

    void RenderHooks::Dispatch(uint32_t point, const WXL_VkFrameContext& context) const
    {
        if (point >= kRenderPointCount) return;
        std::vector<Entry> snapshot;
        {
            std::lock_guard guard(m_lock);
            snapshot = m_points[point];
        }
        for (const Entry& entry : snapshot) entry.callback(entry.user, &context);
    }

    void RenderHooks::Clear()
    {
        std::lock_guard guard(m_lock);
        for (auto& list : m_points) list.clear();
    }
}
