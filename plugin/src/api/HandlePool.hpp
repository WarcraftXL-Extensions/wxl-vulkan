// SPDX-License-Identifier: GPL-3.0-or-later
// Generational handles for the resources of wxl.host.rhi: (kind << 60) | (generation << 32) | index, 0 never valid. A
// released slot's generation moves on, so a stale handle finds nothing. Not thread-safe: its owner locks.

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace wxl::vulkan::plugin::api
{
    template <typename Record, uint32_t KindTag = 0u>
    class HandlePool
    {
    public:
        uint64_t Allocate(Record&& record)
        {
            uint32_t index = 0;
            if (!m_freeIndices.empty())
            {
                index = m_freeIndices.back();
                m_freeIndices.pop_back();
            }
            else
            {
                index = static_cast<uint32_t>(m_slots.size());
                m_slots.emplace_back();
            }
            Slot& slot    = m_slots[index];
            slot.record   = std::move(record);
            slot.occupied = true;
            ++m_liveCount;
            return Encode(slot.generation, index);
        }

        Record* Find(uint64_t handle)
        {
            Slot* slot = SlotOf(handle);
            return slot ? &slot->record : nullptr;
        }

        const Record* Find(uint64_t handle) const { return const_cast<HandlePool*>(this)->Find(handle); }

        /// Moves the record out and invalidates @p handle. False on a stale or unknown handle.
        bool Release(uint64_t handle, Record& out)
        {
            Slot* slot = SlotOf(handle);
            if (!slot) return false;
            out              = std::move(slot->record);
            slot->record     = Record{};
            slot->occupied   = false;
            slot->generation = (slot->generation + 1u) & kGenerationMask;
            if (slot->generation == 0u) slot->generation = 1u;
            m_freeIndices.push_back(IndexOf(handle));
            --m_liveCount;
            return true;
        }

        uint32_t LiveCount() const { return m_liveCount; }

        template <typename Fn>
        void ForEachLive(Fn&& fn)
        {
            for (Slot& slot : m_slots)
                if (slot.occupied) fn(slot.record);
        }

        void Clear()
        {
            m_slots.clear();
            m_freeIndices.clear();
            m_liveCount = 0;
        }

        static bool IsKind(uint64_t handle) { return handle != 0ull && TagOf(handle) == (KindTag & 0xFu); }

    private:
        static constexpr uint32_t kGenerationMask = 0x0FFFFFFFu;

        struct Slot
        {
            uint32_t generation = 1u;
            bool     occupied   = false;
            Record   record{};
        };

        Slot* SlotOf(uint64_t handle)
        {
            const uint32_t index = IndexOf(handle);
            if (!IsKind(handle) || index >= m_slots.size()) return nullptr;
            Slot& slot = m_slots[index];
            if (!slot.occupied || slot.generation != GenerationOf(handle)) return nullptr;
            return &slot;
        }

        static uint64_t Encode(uint32_t generation, uint32_t index)
        {
            return (static_cast<uint64_t>(KindTag & 0xFu) << 60u) | (static_cast<uint64_t>(generation & kGenerationMask) << 32u) |
                   static_cast<uint64_t>(index);
        }
        static uint32_t TagOf(uint64_t handle) { return static_cast<uint32_t>(handle >> 60u); }
        static uint32_t GenerationOf(uint64_t handle) { return static_cast<uint32_t>((handle >> 32u) & kGenerationMask); }
        static uint32_t IndexOf(uint64_t handle) { return static_cast<uint32_t>(handle & 0xFFFFFFFFull); }

        std::vector<Slot>     m_slots;
        std::vector<uint32_t> m_freeIndices;
        uint32_t              m_liveCount = 0;
    };
}
