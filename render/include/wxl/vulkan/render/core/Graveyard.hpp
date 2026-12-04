// Deferred destruction: an object the GPU may still use is buried with the timeline value of its last
// use, and destroyed once the GPU has passed it. Nothing waits for the device to go idle.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_CORE_GRAVEYARD_HPP
#define WXL_VULKAN_RENDER_CORE_GRAVEYARD_HPP

#include <cstdint>
#include <deque>
#include <functional>
#include <utility>

namespace wxl::vulkan::render::core {

    class Graveyard {
        public:
        /// @p destroy runs once the timeline has reached @p lastUse. Values are buried in order.
        void Bury(uint64_t lastUse, std::function<void()> destroy) {
            m_graves.push_back({ lastUse, std::move(destroy) });
        }

        /// Destroys everything buried at or before @p completed.
        void Collect(uint64_t completed) {
            while (!m_graves.empty() && m_graves.front().lastUse <= completed) {
                std::function<void()> destroy = std::move(m_graves.front().destroy);
                m_graves.pop_front();
                destroy();
            }
        }

        /// Destroys everything: only once the GPU is idle (at shutdown).
        void CollectAll() {
            Collect(UINT64_MAX);
        }

        size_t Size() const {
            return m_graves.size();
        }

        private:
        struct Grave {
            uint64_t lastUse;
            std::function<void()> destroy;
        };

        std::deque<Grave> m_graves;
    };

} // namespace wxl::vulkan::render::core

#endif
