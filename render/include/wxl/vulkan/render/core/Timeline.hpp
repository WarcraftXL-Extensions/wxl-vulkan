// One timeline semaphore per queue: every submission signals the next value, and anything the GPU
// still uses is kept until the timeline has passed the value of its last use.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_CORE_TIMELINE_HPP
#define WXL_VULKAN_RENDER_CORE_TIMELINE_HPP

#include <cstdint>
#include <memory>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::core {

    class Timeline {
        public:
        static Result<std::unique_ptr<Timeline>> Create(rhi::Device& device, const char* name);

        ~Timeline();
        Timeline(const Timeline&) = delete;
        Timeline& operator=(const Timeline&) = delete;

        VkSemaphore Handle() const {
            return m_semaphore;
        }

        /// The value the next submission signals; each call hands out a new one.
        uint64_t Next() {
            return ++m_issued;
        }

        /// The last value handed out.
        uint64_t Issued() const {
            return m_issued;
        }

        /// The last value the GPU reached (one call into the driver).
        uint64_t Completed() const;

        /// Waits until the GPU reaches @p value. No time limit: a line goes to the log every 2 seconds
        /// of waiting, and only a lost device ends the wait. False when the device is lost.
        bool Wait(uint64_t value) const;

        private:
        Timeline() = default;

        rhi::Device* m_device = nullptr;
        VkSemaphore m_semaphore = VK_NULL_HANDLE;
        uint64_t m_issued = 0;
        const char* m_name = "";
    };

} // namespace wxl::vulkan::render::core

#endif
