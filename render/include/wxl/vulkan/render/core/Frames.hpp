// The frames in flight: per slot a command pool and its command buffer, the rings the CPU writes the
// frame into, and the timeline value of the slot's last submission. Beginning a slot waits, if it must,
// for the GPU to finish the frame that used it before, then frees what the graveyard holds up to it.
//
// Vulkan 1.3 RHI / core component. No swapchain semaphore per slot (the
// host presents nothing); a submission takes an extension chain (the keyed mutex of a shared image).

#ifndef WXL_VULKAN_RENDER_CORE_FRAMES_HPP
#define WXL_VULKAN_RENDER_CORE_FRAMES_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Graveyard.hpp"
#include "wxl/vulkan/render/core/Ring.hpp"
#include "wxl/vulkan/render/core/Timeline.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::core {

    struct FramesDesc {
        uint32_t inFlight = 2;              ///< 1 to kMaxFramesInFlight
        uint64_t constantsChunk = 4u << 20; ///< an estimate, not tuned: the first chunk of each ring
        uint64_t stagingChunk = 8u << 20;   ///< an estimate, not tuned
        /// The first chunk of each slot's ring in the system's memory (texels copied from it by the GPU);
        /// 0: no such ring.
        uint64_t systemChunk = 0;
    };

    constexpr uint32_t kMaxFramesInFlight = 3;

    struct FrameSlot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        uint32_t index = 0;                    ///< its place among the slots (GpuTrail)
        uint64_t lastSubmit = 0;               ///< the graphics timeline value of its last frame
        uint64_t begun = 0;                    ///< which command buffer of the session (Frames::Begin's count)
        std::unique_ptr<Ring> constants;       ///< shader data, read by device address
        std::unique_ptr<Ring> staging;         ///< texels and buffer bytes on their way to the GPU
        std::unique_ptr<Ring> system;          ///< the same in the system's memory (null without one)
    };

    class Frames {
        public:
        static Result<std::unique_ptr<Frames>> Create(rhi::Device& device, rhi::Allocator& allocator, Timeline& graphics, const FramesDesc& desc);

        ~Frames();
        Frames(const Frames&) = delete;
        Frames& operator=(const Frames&) = delete;

        /// The next slot, its previous frame done, its rings reset, its command buffer begun.
        /// Null when the device is lost.
        FrameSlot* Begin();

        /// Ends the slot's command buffer and submits it to the graphics queue: waits on @p wait
        /// (VK_NULL_HANDLE for none) at the colour output stage, signals the timeline and @p signal,
        /// with @p next chained to the VkSubmitInfo2 (a VkWin32KeyedMutexAcquireReleaseInfoKHR, or null).
        /// Returns the timeline value the frame signals, 0 on failure.
        uint64_t Submit(FrameSlot& slot, VkSemaphore wait, VkSemaphore signal, const void* next = nullptr);

        Timeline& GraphicsTimeline() {
            return *m_timeline;
        }

        /// Buries @p destroy until the GPU is past the frame being recorded.
        void Defer(std::function<void()> destroy);

        /// Waits for every frame submitted (a swapchain rebuild, shutdown).
        bool WaitIdle();

        uint32_t InFlight() const {
            return static_cast<uint32_t>(m_slots.size());
        }

        /// The slots, for what a lost device's report says of each.
        const std::vector<FrameSlot>& Slots() const {
            return m_slots;
        }

        uint64_t FrameNumber() const {
            return m_frame;
        }

        Graveyard& Graves() {
            return m_graveyard;
        }

        private:
        Frames() = default;

        rhi::Device* m_device = nullptr;
        Timeline* m_timeline = nullptr;
        std::vector<FrameSlot> m_slots;
        Graveyard m_graveyard;
        uint64_t m_frame = 0;
        uint32_t m_current = 0;
        uint64_t m_begun = 0;  ///< command buffers begun in the session
    };

} // namespace wxl::vulkan::render::core

#endif
