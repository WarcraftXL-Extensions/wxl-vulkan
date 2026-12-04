// The timeline semaphore of a queue (Timeline.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Timeline.hpp"

#include <format>

namespace wxl::vulkan::render::core {

    Result<std::unique_ptr<Timeline>> Timeline::Create(rhi::Device& device, const char* name) {
        std::unique_ptr<Timeline> timeline(new Timeline());
        timeline->m_device = &device;
        timeline->m_name = name;

        VkSemaphoreTypeCreateInfo type = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue = 0;
        VkSemaphoreCreateInfo info = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        info.pNext = &type;
        const VkResult result = device.Vk().vkCreateSemaphore(device.Handle(), &info, nullptr, &timeline->m_semaphore);

        if (result != VK_SUCCESS) {
            return Error { std::format("the {} timeline could not be made: {}", name, rhi::ResultString(result)), result };
        }

        return timeline;
    }

    Timeline::~Timeline() {
        if (m_semaphore) {
            m_device->Vk().vkDestroySemaphore(m_device->Handle(), m_semaphore, nullptr);
        }
    }

    uint64_t Timeline::Completed() const {
        uint64_t value = 0;
        m_device->Vk().vkGetSemaphoreCounterValue(m_device->Handle(), m_semaphore, &value);
        return value;
    }

    bool Timeline::Wait(uint64_t value) const {
        VkSemaphoreWaitInfo info = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        info.semaphoreCount = 1;
        info.pSemaphores = &m_semaphore;
        info.pValues = &value;

        constexpr uint64_t kReport = 2'000'000'000ull; // ns between two lines of a long wait
        uint32_t waited = 0;

        while (true) {
            const VkResult result = m_device->Vk().vkWaitSemaphores(m_device->Handle(), &info, kReport);

            if (result == VK_SUCCESS) {
                if (waited) {
                    m_device->Log().Warning("render: the {} timeline reached {} after {} s", m_name, value, waited * 2);
                }

                return true;
            }

            if (result != VK_TIMEOUT) {
                m_device->Log().Error("render: waiting for the {} timeline to reach {}: {}", m_name, value, rhi::ResultString(result));
                return false;
            }

            waited++;
            m_device->Log().Warning("render: waiting for the {} timeline to reach {} (it is at {}) for {} s", m_name, value, Completed(), waited * 2);
        }
    }

} // namespace wxl::vulkan::render::core
