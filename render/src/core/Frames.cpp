// The frames in flight (Frames.hpp).
//
// Vulkan 1.3 RHI / core component.hpp.

#include "wxl/vulkan/render/core/Frames.hpp"

#include <algorithm>
#include <format>

namespace wxl::vulkan::render::core {

    Result<std::unique_ptr<Frames>> Frames::Create(rhi::Device& device, rhi::Allocator& allocator, Timeline& graphics, const FramesDesc& desc) {
        std::unique_ptr<Frames> frames(new Frames());
        frames->m_device = &device;
        frames->m_timeline = &graphics;
        const uint32_t count = std::clamp<uint32_t>(desc.inFlight, 1, kMaxFramesInFlight);
        frames->m_slots.resize(count);
        const VolkDeviceTable& vk = device.Vk();

        for (FrameSlot& slot : frames->m_slots) {
            slot.index = static_cast<uint32_t>(&slot - frames->m_slots.data());
            VkCommandPoolCreateInfo pool = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            pool.queueFamilyIndex = device.GraphicsFamily();
            VkResult result = vk.vkCreateCommandPool(device.Handle(), &pool, nullptr, &slot.pool);

            if (result == VK_SUCCESS) {
                VkCommandBufferAllocateInfo allocate = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
                allocate.commandPool = slot.pool;
                allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                allocate.commandBufferCount = 1;
                result = vk.vkAllocateCommandBuffers(device.Handle(), &allocate, &slot.commands);
            }

            if (result != VK_SUCCESS) {
                return Error { std::format("a frame slot could not be made: {}", rhi::ResultString(result)), result };
            }

            slot.constants = std::make_unique<Ring>(allocator, desc.constantsChunk, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "frame constants");
            // Also read in place as vertex and index data: the GX replay's stream pools.
            slot.staging = std::make_unique<Ring>(allocator, desc.stagingChunk,
                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                                  "frame staging");
            if (desc.systemChunk) {
                slot.system = std::make_unique<Ring>(allocator, desc.systemChunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, "frame staging (system memory)",
                                                     rhi::MemoryUse::CpuToGpuSystem);
            }
        }

        device.Log().Info("render: frames in flight {}, rings {} MiB constants and {} MiB staging per frame to start{}", count, desc.constantsChunk >> 20,
                          desc.stagingChunk >> 20,
                          desc.systemChunk ? std::format(", {} MiB in the system's memory", desc.systemChunk >> 20) : std::string());
        return frames;
    }

    Frames::~Frames() {
        WaitIdle();
        m_graveyard.CollectAll();
        const VolkDeviceTable& vk = m_device->Vk();

        for (FrameSlot& slot : m_slots) {
            slot.constants.reset();
            slot.staging.reset();
            slot.system.reset();

            if (slot.pool) {
                vk.vkDestroyCommandPool(m_device->Handle(), slot.pool, nullptr);
            }
        }
    }

    FrameSlot* Frames::Begin() {
        FrameSlot& slot = m_slots[m_current];

        if (slot.lastSubmit && !m_timeline->Wait(slot.lastSubmit)) {
            return nullptr;
        }

        m_graveyard.Collect(m_timeline->Completed());
        const VolkDeviceTable& vk = m_device->Vk();
        vk.vkResetCommandPool(m_device->Handle(), slot.pool, 0);
        slot.constants->Reset();
        slot.staging->Reset();
        if (slot.system) slot.system->Reset();

        VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.vkBeginCommandBuffer(slot.commands, &begin);
        slot.begun = ++m_begun;
        return &slot;
    }

    uint64_t Frames::Submit(FrameSlot& slot, VkSemaphore wait, VkSemaphore signal, const void* next) {
        const VolkDeviceTable& vk = m_device->Vk();
        vk.vkEndCommandBuffer(slot.commands);
        const uint64_t value = m_timeline->Next();

        VkSemaphoreSubmitInfo waits = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        waits.semaphore = wait;
        waits.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

        VkSemaphoreSubmitInfo signals[2] = {};
        signals[0] = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        signals[0].semaphore = m_timeline->Handle();
        signals[0].value = value;
        signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signals[1] = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        signals[1].semaphore = signal;
        signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkCommandBufferSubmitInfo commands = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        commands.commandBuffer = slot.commands;

        VkSubmitInfo2 submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submit.pNext = next;
        submit.waitSemaphoreInfoCount = wait ? 1 : 0;
        submit.pWaitSemaphoreInfos = &waits;
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &commands;
        submit.signalSemaphoreInfoCount = signal ? 2 : 1;
        submit.pSignalSemaphoreInfos = signals;

        const VkResult result = vk.vkQueueSubmit2(m_device->GraphicsQueue(), 1, &submit, VK_NULL_HANDLE);

        if (result != VK_SUCCESS) {
            m_device->Log().Error("render: vkQueueSubmit2 failed: {}", rhi::ResultString(result));
            return 0;
        }

        slot.lastSubmit = value;
        m_current = (m_current + 1) % static_cast<uint32_t>(m_slots.size());
        m_frame++;
        return value;
    }

    void Frames::Defer(std::function<void()> destroy) {
        // The frame being recorded will signal the next value.
        m_graveyard.Bury(m_timeline->Issued() + 1, std::move(destroy));
    }

    bool Frames::WaitIdle() {
        return m_timeline->Issued() == 0 || m_timeline->Wait(m_timeline->Issued());
    }

} // namespace wxl::vulkan::render::core
