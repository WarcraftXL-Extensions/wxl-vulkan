// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's C services for other plugins (VulkanApis.hpp).

#include "api/VulkanApis.hpp"

#include "HostAccess.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>

namespace wxl::vulkan::plugin::api
{
    namespace
    {
        /// The points that follow the stream's last pass, before POST_PROCESS and UI, in their order.
        constexpr uint32_t kAfterStream[] = { WXL_VK_HOST_POINT_SHADOW_CASTERS, WXL_VK_HOST_POINT_OPAQUE,
                                              WXL_VK_HOST_POINT_AFTER_OPAQUE, WXL_VK_HOST_POINT_TRANSPARENT };
    }

    VulkanApis::VulkanApis(std::shared_future<void> probeDone, const render::ProbeResult* probe)
        : m_probeDone(std::move(probeDone)), m_probe(probe)
    {
        m_stats.structSize = sizeof(m_stats);
    }

    VulkanApis::~VulkanApis() { Detach(); }

    bool VulkanApis::Attach(render::Context& context, uint32_t width, uint32_t height)
    {
        std::string error;
        auto        resources = Resources::Create(context, error);
        if (!resources)
        {
            Log::Info("render api: the session's resources cannot be made ({}): no hook runs in this session", error);
            return false;
        }
        auto session       = std::make_unique<Session>();
        session->context   = &context;
        session->targets   = std::make_unique<FrameTargets>(*resources);
        session->resources = std::move(resources);
        session->width     = width;
        session->height    = height;
        {
            std::lock_guard guard(m_lock);
            m_session      = std::move(session);
            m_stats.width  = width;
            m_stats.height = height;
        }
        Log::Info("render api: attached to the session ({}x{})", width, height);
        return true;
    }

    void VulkanApis::Resized(uint32_t width, uint32_t height)
    {
        std::lock_guard guard(m_lock);
        if (!m_session) return;
        m_session->targets->Release();
        m_session->width         = width;
        m_session->height        = height;
        m_session->targetsFailed = false;
        m_stats.width            = width;
        m_stats.height           = height;
    }

    void VulkanApis::Detach()
    {
        std::lock_guard guard(m_lock);
        if (!m_session) return;
        const rhi::Device& device = m_session->resources->Device();
        device.Vk().vkDeviceWaitIdle(device.Handle());
        m_stats.lastTimelineCompleted = m_session->context->Graphics().Completed();
        m_session->targets.reset();
        m_session->resources.reset();
        m_session.reset();
        m_stats.width  = 0;
        m_stats.height = 0;
    }

    void VulkanApis::Stop() { m_hooks.Clear(); }

    void VulkanApis::LogPeriodic() const
    {
        const uint32_t     hooks = m_hooks.Count(kRenderPointCount);
        WXL_RhiMemoryStats memory{};
        std::string        owner;
        WXL_FrameStats     stats{};
        {
            std::lock_guard guard(m_lock);
            if (m_session) m_session->resources->FillMemoryStats(memory);
            owner = m_postOwner;
            stats = m_stats;
        }
        if (hooks == 0 && memory.liveBuffers == 0 && memory.liveImages == 0 && owner.empty()) return;
        Log::Info("render api: hooks {}, buffers {}, images {}, frames {} ({} copied to the present target), post-process {}", hooks,
                  memory.liveBuffers, memory.liveImages, stats.executedFrames, stats.neutralFallbackRuns,
                  owner.empty() ? std::string("unclaimed") : owner);
    }

    WXL_VkFrameContext VulkanApis::HookContext(const render::FrameHookContext& context, uint32_t frameIndex) const
    {
        // Only the session's thread attaches and detaches: the device stays while its frame runs.
        const rhi::Device& device = m_session->resources->Device();
        WXL_VkFrameContext out{};
        out.structSize      = sizeof(out);
        out.frameIndex      = frameIndex;
        out.frameSlot       = context.slot;
        out.width           = context.width;
        out.height          = context.height;
        out.commandBuffer   = context.commands;
        out.vkDevice        = device.Handle();
        out.volkDeviceTable = &device.Vk();
        return out;
    }

    void VulkanApis::Dispatch(uint32_t point, WXL_VkFrameContext& context) const
    {
        context.point = point;
        m_hooks.Dispatch(point, context);
    }

    void VulkanApis::FrameBegun(const render::FrameHookContext& context)
    {
        const bool         hooked = m_hooks.Count(kRenderPointCount) > 0;
        WXL_VkFrameContext hook{};
        {
            std::lock_guard guard(m_lock);
            if (!m_session) return;
            Session& s = *m_session;
            s.resources->FrameBegun(context.commands);
            if ((hooked || !m_postOwner.empty()) && !s.targets->Ready() && !s.targetsFailed &&
                !s.targets->Ensure(s.width, s.height))
            {
                s.targetsFailed = true;
                Log::Info("render api: the shared targets cannot be made at {}x{}: the hooks run without them", s.width, s.height);
            }
            if (s.targets->Ready()) s.targets->ClearHdr(context.commands);
            if (!hooked) return;
            hook = HookContext(context, static_cast<uint32_t>(context.serial));
        }
        Dispatch(WXL_VK_HOST_POINT_PREPARE, hook);
    }

    void VulkanApis::FrameEnding(const render::FrameHookContext& context)
    {
        bool               claimed = false;
        WXL_VkFrameContext hook{};
        {
            std::lock_guard guard(m_lock);
            if (!m_session) return;
            ++m_stats.executedFrames;
            m_stats.lastFrameIndex = context.clientFrame;
            if (!m_session->targets->Ready() && m_hooks.Count(kRenderPointCount) == 0) return;
            claimed = !m_postOwner.empty();
            hook    = HookContext(context, context.clientFrame);
        }
        for (const uint32_t point : kAfterStream) Dispatch(point, hook);
        if (claimed)
            Dispatch(WXL_VK_HOST_POINT_POST_PROCESS, hook);
        else
        {
            std::lock_guard guard(m_lock);
            if (m_session && m_session->targets->Ready())
            {
                m_session->targets->CopyHdrToPresent(context.commands);
                ++m_stats.neutralFallbackRuns;
            }
        }
        Dispatch(WXL_VK_HOST_POINT_UI, hook);
    }

    void VulkanApis::FrameSubmitted(uint64_t timelineValue)
    {
        std::lock_guard guard(m_lock);
        m_stats.lastTimelineSubmitted = timelineValue;
        if (m_session) m_session->resources->FrameSubmitted(timelineValue);
    }

    bool VulkanApis::AdapterInfo(WXL_VkHostAdapterInfo& out) const
    {
        const uint32_t size = out.structSize;
        out                 = {};
        out.structSize      = size;
        if (!m_probe || !m_probeDone.valid() || m_probeDone.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return false;
        const rhi::AdapterInfo& chosen = m_probe->chosen;
        out.floorMet = m_probe->floorMet ? 1u : 0u;
        if (!m_probe->floorMet) return false;
        out.keyedMutex          = chosen.caps.win32KeyedMutex ? 1u : 0u;
        out.externalMemoryWin32 = 1u;  // part of the floor
        out.vendorId            = chosen.vendorId;
        out.deviceId            = chosen.deviceId;
        out.apiVersion          = chosen.apiVersion;
        out.luidValid           = chosen.luid != 0 ? 1u : 0u;
        std::memcpy(out.deviceLuid, &chosen.luid, sizeof(out.deviceLuid));
        std::snprintf(out.name, sizeof(out.name), "%s", chosen.name.c_str());
        return true;
    }

    bool VulkanApis::SessionActive() const
    {
        std::lock_guard guard(m_lock);
        return m_session != nullptr;
    }

    WXL_RhiImageHandle VulkanApis::SharedTarget(uint32_t kind) const
    {
        std::lock_guard guard(m_lock);
        return m_session ? m_session->targets->Handle(kind) : WXL_RhiImageHandle{ 0ull };
    }

    WXL_RhiBindlessIndex VulkanApis::TargetBindless(uint32_t kind) const
    {
        std::lock_guard guard(m_lock);
        return m_session ? m_session->targets->Bindless(kind) : WXL_RHI_INVALID_BINDLESS;
    }

    bool VulkanApis::TargetExtent(uint32_t kind, uint32_t& width, uint32_t& height) const
    {
        std::lock_guard guard(m_lock);
        return m_session && m_session->targets->Extent(kind, width, height);
    }

    void VulkanApis::TransitionTarget(VkCommandBuffer commands, uint32_t kind, uint32_t use)
    {
        std::lock_guard guard(m_lock);
        if (m_session) m_session->targets->Transition(commands, kind, use);
    }

    bool VulkanApis::ClaimPostProcess(const char* owner)
    {
        if (!owner || !owner[0]) return false;
        std::lock_guard guard(m_lock);
        if (!m_postOwner.empty() && m_postOwner != owner) return false;
        m_postOwner = owner;
        return true;
    }

    void VulkanApis::ReleasePostProcess(const char* owner)
    {
        if (!owner) return;
        std::lock_guard guard(m_lock);
        if (m_postOwner == owner) m_postOwner.clear();
    }

    bool VulkanApis::PostProcessClaimed() const
    {
        std::lock_guard guard(m_lock);
        return !m_postOwner.empty();
    }

    void VulkanApis::Stats(WXL_FrameStats& out) const
    {
        std::lock_guard guard(m_lock);
        out                    = m_stats;
        out.structSize         = sizeof(WXL_FrameStats);
        out.postProcessClaimed = m_postOwner.empty() ? 0u : 1u;
        if (m_session) out.lastTimelineCompleted = m_session->context->Graphics().Completed();
    }
}
