// SPDX-License-Identifier: GPL-3.0-or-later
// The plugin's C services for other x64 plugins: wxl.host.vulkan, wxl.host.rhi and wxl.host.frame (plugin/include/wxl),
// on the renderer of this repository. One object for the plugin's lifetime (VulkanPlugin), published through the
// tables of ApiTables.cpp:
//   - the GPU the probe chose, the render hooks and the post-process claim live as long as the plugin;
//   - the resources and the shared targets live as long as a switch session: the gateway attaches the object to the
//     session's Vulkan context when it opens (Attach), and detaches it, the device idle, before the context goes;
//   - the session calls the frame hooks (render::FrameHooks) on its own thread: uploads and PREPARE where a frame
//     begins, the other points after the stream's last pass.
// The C functions may come from any thread; the object locks around the session's part, never around a hook's call.
//
// Log lines (the host's log, under the plugin's prefix):
//   render api: attached to the session (<w>x<h>)
//   render api: the session's resources cannot be made (<why>): no hook runs in this session
//   render api: the shared targets cannot be made at <w>x<h>: the hooks run without them
//   render api: hooks <n>, buffers <n>, images <n>, frames <n> (<n> copied to the present target), post-process <owner>

#pragma once

#include "api/FrameTargets.hpp"
#include "api/RenderHooks.hpp"
#include "api/Resources.hpp"

#include "wxl/VulkanFrameApi.h"
#include "wxl/VulkanHostApi.h"
#include "wxl/VulkanRhiApi.h"
#include "wxl/vulkan/render/FrameHooks.hpp"
#include "wxl/vulkan/render/Probe.hpp"

#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>

namespace wxl::vulkan::plugin::api
{
    class VulkanApis final : public render::FrameHooks
    {
    public:
        /// @p probe is published before @p probeDone is set (VulkanPlugin::StartProbe).
        VulkanApis(std::shared_future<void> probeDone, const render::ProbeResult* probe);
        ~VulkanApis() override;
        VulkanApis(const VulkanApis&)            = delete;
        VulkanApis& operator=(const VulkanApis&) = delete;

        // The switch session (the gateway's thread).
        /// False when the resources cannot be made: the session runs without hooks then.
        bool Attach(render::Context& context, uint32_t width, uint32_t height);
        void Resized(uint32_t width, uint32_t height);
        /// Waits for the device to be idle and destroys what the session held.
        void Detach();
        /// The plugin stops: the hooks are forgotten.
        void Stop();
        /// "render api: ..." when another plugin registered a hook, holds a resource or claims the post-process point.
        void LogPeriodic() const;

        // render::FrameHooks
        void FrameBegun(const render::FrameHookContext& context) override;
        void FrameEnding(const render::FrameHookContext& context) override;
        void FrameSubmitted(uint64_t timelineValue) override;

        // wxl.host.vulkan
        bool         AdapterInfo(WXL_VkHostAdapterInfo& out) const;
        bool         SessionActive() const;
        RenderHooks& Hooks() { return m_hooks; }

        /// Runs @p fn on the session's resources under the lock, or returns @p none without a session.
        template <class R, class Fn>
        R WithResources(R none, Fn&& fn)
        {
            std::lock_guard guard(m_lock);
            return m_session ? fn(*m_session->resources) : none;
        }

        // wxl.host.frame
        WXL_RhiImageHandle   SharedTarget(uint32_t kind) const;
        WXL_RhiBindlessIndex TargetBindless(uint32_t kind) const;
        bool                 TargetExtent(uint32_t kind, uint32_t& width, uint32_t& height) const;
        void                 TransitionTarget(VkCommandBuffer commands, uint32_t kind, uint32_t use);
        bool                 ClaimPostProcess(const char* owner);
        void                 ReleasePostProcess(const char* owner);
        bool                 PostProcessClaimed() const;
        void                 Stats(WXL_FrameStats& out) const;

    private:
        struct Session
        {
            render::Context*              context = nullptr;
            std::unique_ptr<Resources>    resources;
            std::unique_ptr<FrameTargets> targets;
            uint32_t                      width  = 0;
            uint32_t                      height = 0;
            bool                          targetsFailed = false;  ///< said once per size
        };

        WXL_VkFrameContext HookContext(const render::FrameHookContext& context, uint32_t frameIndex) const;
        void               Dispatch(uint32_t point, WXL_VkFrameContext& context) const;

        std::shared_future<void>   m_probeDone;
        const render::ProbeResult* m_probe = nullptr;
        RenderHooks                m_hooks;

        mutable std::mutex         m_lock;  ///< guards everything below
        std::unique_ptr<Session>   m_session;
        std::string                m_postOwner;
        WXL_FrameStats             m_stats{};
    };
}
