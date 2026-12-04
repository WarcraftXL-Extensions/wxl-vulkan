// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan plugin's object: what the engine's Vulkan side was, now behind the plugin ABI (wxl/HostPluginApi.h). It holds
// the translated programs of the game's shaders, the native programs, the GPU probe, the switch's gateway and the C
// services the plugin publishes for other x64 plugins.
//
// Nothing of it starts unless the terminal selected Vulkan (setting Render.VulkanBackend): a Direct3D 9 session runs no
// probe, no shader build, no file watch and no switch thread, and does not load the Vulkan loader. The probe alone runs
// when Render.Probe asks for it. The terminal loads the plugin only when one of the two is on.
//
// Settings (protocol/VulkanOpcodes.hpp, namespace settings), read once when the plugin starts:
//   Render.VulkanBackend, Render.Probe, Render.Adapter, Render.Floor, Render.SwitchTexelStaging, Render.SwitchGpuTrail,
//   Render.ImplicitLayers, Render.Exe, Gx.TimingSample.
//
// Where the work is:
//   Plugin.cpp           the entry point and the lifecycle callbacks
//   VulkanPlugin.cpp     this object: start, probe thread, the host's chain-ready callback, periodic lines, stop
//   GameShaders.*        the game's .bls through the host's files service
//   NativeFiles.*        the native programs' files through the host's files service
//   GxSwitchGateway.*    the switch (plugin messages 520 to 525) and switch/*
//   api/*                the services for other plugins: wxl.host.vulkan (published when the plugin starts with one of
//                        the two settings on), wxl.host.rhi and wxl.host.frame (with Vulkan selected), include/wxl/*.h

#pragma once

#include "GxSwitchGateway.hpp"
#include "Settings.hpp"

#include "wxl/vulkan/render/Probe.hpp"

#include <future>
#include <memory>
#include <mutex>
#include <thread>

namespace wxl::vulkan::render::legacy
{
    class Dx9ShaderLibrary;
}

namespace wxl::vulkan::render::native
{
    class Registry;
}

namespace wxl::vulkan::plugin
{
    namespace api
    {
        class VulkanApis;
    }

    class VulkanPlugin
    {
    public:
        VulkanPlugin();
        ~VulkanPlugin();
        VulkanPlugin(const VulkanPlugin&)            = delete;
        VulkanPlugin& operator=(const VulkanPlugin&) = delete;

        /// Reads the settings (the host's services were set before, HostAccess.hpp). When Vulkan is selected: opens the translated programs'
        /// library (its pack is read on a thread of its own), makes the native programs' registry, registers the
        /// switch's messages and starts the switch's thread, and registers the chain-ready callback. When the probe runs
        /// (selected, or Render.Probe), starts it on a thread of its own. False with the reason in the host's log when the
        /// host lacks a service the switch needs or refuses its messages; nothing is left running then (the caller stops).
        bool Start();

        /// Ends the switch and the background build, waits for the probe's thread, and withdraws the services for other
        /// plugins.
        void Stop();

        /// The switch's periodic lines, and the services' line when other plugins use them (called by the host about every
        /// 10 seconds).
        void LogPeriodic();

    private:
        static void __cdecl ChainReadyCallback(void* user);
        static void __cdecl PeriodicCallback(void* user);

        /// The client's archives are all open: the game's .bls are translated in the background, below normal priority,
        /// so that no draw translates one.
        void OnChainReady();
        void MakeNativePrograms();
        bool MakeGateway();
        void StartProbe();

        Settings m_settings;

        std::mutex                                        m_lock;  ///< guards m_shaders against the chain-ready callback and Stop
        bool                                              m_stopped = false;
        /// Every program the switch translated from the game's Direct3D 9 bytecode, kept in <game>\Cache\VulkanShaders.
        std::shared_ptr<wxl::vulkan::render::legacy::Dx9ShaderLibrary> m_shaders;
        std::shared_ptr<wxl::vulkan::render::native::Registry>         m_nativePrograms;

        /// The probe's result, for the switch: Vulkan starts only when the terminal asks, after the start's probe (which
        /// lets the loader go).
        std::promise<void>             m_probeDone;
        std::shared_future<void>       m_probeShared;  ///< m_probeDone's, for the switch and the services
        wxl::vulkan::render::ProbeResult            m_probeResult;
        /// The services for other plugins; it outlives the gateway, whose sessions call it.
        std::unique_ptr<api::VulkanApis> m_apis;
        std::unique_ptr<GxSwitchGateway> m_gateway;
        std::jthread                   m_probe;
    };
}
