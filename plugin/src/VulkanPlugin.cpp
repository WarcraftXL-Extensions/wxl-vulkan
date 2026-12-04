// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan plugin's object (VulkanPlugin.hpp).

#include "VulkanPlugin.hpp"

#include "GameShaders.hpp"
#include "HostAccess.hpp"
#include "NativeFiles.hpp"
#include "PathText.hpp"
#include "api/ApiTables.hpp"
#include "api/VulkanApis.hpp"

#include "wxl/host/protocol/TimingSample.hpp"
#include "wxl/vulkan/render/legacy/Dx9ShaderLibrary.hpp"
#include "wxl/vulkan/render/native/NativeShaders.hpp"

#include <windows.h>

#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>

namespace wxl::vulkan::plugin
{
    namespace
    {
        /// The renderer's start options. The exe whose Windows GPU preference is read is the terminal's process unless
        /// Render.Exe names another (tests).
        wxl::vulkan::render::ProbeOptions RenderOptions(const Settings& settings)
        {
            wxl::vulkan::render::ProbeOptions options;
            options.adapter        = settings.adapter;
            options.implicitLayers = settings.implicitLayers;
            // The GPU trail's level 3 also asks NVIDIA's device diagnostics (what a fault's dump holds).
            options.nvDiagnostics = settings.gpuTrail >= 3;
            if (!settings.exe.empty())
                options.exePath = WideFromUtf8(settings.exe);
            else if (const uint32_t pid = Host().GetTerminalPid())
            {
                if (HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid))
                {
                    wchar_t path[MAX_PATH * 2];
                    DWORD   chars = static_cast<DWORD>(std::size(path));
                    if (QueryFullProcessImageNameW(process, 0, path, &chars)) options.exePath.assign(path, chars);
                    CloseHandle(process);
                }
            }
            return options;
        }

        /// The renderer's lines, in the host's log under the plugin's prefix.
        void RenderLine(void*, wxl::vulkan::render::LogLevel level, std::string_view line)
        {
            Log::Info("{}{}", level == wxl::vulkan::render::LogLevel::Error ? "error: " : level == wxl::vulkan::render::LogLevel::Warning ? "warning: " : "", line);
        }
    }

    VulkanPlugin::VulkanPlugin() = default;

    VulkanPlugin::~VulkanPlugin() { Stop(); }

    void __cdecl VulkanPlugin::ChainReadyCallback(void* user) { static_cast<VulkanPlugin*>(user)->OnChainReady(); }

    void __cdecl VulkanPlugin::PeriodicCallback(void* user) { static_cast<VulkanPlugin*>(user)->LogPeriodic(); }

    bool VulkanPlugin::Start()
    {
        m_settings = ReadSettings();
        const Settings& s = m_settings;
        if (!s.Active())
        {
            Log::Info("render: Vulkan not selected (Render.VulkanBackend off): no shader library, native programs or switch "
                      "thread, and the Vulkan loader is not loaded");
            return true;
        }
        host::protocol::SetTimingSample(s.timingSample);
        m_probeShared = m_probeDone.get_future().share();
        // The services for other plugins: the GPU and the hooks always, the device's tables when the switch may run.
        m_apis = std::make_unique<api::VulkanApis>(m_probeShared, &m_probeResult);
        api::Publish(Host(), *m_apis, s.selected);

        if (s.selected)
        {
            const Services& services = GetServices();
            if (!services.files)
            {
                Log::Info("render: the host publishes no files service (WXL_HOST_SVC_FILES): the switch cannot read the game's shaders");
                return false;
            }
            // The library's pack is read now, on a thread of its own.
            wxl::vulkan::render::legacy::Dx9ShaderLibraryDesc shaderDesc;
            shaderDesc.folder = ShaderFolderOf(Host().GetGameDir());
            shaderDesc.log    = wxl::vulkan::render::Logger(RenderLine, nullptr);
            m_shaders         = wxl::vulkan::render::legacy::Dx9ShaderLibrary::Open(std::move(shaderDesc));
            MakeNativePrograms();
            if (!MakeGateway()) return false;
            // At once when the chain is ready already, else on the host's requests thread once it is.
            if (!services.files->OnChainReady(&VulkanPlugin::ChainReadyCallback, this))
                Log::Info("render: the host refused the chain-ready callback: the game's shaders are not built ahead");
        }
        else
        {
            Log::Info("render: probe alone (Render.Probe): Vulkan is not selected");
        }
        Host().RegisterPeriodic(&VulkanPlugin::PeriodicCallback, this);
        StartProbe();
        return true;
    }

    void VulkanPlugin::OnChainReady()
    {
        std::lock_guard guard(m_lock);
        if (m_stopped || !m_shaders) return;
        m_shaders->BuildBase(BlsSourceOf(*GetServices().files));
    }

    // The native programs the switch's native passes run (wxl/vulkan/render/native/NativeShaders.hpp); the free files are
    // watched for changes. The Extensions folder is the host's.
    void VulkanPlugin::MakeNativePrograms()
    {
        wxl::vulkan::render::native::RegistryDesc nativeDesc;
        nativeDesc.extensions = PathFromUtf8(Host().GetExtensionsDir());
        ChainAccess(nativeDesc, *GetServices().files);
        nativeDesc.log   = wxl::vulkan::render::Logger(RenderLine, nullptr);
        nativeDesc.watch = true;
        m_nativePrograms = wxl::vulkan::render::native::Registry::Create(std::move(nativeDesc));
    }

    bool VulkanPlugin::MakeGateway()
    {
        const Settings& s = m_settings;
        GxSwitchOptions switchOptions;
        switchOptions.probe          = RenderOptions(s);
        switchOptions.probeDone      = m_probeShared;
        switchOptions.probeResult    = &m_probeResult;
        switchOptions.shaders        = m_shaders;
        switchOptions.nativePrograms = m_nativePrograms;
        switchOptions.scheduler      = GetServices().scheduler;
        switchOptions.apis           = m_apis.get();
        {
            // Where the switch writes the texels on their way to an image (the terminal's Render.SwitchTexelStaging).
            switchOptions.systemTexelStaging = s.systemTexelStaging;
            Log::Info("gx switch: texels on their way to an image written into {} (Render.SwitchTexelStaging {})",
                      s.systemTexelStaging ? "a ring in the system's memory, copied from by the GPU across the bus"
                                           : "the GPU's own memory seen through the bus (ReBAR), at the PCIe link's rate",
                      s.systemTexelStaging ? "system" : "device");
        }
        {
            // How far the GPU got in each frame, read back only when the device is lost (the terminal's
            // Render.SwitchGpuTrail).
            switchOptions.gpuTrail = s.gpuTrail;
            static const char* kTrail[] = { "off: a lost device says only VK_EXT_device_fault's report",
                                            "frames, render passes, copies and native passes marked on the GPU",
                                            ("frames, render passes, copies, native passes and every draw (with its register files' addresses) "
                                             "marked on the GPU"),
                                            "as 2, and NVIDIA's device diagnostics asked (resource tracking, automatic checkpoints)" };
            Log::Info("gx switch: GPU trail level {} ({}; read only when the device is lost; Render.SwitchGpuTrail)", s.gpuTrail,
                      kTrail[s.gpuTrail]);
        }
        // The switch's pipelines kept for the next start, beside the game's own cache: <game>\Cache\wxl-host.
        const std::filesystem::path game = PathFromUtf8(Host().GetGameDir());
        if (!game.empty())
        {
            std::error_code             ec;
            const std::filesystem::path folder = game / L"Cache" / L"wxl-host";
            std::filesystem::create_directories(folder, ec);
            switchOptions.pipelineCacheFile = PathToUtf8(folder / L"switch-pipelines.bin");
        }
        m_gateway = std::make_unique<GxSwitchGateway>(std::move(switchOptions));
        return m_gateway->Register();
    }

    // The renderer's start (wxl_docs: host/vulkan-design/hardware.md): the Vulkan 1.3 floor checked on every GPU and the GPU
    // chosen like the client's, on a thread of its own, below normal priority: the client waits for none of it (its cost is
    // in the line). Vulkan is let go after; the switch asks for it again when the terminal starts a session.
    // Below the floor there is no fallback once the game renders through the host; until then (Render.Floor log, the
    // default) the line says so and the game goes on as before. The default is an assumption.
    void VulkanPlugin::StartProbe()
    {
        const bool fatal = m_settings.floorFatal;
        m_probe = std::jthread([this, fatal] {
            SetThreadDescription(GetCurrentThread(), L"wxl-host-render-probe");
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            m_probeResult = wxl::vulkan::render::Probe(RenderOptions(m_settings), wxl::vulkan::render::Logger(RenderLine, nullptr));
            m_probeDone.set_value();
            Log::Info("{}", m_probeResult.line);
            if (m_probeResult.floorMet) return;
            if (fatal) Host().Fatal(m_probeResult.fatalReason.c_str());
            Log::Info("render: below the floor the game stops with this reason once it renders through the host"
                      "; in the D3D9 mode (Render.VulkanBackend off) the game goes on (Render.Floor log)");
        });
    }

    void VulkanPlugin::LogPeriodic()
    {
        if (m_gateway) m_gateway->LogPeriodic();
        if (m_apis) m_apis->LogPeriodic();
    }

    void VulkanPlugin::Stop()
    {
        if (m_probe.joinable()) m_probe.join();
        if (m_gateway) m_gateway->Stop();
        {
            std::lock_guard guard(m_lock);
            m_stopped = true;
            if (m_shaders) m_shaders->Stop();
        }
        m_gateway.reset();
        if (m_apis)
        {
            api::Withdraw();
            m_apis->Stop();
            m_apis.reset();
        }
        m_nativePrograms.reset();
        m_shaders.reset();
    }
}
