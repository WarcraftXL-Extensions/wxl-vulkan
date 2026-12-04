// The renderer's start: the Vulkan loader, the floor checked on every GPU, the GPU chosen (GpuChoice.hpp), and the
// line that says it all (wxl_docs: host/vulkan-design/hardware.md and host/vulkan-design/stages.md#stage-table):
//   host: render gpu <name> (<type>, <vendor:device>, luid <luid>, driver <driver>), Vulkan <api>, floor 1.3 ok,
//         chosen by <rule>: <why>; variants: …; <n> GPU(s), <m> meet the floor; probe <ms> ms (…), cpu <ms> ms
//
// Probe() runs it once and lets Vulkan go (nothing in the game asks the host to render yet); Context keeps
// the device for what draws (currently the tests). Below the floor there is no fallback: the reason names
// what is missing, for the fatal path of the game (wxl_docs: host/vulkan-design/hardware.md#below-the-floor).
//
// Implicit layers (overlays, capture tools: Steam, Nsight, Mirillis) are turned off for the
// process (VK_LOADER_LAYERS_DISABLE=~implicit~, loader 1.3.234 and later) unless asked: the host draws off screen,
// an overlay has nothing to draw on, and they make calls of their own (verified on real adapters).
// Inferred, not confirmed: none of them is needed to see every GPU (the vendors' switchable-graphics layers only
// sort or hide GPUs).

#ifndef WXL_VULKAN_RENDER_PROBE_HPP
#define WXL_VULKAN_RENDER_PROBE_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "wxl/vulkan/render/GpuChoice.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Timeline.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Instance.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render {

    struct ProbeOptions {
        std::string adapter;         ///< Render.Adapter (GpuChoice.hpp); empty: not set
        std::wstring exePath;        ///< Wow.exe, whose Windows GPU preference is read
        bool implicitLayers = false; ///< keep the implicit layers
        bool validation = false;     ///< VK_LAYER_KHRONOS_validation (tests)
        bool nvDiagnostics = false;  ///< rhi::DeviceOptions::nvDiagnostics (Render.SwitchGpuTrail 3)
    };

    struct ProbeTimes {
        double loader = 0;    ///< volkInitialize: vulkan-1.dll found and loaded
        double instance = 0;  ///< vkCreateInstance (the loader reads the drivers' manifests and loads them)
        double adapters = 0;  ///< every GPU's properties, features and extensions
        double choice = 0;    ///< registry and DXGI
        double total = 0;
        double cpu = 0;       ///< the calling thread's CPU time over the probe
    };

    struct ProbeResult {
        bool loader = false;         ///< a Vulkan loader of 1.3 or later was found
        bool floorMet = false;       ///< a GPU meets the floor and was chosen
        GpuChoice choice;
        rhi::AdapterInfo chosen;     ///< when floorMet
        uint32_t adapterCount = 0;
        uint32_t floorCount = 0;
        std::string fatalReason;     ///< when !floorMet: what the game's fatal message says
        std::string line;            ///< "render gpu …" (the host's log adds "host: ")
        ProbeTimes times;
    };

    /// Turns the implicit layers off for this process unless @p keep (see the header).
    void SetImplicitLayers(bool keep);

    /// "no GPU meets the floor (Vulkan 1.3 …): <name>: missing <a>, <b>; …".
    std::string FloorReason(const std::vector<rhi::AdapterInfo>& adapters);

    /// "shared image with keyed mutex (…), copy way through the section written by the GPU (…), …".
    std::string Variants(const rhi::AdapterInfo& adapter);

    /// The whole start, then Vulkan let go. Writes the adapters' lines to @p log.
    ProbeResult Probe(const ProbeOptions& options, const Logger& log);

    /// The renderer's device on the chosen GPU: the instance, the device, its allocator and the graphics timeline.
    class Context {
        public:
        /// Fails with the floor's reason when no GPU meets it (the caller stops the game with it: no fallback).
        static Result<std::unique_ptr<Context>> Create(const ProbeOptions& options, const Logger& log);

        ~Context();
        Context(const Context&) = delete;
        Context& operator=(const Context&) = delete;

        rhi::Instance& Instance() {
            return *m_instance;
        }

        rhi::Device& Device() {
            return *m_device;
        }

        rhi::Allocator& Allocator() {
            return *m_allocator;
        }

        core::Timeline& Graphics() {
            return *m_graphics;
        }

        const ProbeResult& Start() const {
            return m_start;
        }

        private:
        Context() = default;

        std::unique_ptr<rhi::Instance> m_instance;
        std::unique_ptr<rhi::Device> m_device;
        std::unique_ptr<rhi::Allocator> m_allocator;
        std::unique_ptr<core::Timeline> m_graphics;
        ProbeResult m_start;
    };

} // namespace wxl::vulkan::render

#endif
