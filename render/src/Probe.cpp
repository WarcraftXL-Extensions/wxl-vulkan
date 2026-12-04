// The renderer's start (Probe.hpp).

#include "wxl/vulkan/render/Probe.hpp"

#include <windows.h>

#include <chrono>
#include <format>

namespace wxl::vulkan::render {

    namespace {
        using Clock = std::chrono::steady_clock;

        double Ms(Clock::time_point from, Clock::time_point to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        }

        double ThreadCpuMs() {
            FILETIME created, exited, kernel, user;
            GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user);
            const auto ticks = [](const FILETIME& f) { return (static_cast<uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
            return static_cast<double>(ticks(kernel) + ticks(user)) / 10000.0;
        }

        /// The instance, the GPUs and the choice; @p instance keeps the instance for Context.
        ProbeResult Run(const ProbeOptions& options, const Logger& log, std::unique_ptr<rhi::Instance>& instance) {
            ProbeResult result;
            const double cpu0 = ThreadCpuMs();
            const auto t0 = Clock::now();
            SetImplicitLayers(options.implicitLayers);

            const bool loader = volkInitialize() == VK_SUCCESS;
            const auto t1 = Clock::now();
            result.times.loader = Ms(t0, t1);

            if (!loader) {
                result.fatalReason = "no Vulkan loader on this machine (vulkan-1.dll is missing): the host renders with Vulkan 1.3";
            } else {
                rhi::InstanceDesc desc;
                desc.validation = options.validation;
                desc.log = log;
                auto created = rhi::Instance::Create(desc);
                const auto t2 = Clock::now();
                result.times.instance = Ms(t1, t2);

                if (!created) {
                    result.fatalReason = std::format("Vulkan cannot start: {}", created.Failure().what);
                } else {
                    result.loader = true;
                    instance = std::move(created.Value());
                    const std::vector<rhi::AdapterInfo>& adapters = instance->Adapters();
                    const auto t3 = Clock::now();
                    result.times.adapters = Ms(t2, t3);
                    result.adapterCount = static_cast<uint32_t>(adapters.size());

                    for (const rhi::AdapterInfo& adapter : adapters) {
                        result.floorCount += adapter.floorMet ? 1 : 0;
                    }

                    GpuChoiceInput input;
                    input.setting = options.adapter;
                    input.exePath = options.exePath;
                    input.preference = ReadGpuPreference(options.exePath);
                    input.dxgi = ReadDxgi();
                    result.choice = ChooseGpu(adapters, input);
                    result.times.choice = Ms(t3, Clock::now());

                    if (result.choice.adapter != rhi::kNoAdapter) {
                        result.floorMet = true;
                        result.chosen = adapters[result.choice.adapter];
                    } else {
                        result.fatalReason = FloorReason(adapters);
                    }
                }
            }

            result.times.total = Ms(t0, Clock::now());
            result.times.cpu = ThreadCpuMs() - cpu0;
            const ProbeTimes& t = result.times;
            const std::string times = std::format("probe {:.1f} ms (loader {:.1f}, instance {:.1f}, adapters {:.1f}, choice {:.1f}), cpu {:.1f} ms, implicit layers {}",
                                                  t.total, t.loader, t.instance, t.adapters, t.choice, t.cpu, options.implicitLayers ? "on" : "off");

            if (result.floorMet) {
                const rhi::AdapterInfo& a = result.chosen;
                result.line = std::format("render gpu {} ({}, {:04x}:{:04x}, luid {}, driver {} {}), Vulkan {}, floor 1.3 ok, chosen by {}: {}; variants: {}; "
                                          "{} GPU(s), {} meet the floor; {}",
                                          a.name, rhi::AdapterTypeName(a.type), a.vendorId, a.deviceId, rhi::LuidString(a.luid),
                                          a.driverName.empty() ? "?" : a.driverName, a.driverInfo, rhi::VersionString(a.apiVersion), result.choice.rule,
                                          result.choice.why, Variants(a), result.adapterCount, result.floorCount, times);
            } else {
                result.line = std::format("render gpu none, floor 1.3 MISSING: {}; {} GPU(s); {}", result.fatalReason, result.adapterCount, times);
            }

            return result;
        }
    }

    void SetImplicitLayers(bool keep) {
        SetEnvironmentVariableW(L"VK_LOADER_LAYERS_DISABLE", keep ? nullptr : L"~implicit~");
    }

    std::string FloorReason(const std::vector<rhi::AdapterInfo>& adapters) {
        std::string reason = "no GPU meets the Vulkan 1.3 floor of the host (dynamic rendering, synchronization2, timeline semaphores, buffer device "
                             "addresses, descriptor indexing, maintenance4, BC textures, 64-bit shader integers, external memory win32)";

        if (adapters.empty()) {
            return reason + ": Vulkan sees no GPU";
        }

        for (size_t i = 0; i < adapters.size(); i++) {
            const rhi::AdapterInfo& a = adapters[i];
            reason += std::format("{} {} (Vulkan {}): ", i ? ";" : ":", a.name, rhi::VersionString(a.apiVersion));

            if (a.floorMet) {
                reason += "meets it, but is not the one chosen";
                continue;
            }

            reason += "missing";

            for (size_t m = 0; m < a.missing.size(); m++) {
                reason += (m ? ", " : " ") + a.missing[m];
            }
        }

        return reason;
    }

    std::string Variants(const rhi::AdapterInfo& a) {
        const rhi::OptionalCaps& c = a.caps;
        return std::format("shared image {}, copy way {}, pipelines {}, extended_dynamic_state3 {}, memory_budget {}, push_descriptor {}",
                           c.win32KeyedMutex ? "with win32_keyed_mutex (the order with Wow.exe's GPU work kept on the GPU)"
                                             : "without win32_keyed_mutex (the host waits for its fence, then publishes)",
                           c.externalMemoryHost ? std::format("through external_memory_host (the GPU writes the section itself, alignment {} B)", a.hostPointerAlignment)
                                                : std::string("without external_memory_host (a readback buffer, then a memcpy into the section)"),
                           c.graphicsPipelineLibrary ? "with graphics_pipeline_library (linked at once)" : "without graphics_pipeline_library (whole pipelines)",
                           c.extendedDynamicState3 ? "yes" : "no", c.memoryBudget ? "yes (tracked)" : "no (fixed budget)", c.pushDescriptor ? "yes" : "no");
    }

    ProbeResult Probe(const ProbeOptions& options, const Logger& log) {
        std::unique_ptr<rhi::Instance> instance;
        ProbeResult result = Run(options, log, instance);
        // Nothing asks the host to render yet: the drivers (unloaded by vkDestroyInstance) and the loader go
        // until something does.
        instance.reset();
        volkFinalize();
        return result;
    }

    Result<std::unique_ptr<Context>> Context::Create(const ProbeOptions& options, const Logger& log) {
        std::unique_ptr<Context> context(new Context());
        context->m_start = Run(options, log, context->m_instance);

        if (!context->m_start.floorMet) {
            return Error { context->m_start.fatalReason, VK_ERROR_FEATURE_NOT_PRESENT };
        }

        rhi::DeviceOptions deviceOptions;
        deviceOptions.nvDiagnostics = options.nvDiagnostics;
        auto device = rhi::Device::Create(*context->m_instance, context->m_start.chosen, deviceOptions);

        if (!device) {
            return device.Failure();
        }

        context->m_device = std::move(device.Value());
        auto allocator = rhi::Allocator::Create(*context->m_instance, *context->m_device);

        if (!allocator) {
            return allocator.Failure();
        }

        context->m_allocator = std::move(allocator.Value());
        auto graphics = core::Timeline::Create(*context->m_device, "graphics");

        if (!graphics) {
            return graphics.Failure();
        }

        context->m_graphics = std::move(graphics.Value());
        return context;
    }

    Context::~Context() {
        if (m_device) {
            m_device->Vk().vkDeviceWaitIdle(m_device->Handle());
        }

        m_graphics.reset();
        m_allocator.reset();
        m_device.reset();
        m_instance.reset();
    }

} // namespace wxl::vulkan::render
