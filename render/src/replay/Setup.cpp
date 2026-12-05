// Setup and teardown of the executor: the Vulkan instance, device and allocator (or the session's own, through its
// Context), the frames in flight, the bindless set and the pipelines; the teardown. The backbuffer, the dummy texture
// and vertex buffer are made in SetupResources.cpp.
//
// LIVE: InitializeLive is the switch session's start (GxSession::Create). The constructor, InitSharedSystems,
// CreateBackbuffer, CreateDummyTexture and Shutdown serve both uses. The offline tool starts through Initialize
// (OfflineReplay.cpp).

#include "replay/ReplayExecutor.hpp"
#include "replay/SkinSheetCache.hpp"
#include "wxl/host/protocol/TimingSample.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    ReplayExecutor::ReplayExecutor(const GxReplayOptions& opt, GxReplayReport& report, Context* externalCtx,
                                   const GxSessionDesc* sessionDesc)
        : m_opt(opt), m_report(report), m_externalCtx(externalCtx) {
        m_shadowAnisotropy  = (std::min)(opt.shadowAnisotropy, 16u);
        m_alphaTestVariants = opt.alphaTestVariants;
        m_timingSample      = (std::max)(1u, opt.timingSample ? opt.timingSample : host::protocol::TimingSample());
        if (sessionDesc) {
            m_sessionDesc = *sessionDesc;
            m_liveMode   = true;
            m_library    = sessionDesc->shaderLibrary;
            m_native     = sessionDesc->nativePrograms;
        } else if (!opt.cacheFolder.empty()) {
            // The replay tool's own library: its pack read at once, written by Initialize's end.
            legacy::Dx9ShaderLibraryDesc libraryDesc;
            libraryDesc.folder = opt.cacheFolder;
            libraryDesc.log    = Logger([](void*, LogLevel, std::string_view line) {
                std::printf("%.*s\n", static_cast<int>(line.size()), line.data());
            }, nullptr);
            m_library = legacy::Dx9ShaderLibrary::Open(std::move(libraryDesc));
        }
        if (!sessionDesc && !opt.nativeExtensions.empty()) {
            // The tool's own registry of native programs (no data chain, no watcher).
            native::RegistryDesc nativeDesc;
            nativeDesc.extensions = std::filesystem::path(opt.nativeExtensions);
            nativeDesc.log        = Logger([](void*, LogLevel, std::string_view line) {
                std::printf("%.*s\n", static_cast<int>(line.size()), line.data());
            }, nullptr);
            m_native = native::Registry::Create(std::move(nativeDesc));
        }
        if (!opt.pipelineKeys.empty()) {
            FILE* keys = nullptr;
            if (fopen_s(&keys, opt.pipelineKeys.c_str(), "wb") == 0) m_pipelineKeys.reset(keys);
        }
        std::memset(m_registers, 0, sizeof(m_registers));
        std::memset(m_renderStates, 0, sizeof(m_renderStates));
        m_state.viewport[1] = 1.0f;
        m_state.viewport[3] = 1.0f;
        m_state.viewport[5] = 1.0f;
    }

    ReplayExecutor::~ReplayExecutor() {
        Shutdown();
    }

    std::string ReplayExecutor::SaveLibrary() {
        return m_library && !m_liveMode ? m_library->Save() : std::string();
    }

    bool ReplayExecutor::InitSharedSystems(uint32_t inFlight, uint64_t constantsChunk, uint64_t stagingChunk, uint64_t systemChunk) {
        if (!m_externalCtx) {
            rhi::InstanceDesc instDesc;
            instDesc.application = "wxl-vulkan-gx-replay";
            instDesc.validation  = m_opt.validation;
            instDesc.log         = Logger(
                [](void*, LogLevel lvl, std::string_view line) {
                    if (lvl == LogLevel::Error || lvl == LogLevel::Warning) {
                        std::fprintf(stderr, "[vk] %.*s\n", static_cast<int>(line.size()), line.data());
                    }
                },
                nullptr);
            auto instRes = rhi::Instance::Create(instDesc);
            if (!instRes) {
                m_report.error = std::format("rhi::Instance::Create: {}", instRes.Failure().what);
                return false;
            }
            m_ownedInstance = std::move(instRes.Value());
            m_instance      = m_ownedInstance.get();

            const auto& adapters          = m_instance->Adapters();
            const rhi::AdapterInfo* chosen = nullptr;
            if (m_opt.adapterIndex >= 0) {
                if (static_cast<size_t>(m_opt.adapterIndex) < adapters.size()) {
                    chosen = &adapters[static_cast<size_t>(m_opt.adapterIndex)];
                }
            } else {
                for (const auto& a : adapters) {
                    if (a.floorMet && a.caps.shaderClipDistance) {
                        chosen = &a;
                        if (a.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
                    }
                }
            }
            if (!chosen || !chosen->floorMet || !chosen->caps.shaderClipDistance) {
                m_report.error = "no GPU meets the Vulkan 1.3 + shaderClipDistance floor (no fallback)";
                return false;
            }
            m_report.adapterName = chosen->name;

            rhi::DeviceOptions deviceOptions;
            deviceOptions.nvDiagnostics = m_opt.gpuTrail >= 3;  // as the live session's Render.SwitchGpuTrail 3
            auto devRes = rhi::Device::Create(*m_instance, *chosen, deviceOptions);
            if (!devRes) {
                m_report.error = std::format("rhi::Device::Create: {}", devRes.Failure().what);
                return false;
            }
            m_ownedDevice = std::move(devRes.Value());
            m_device      = m_ownedDevice.get();

            auto allocRes = rhi::Allocator::Create(*m_instance, *m_device);
            if (!allocRes) {
                m_report.error = std::format("rhi::Allocator::Create: {}", allocRes.Failure().what);
                return false;
            }
            m_ownedAllocator = std::move(allocRes.Value());
            m_allocator      = m_ownedAllocator.get();

            auto tlRes = core::Timeline::Create(*m_device, "replay");
            if (!tlRes) {
                m_report.error = std::format("core::Timeline::Create: {}", tlRes.Failure().what);
                return false;
            }
            m_ownedTimeline = std::move(tlRes.Value());
            m_timeline      = m_ownedTimeline.get();
        } else {
            m_instance           = &m_externalCtx->Instance();
            m_device             = &m_externalCtx->Device();
            m_allocator          = &m_externalCtx->Allocator();
            m_timeline           = &m_externalCtx->Graphics();
            m_report.adapterName = m_device->Adapter().name;
        }

        // The depth format the adapter supports: prefer D24_UNORM_S8_UINT, falling back to D32_SFLOAT_S8_UINT before D32_SFLOAT.
        m_depthFormat = VK_FORMAT_D32_SFLOAT;
        {
            const VkFormat preferred[] = { VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT };
            for (VkFormat candidate : preferred) {
                VkFormatProperties props = {};
                vkGetPhysicalDeviceFormatProperties(m_device->Adapter().handle, candidate, &props);
                if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                    m_depthFormat = candidate;
                    break;
                }
            }
        }

        core::FramesDesc fDesc;
        fDesc.inFlight       = inFlight;
        fDesc.constantsChunk = constantsChunk;
        fDesc.stagingChunk   = stagingChunk;
        fDesc.systemChunk    = systemChunk;
        auto framesRes       = core::Frames::Create(*m_device, *m_allocator, *m_timeline, fDesc);
        if (!framesRes) {
            m_report.error = std::format("core::Frames::Create: {}", framesRes.Failure().what);
            return false;
        }
        m_frames = std::move(framesRes.Value());

        // The GPU's trail, read only once the device is lost (written to the log through a warning: the
        // engine's log takes the renderer's warnings and errors only).
        {
            std::string why;
            m_trail = core::GpuTrail::Create(*m_device, *m_allocator, m_frames->InFlight(), m_liveMode ? m_sessionDesc.gpuTrail : m_opt.gpuTrail, why);
            if (m_liveMode || m_opt.gpuTrail) m_device->Log().Warning("gpu trail (Render.SwitchGpuTrail): {}", why);
        }

        auto bindRes = core::Bindless::Create(*m_device, core::BindlessDesc{});
        if (!bindRes) {
            m_report.error = std::format("core::Bindless::Create: {}", bindRes.Failure().what);
            return false;
        }
        m_bindless = std::move(bindRes.Value());

        core::PipelinesDesc pipelinesDesc;
        pipelinesDesc.cacheFile = m_sessionDesc.pipelineCacheFile;
        pipelinesDesc.warm      = m_sessionDesc.pipelineWarm;
        auto pipeRes = core::Pipelines::Create(*m_device, *m_bindless, pipelinesDesc);
        if (!pipeRes) {
            m_report.error = std::format("core::Pipelines::Create: {}", pipeRes.Failure().what);
            return false;
        }
        m_pipelines = std::move(pipeRes.Value());
        return true;
    }

    bool ReplayExecutor::InitializeLive() {
        if (m_sessionDesc.width == 0 || m_sessionDesc.height == 0) {
            m_report.error = "null dimensions for GxSession";
            return false;
        }
        if (!m_sessionDesc.sharedHandles[0] || !m_sessionDesc.sharedHandles[1]) {
            m_report.error = "missing NT handles for GxSession (SharedImage)";
            return false;
        }

        if (!InitSharedSystems(std::clamp(m_sessionDesc.framesInFlight, 2u, core::kMaxFramesInFlight), 16u << 20, 32u << 20,
                               m_sessionDesc.systemTexelStaging ? (32u << 20) : 0u)) {
            return false;
        }

        if (!ImportShared(m_sessionDesc.width, m_sessionDesc.height, m_sessionDesc.sharedHandles[0],
                          m_sessionDesc.sharedHandles[1], m_sessionDesc.keyedMutex, m_report.error)) {
            return false;
        }

        m_slot = m_frames->Begin();
        m_bound = {};  // a command buffer begun: nothing bound in it
        if (!m_slot) {
            m_report.error = "initial Frames::Begin failed";
            return false;
        }
        m_report.width  = m_sessionDesc.width;
        m_report.height = m_sessionDesc.height;
        if (!CreateDummyTexture() || !CreateBackbuffer(m_sessionDesc.width, m_sessionDesc.height)) {
            return false;
        }
        const uint64_t val = m_frames->Submit(*m_slot, VK_NULL_HANDLE, VK_NULL_HANDLE);
        m_slot             = nullptr;
        if (!val || !m_timeline->Wait(val)) {
            m_report.error = "GxSession GPU initialisation failed";
            return false;
        }

        return true;
    }

    void ReplayExecutor::Shutdown() {
        if (!m_device || !m_allocator) return;
        if (m_frames) m_frames->WaitIdle();
        const auto& vk = m_device->Vk();
        if (m_profPool) {
            vk.vkDestroyQueryPool(m_device->Handle(), m_profPool, nullptr);
            m_profPool = VK_NULL_HANDLE;
        }
        if (m_tsPool) {
            vk.vkDestroyQueryPool(m_device->Handle(), m_tsPool, nullptr);
            m_tsPool = VK_NULL_HANDLE;
        }
        if (m_passPool) {
            vk.vkDestroyQueryPool(m_device->Handle(), m_passPool, nullptr);
            m_passPool = VK_NULL_HANDLE;
        }
        if (m_nativePool) {
            vk.vkDestroyQueryPool(m_device->Handle(), m_nativePool, nullptr);
            m_nativePool = VK_NULL_HANDLE;
        }
        // The native passes' volumes (the GPU is idle: WaitIdle above; m_frames still there).
        for (auto& volume : m_nativeVolumes) {
            if (volume->view) vk.vkDestroyImageView(m_device->Handle(), volume->view, nullptr);
            if (volume->image.handle) m_allocator->Destroy(volume->image);
            if (volume->buffer.handle) m_allocator->Destroy(volume->buffer);
        }
        m_nativeVolumes.clear();
        m_nativeVolumeBytes = 0;
        ShutdownNativeScene();  // the linear depth, its Hi-Z, the history, the files
        ShutdownSkinSheets();   // 64-bit GPU skin-sheet compositor: join workers and release VRAM layer cache
        ShutdownNativeM2();     // join async M2 workers and release GPU M2 cache & renderer
        if (m_nativeSceneView) vk.vkDestroyImageView(m_device->Handle(), m_nativeSceneView, nullptr);
        if (m_nativeScene.handle) m_allocator->Destroy(m_nativeScene);
        m_nativeSceneView = VK_NULL_HANDLE;
        m_nativeScene     = {};
        if (m_sceneStencilCopyView) vk.vkDestroyImageView(m_device->Handle(), m_sceneStencilCopyView, nullptr);
        m_sceneStencilCopyView = VK_NULL_HANDLE;
        m_sceneStencilCopySlot = core::kNoSlot;
        if (m_sceneDepthCopyView) vk.vkDestroyImageView(m_device->Handle(), m_sceneDepthCopyView, nullptr);
        if (m_sceneDepthCopy.handle) m_allocator->Destroy(m_sceneDepthCopy);
        m_sceneDepthCopyView = VK_NULL_HANDLE;
        m_sceneDepthCopy     = {};
        if (m_depthSampleView) vk.vkDestroyImageView(m_device->Handle(), m_depthSampleView, nullptr);
        m_depthSampleView = VK_NULL_HANDLE;
        for (auto& [id, tex] : m_textures) {
            if (tex.sampledView) vk.vkDestroyImageView(m_device->Handle(), tex.sampledView, nullptr);
            if (tex.rtView) vk.vkDestroyImageView(m_device->Handle(), tex.rtView, nullptr);
            m_allocator->Destroy(tex.image);
        }
        m_textures.clear();
        ++m_texturesVersion;
        for (auto& [id, pool] : m_pools) {
            m_allocator->Destroy(pool.gpuBuffer);
        }
        m_pools.clear();
        m_buffers.clear();
        ++m_buffersVersion;
        if (m_dummyView) vk.vkDestroyImageView(m_device->Handle(), m_dummyView, nullptr);
        if (m_dummyImage.handle) m_allocator->Destroy(m_dummyImage);
        if (m_dummyVertex.handle) m_allocator->Destroy(m_dummyVertex);
        for (uint32_t i = 0; i < 2; ++i) {
            if (m_bindless && m_frames && m_backbufferSlot[i] != core::kNoSlot) {
                m_bindless->RemoveImage(m_backbufferSlot[i], *m_frames);
            }
            m_backbufferSlot[i] = core::kNoSlot;
            if (m_backbufferView[i]) {
                vk.vkDestroyImageView(m_device->Handle(), m_backbufferView[i], nullptr);
                m_backbufferView[i] = VK_NULL_HANDLE;
            }
            if (m_backbuffer[i].handle) {
                m_allocator->Destroy(m_backbuffer[i]);
                m_backbuffer[i] = {};
            }
            m_backbufferLayout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        m_activeBackbuffer = 0;
        if (m_depthStencilView) vk.vkDestroyImageView(m_device->Handle(), m_depthStencilView, nullptr);
        m_depthStencilView = VK_NULL_HANDLE;
        if (m_depthView) vk.vkDestroyImageView(m_device->Handle(), m_depthView, nullptr);
        if (m_depthBuffer.handle) m_allocator->Destroy(m_depthBuffer);
        if (m_rtDepthView) vk.vkDestroyImageView(m_device->Handle(), m_rtDepthView, nullptr);
        if (m_rtDepth.handle) m_allocator->Destroy(m_rtDepth);
        m_shared[0].reset();
        m_shared[1].reset();
        // Flush deferred graveyard callbacks (including Bindless::RemoveImage) before destroying m_bindless.
        m_frames.reset();
        m_pipelines.reset();
        m_bindless.reset();
        m_trail.reset();
        m_timeline = nullptr;
        m_allocator = nullptr;
        m_device = nullptr;
        m_instance = nullptr;
        m_ownedTimeline.reset();
        m_ownedAllocator.reset();
        m_ownedDevice.reset();
        m_ownedInstance.reset();
    }

} // namespace wxl::vulkan::render::replay
