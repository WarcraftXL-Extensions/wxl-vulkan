// The stream's native passes: their runner. A kChunkNativePass the
// terminal wrote where an extension asked for it (wxl.gxnative), decoded and checked by ReadChunk
// (wxl/host/capture/NativePass.hpp), is run here, at its point of the stream, before the next chunk.
//
// Volumes and input bindings live in NativeVolumes.cpp; GPU timestamps and figures live in NativeStamps.cpp.

#include "replay/ReplayExecutor.hpp"

#include "kNativeFullscreenVs.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    namespace {
        constexpr size_t   kNativeNamesSaid    = 64;
        constexpr uint32_t kNativeRefusalsSaid = 16;
        constexpr size_t   kNativeSaidMax      = 256;

        std::string FlagsText(uint32_t flags) {
            if (!flags) return "none";
            std::string text;
            auto add = [&](uint32_t bit, const char* what) {
                if (flags & bit) text += (text.empty() ? "" : " + ") + std::string(what);
            };
            add(cap::kNativePassReadsScene, "reads the scene");
            add(cap::kNativePassReadsDepth, "reads the depth");
            add(cap::kNativePassBlend, "blends");
            add(cap::kNativePassCompute, "compute");
            add(cap::kNativePassLinearDepth, "reads the linear depth");
            add(cap::kNativePassHistory, "reads the frame before");
            add(cap::kNativePassReadsStencil, "reads the stencil");
            add(cap::kNativePassReadsLights, "reads the lights");
            return text;
        }

        core::SamplerKey NativeSamplerKey(uint32_t sampler) {
            core::SamplerKey key;
            const bool linear = sampler == cap::kNativeSamplerLinearClamp || sampler == cap::kNativeSamplerLinearWrap;
            const bool wrap   = sampler == cap::kNativeSamplerLinearWrap || sampler == cap::kNativeSamplerPointWrap;
            key.magFilter  = static_cast<uint8_t>(linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
            key.minFilter  = key.magFilter;
            key.mipmapMode = static_cast<uint8_t>(linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST);
            const auto mode = static_cast<uint8_t>(wrap ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
            key.addressU = key.addressV = key.addressW = mode;
            return key;
        }

        uint32_t Slot(uint32_t image, uint32_t sampler) { return (image & 0xFFFFu) | ((sampler & 0xFFFFu) << 16); }

        void MemoryBarrier(const VolkDeviceTable& vk, VkCommandBuffer cmd) {
            VkMemoryBarrier2 b = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            b.srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b.srcAccessMask    = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            b.dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            b.dstAccessMask    = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            VkDependencyInfo dep   = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &b;
            vk.vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    bool ReplayExecutor::OnNativePass(const cap::NativePassView& pass) {
        const double startUs = NowUs();
        ++m_frameNativePasses;
        m_report.nativePasses++;

        NativeRun& run = m_nativeRun;
        run.record     = pass.record;
        std::memcpy(run.inputs, pass.inputs, sizeof(run.inputs));
        if (pass.record.paramBytes) run.params.assign(pass.params, pass.params + pass.record.paramBytes);
        else run.params.clear();
        run.name.assign(pass.name.data(), pass.name.size());
        if (run.name == "wxl-modern-adt/fog") {
            m_sawRetailFogPass = true;
        }
        for (uint32_t i = 0; i < cap::kNativePassMaxInputs; ++i) run.strings[i].assign(pass.strings[i].data(), pass.strings[i].size());

        if (!m_nativeNamesSeen.contains(run.name) && m_nativeNamesSeen.size() < kNativeNamesSaid) {
            m_nativeNamesSeen.insert(run.name);
            const cap::NativePassRecord& r = run.record;
            uint32_t held = 0;
            std::string volumes;
            for (uint32_t i = 0; i < r.inputCount; ++i) {
                if (cap::NativeInputHasString(run.inputs[i].kind)) {
                    volumes += std::format("{}{} {} {}", volumes.empty() ? "" : ", ", i,
                                           run.inputs[i].kind == cap::kNativeInputFile ? "file" : "shared volume", run.strings[i]);
                    continue;
                }
                if (run.inputs[i].kind == cap::kNativeInputVolume) {
                    const cap::NativeVolumeShape v = cap::NativeVolumeOf(run.inputs[i].id);
                    volumes += std::format("{}{} {} {}x{}x{} {}", volumes.empty() ? "" : ", ", i, v.number, v.width, v.height, v.depth,
                                           run.inputs[i].sampler == cap::kNativeSamplerStorage ? "by address" : "sampled");
                    ++held;
                    continue;
                }
                held += m_textures.contains(run.inputs[i].id) ? 1u : 0u;
            }
            const bool whole   = r.rect[0] == 0 && r.rect[1] == 0 && r.rect[2] == 0 && r.rect[3] == 0;
            const bool compute = (r.flags & cap::kNativePassCompute) != 0;
            std::string note = std::format(
                "native pass {} received (abi {}, flags {}, parameters {} bytes, inputs {} of which the host holds {} textures and volumes{}, {}); "
                "the next ones are counted in the frame lines",
                run.name, r.abi, FlagsText(r.flags), r.paramBytes, r.inputCount, held,
                volumes.empty() ? std::string() : " (volumes and files: input, what, use: " + volumes + ")",
                compute ? std::format("dispatched {} x {} x {} groups", r.rect[0], r.rect[1], r.rect[2])
                        : std::format("target {}{}, {}", r.target ? std::format("texture 0x{:X}", r.target) : std::string("the back buffer"),
                                      r.target ? (m_textures.contains(r.target) ? " (held)" : " (not held)") : "",
                                      whole ? std::string("the whole target")
                                            : std::format("rectangle {},{} to {},{}", r.rect[0], r.rect[1], r.rect[2], r.rect[3])));
            m_report.nativePassNotes.push_back(note);
            m_nativeNotes.push_back(std::move(note));
        }

        if (m_trail) {
            const uint32_t key = static_cast<uint32_t>(std::hash<std::string>{}(run.name));
            if (!m_trailNames.contains(key)) m_trailNames.emplace(key, run.name);
            m_trail->Mark(core::TrailKind::Native, m_frameNativePasses, key);
        }
        std::string why, remark;
        if (!RunNativePass(run, why, remark)) {
            ++m_frameNativeSkipped;
            NativeSay(run.name, why, std::format("native pass {} skipped: {}; the frame goes on without it (said once per reason)", run.name, why));
            return true;
        }
        if (!remark.empty()) NativeSay(run.name, remark, std::format("native pass {} run, but {} (said once)", run.name, remark));
        ++m_frameNativeRun;
        m_report.nativePassesRun++;
        NativePassFigure& figure = NativeFigure(m_nativeFrameFigures, run.name);
        ++figure.runs;
        figure.cpuUs += NowUs() - startUs;
        return true;
    }

    bool ReplayExecutor::OnNativePassRefused(uint32_t size, std::string_view why) {
        ++m_frameNativeRefused;
        m_report.nativePassesRefused++;
        if (m_nativeRefusalLines >= kNativeRefusalsSaid) return true;
        ++m_nativeRefusalLines;
        std::string note = std::format("native pass refused ({} bytes): {}; skipped, the stream goes on{}", size, why,
                                       m_nativeRefusalLines == kNativeRefusalsSaid ? " (the last refusal said in this session)" : "");
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
        return true;
    }

    void ReplayExecutor::NativeSay(const std::string& name, const std::string& what, std::string note) {
        if (m_nativeSaid.size() >= kNativeSaidMax) return;
        if (!m_nativeSaid.insert(name + "|" + what).second) return;
        m_report.nativePassNotes.push_back(note);
        m_nativeNotes.push_back(std::move(note));
    }

    uint32_t ReplayExecutor::NativeNameIndex(const std::string& name) {
        for (uint32_t i = 0; i < m_nativeNames.size(); ++i)
            if (m_nativeNames[i] == name) return i;
        m_nativeNames.push_back(name);
        return static_cast<uint32_t>(m_nativeNames.size() - 1);
    }

    NativePassFigure& ReplayExecutor::NativeFigure(std::vector<NativePassFigure>& figures, const std::string& name) {
        for (NativePassFigure& f : figures)
            if (f.name == name) return f;
        figures.push_back({});
        figures.back().name = name;
        return figures.back();
    }

    VkPipeline ReplayExecutor::NativePipeline(const native::Module& module, VkFormat format, bool blend) {
        const uint64_t key = module.hash ^ (static_cast<uint64_t>(format) * 0x9E3779B97F4A7C15ull) ^ (blend ? 0xB1E2D3C4A5968778ull : 0ull);
        if (const auto found = m_nativePipelines.find(key); found != m_nativePipelines.end()) return found->second;

        static const uint64_t vertexKey = core::Pipelines::CodeKey(kNativeFullscreenVs, sizeof(kNativeFullscreenVs));
        core::GraphicsPipelineDesc desc;
        desc.vertex           = { kNativeFullscreenVs, sizeof(kNativeFullscreenVs), "VsMain" };
        desc.vertex.codeKey   = vertexKey;
        desc.fragment         = { module.words.data(), module.words.size() * 4, "PsMain" };
        desc.fragment.codeKey = core::Pipelines::CodeKey(module.words.data(), module.words.size() * 4);
        desc.topology         = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        desc.colorCount       = 1;
        desc.colorFormats[0]  = format;
        desc.depthFormat      = VK_FORMAT_UNDEFINED;
        if (blend) {
            desc.blend[0].enable   = true;
            desc.blend[0].srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
            desc.blend[0].dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            desc.blend[0].srcAlpha = VK_BLEND_FACTOR_ZERO;
            desc.blend[0].dstAlpha = VK_BLEND_FACTOR_ONE;
        }
        desc.name = "native-pass";
        const VkPipeline pipeline = m_pipelines->Get(desc);
        m_nativePipelines.emplace(key, pipeline);
        return pipeline;
    }

    bool ReplayExecutor::EnsureNativeScene(uint32_t w, uint32_t h, VkFormat format) {
        if (m_nativeSceneView && m_nativeSceneW == w && m_nativeSceneH == h && m_nativeSceneFormat == format) return true;
        RetireNativeScene();
        rhi::ImageDesc desc;
        desc.format = format;
        desc.width  = w;
        desc.height = h;
        desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.name   = "native-pass-scene";
        auto res    = m_allocator->CreateImage(desc);
        if (!res) return false;
        m_nativeScene = res.Value();
        VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        iv.image            = m_nativeScene.handle;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = format;
        iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (m_device->Vk().vkCreateImageView(m_device->Handle(), &iv, nullptr, &m_nativeSceneView) != VK_SUCCESS) {
            m_allocator->Destroy(m_nativeScene);
            m_nativeScene     = {};
            m_nativeSceneView = VK_NULL_HANDLE;
            return false;
        }
        m_nativeSceneSlot = m_bindless->AddImage(m_nativeSceneView);
        if (m_nativeSceneSlot == core::kNoSlot) {
            RetireNativeScene();
            return false;
        }
        m_nativeSceneLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        m_nativeSceneW      = w;
        m_nativeSceneH      = h;
        m_nativeSceneFormat = format;
        return true;
    }

    void ReplayExecutor::RetireNativeScene() {
        if (!m_nativeScene.handle && !m_nativeSceneView) return;
        if (m_bindless && m_frames && m_nativeSceneSlot != core::kNoSlot) m_bindless->RemoveImage(m_nativeSceneSlot, *m_frames);
        rhi::Device*    dev   = m_device;
        rhi::Allocator* alloc = m_allocator;
        rhi::Image      img   = m_nativeScene;
        VkImageView     view  = m_nativeSceneView;
        m_nativeScene         = {};
        m_nativeSceneView     = VK_NULL_HANDLE;
        m_nativeSceneSlot     = core::kNoSlot;
        m_nativeSceneW = m_nativeSceneH = 0;
        m_nativeSceneLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
        auto destroyFn = [dev, alloc, img, view]() mutable {
            if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
            if (img.handle) alloc->Destroy(img);
        };
        if (m_frames) m_frames->Defer(std::move(destroyFn));
        else destroyFn();
    }

    bool ReplayExecutor::RunNativePass(const NativeRun& run, std::string& why, std::string& remark) {
        if (!m_native) {
            why = "the engine has no registry of native programs";
            return false;
        }
        if (!m_slot || !m_hasBackbuffer) {
            why = "outside a frame";
            return false;
        }
        if (run.record.flags & cap::kNativePassCompute) return RunNativeCompute(run, why, remark);
        const std::shared_ptr<const native::Module> module = m_native->Find(run.name, native::Stage::Pixel);
        if (!module) {
            why = "its program is missing or refused (the registry's line says where it looked)";
            return false;
        }
        const cap::NativePassRecord& r = run.record;

        VkImage        image  = ActiveBackbuffer().handle;
        VkImageView    view   = ActiveBackbufferView();
        VkImageLayout* layout = &ActiveBackbufferLayout();
        VkFormat       format = VK_FORMAT_B8G8R8A8_UNORM;
        uint32_t       w = m_report.width, h = m_report.height, mips = 1, layers = 1;
        if (r.target) {
            const auto it = m_textures.find(r.target);
            if (it == m_textures.end() || !it->second.rtView || it->second.isDepth) {
                why = std::format("its target texture 0x{:X} is {}", r.target, it == m_textures.end() ? "not held by the host" : "not a colour render target");
                return false;
            }
            GpuTexture& t = it->second;
            image  = t.image.handle;
            view   = t.rtView;
            layout = &t.layout;
            format = t.image.format;
            w      = (std::max)(t.record.width, 1u);
            h      = (std::max)(t.record.height, 1u);
            mips   = t.mipCount;
            layers = t.layerCount;
        }
        VkRect2D area = { { 0, 0 }, { w, h } };
        if (r.rect[0] || r.rect[1] || r.rect[2] || r.rect[3]) {
            const int32_t x0 = (std::min)(r.rect[0], static_cast<int32_t>(w)), y0 = (std::min)(r.rect[1], static_cast<int32_t>(h));
            const int32_t x1 = (std::min)(r.rect[2], static_cast<int32_t>(w)), y1 = (std::min)(r.rect[3], static_cast<int32_t>(h));
            if (x1 <= x0 || y1 <= y0) {
                why = std::format("its rectangle {},{} to {},{} is outside its {}x{} target", r.rect[0], r.rect[1], r.rect[2], r.rect[3], w, h);
                return false;
            }
            area = { { x0, y0 }, { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0) } };
        }
        const uint32_t srcIndex   = m_activeBackbuffer;
        const uint32_t dstIndex   = srcIndex ^ 1u;
        const bool     fullTarget = (area.offset.x == 0 && area.offset.y == 0 && area.extent.width == w && area.extent.height == h);
        // Ping-pong renders into the twin backbuffer with LOAD_OP_DONT_CARE, so every pixel must be written.
        // Shaders containing discard (OpKill / OpDemoteToHelperInvocation / OpTerminateInvocation) rely on
        // untouched pixels being preserved via LOAD_OP_LOAD on the active backbuffer and use the snapshot path.
        const bool     pingPong   = (r.target == 0) &&
                                    ((r.flags & cap::kNativePassReadsScene) != 0) &&
                                    ((r.flags & cap::kNativePassBlend) == 0) &&
                                    !module->mayDiscard &&
                                    fullTarget &&
                                    (m_backbuffer[dstIndex].handle != VK_NULL_HANDLE) &&
                                    (m_backbufferView[dstIndex] != VK_NULL_HANDLE) &&
                                    (m_backbufferSlot[srcIndex] != core::kNoSlot);
        const VkPipeline pipeline = NativePipeline(*module, format, (r.flags & cap::kNativePassBlend) != 0);
        if (!pipeline) {
            why = "its pipeline was refused (Pipelines' line says why)";
            return false;
        }
        for (uint32_t s = 0; s < cap::kNativeSamplerCount; ++s)
            if (m_nativeSamplers[s] == core::kNoSlot) m_nativeSamplers[s] = m_bindless->Sampler(NativeSamplerKey(s));
        if (m_nativeSamplers[cap::kNativeSamplerLinearClamp] == core::kNoSlot || m_nativeSamplers[cap::kNativeSamplerPointClamp] == core::kNoSlot) {
            why = "no sampler slot left";
            return false;
        }

        shaders::NativePush push = {};
        push.paramBytes = static_cast<uint32_t>(run.params.size());
        push.frame      = m_nativeFrame;
        push.targetSize = { static_cast<float>(w), static_cast<float>(h) };
        push.scene      = RENDER_NATIVE_NO_SLOT;
        push.depth      = RENDER_NATIVE_NO_SLOT;
        for (uint32_t& input : push.inputs) input = RENDER_NATIVE_NO_SLOT;

        EndRendering();
        NativeScenePrepare(run, remark);
        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;

        const int32_t stamp = NativeStampBegin(cmd, run.name);
        if (!NativeWriteParams(run, push, why)) {
            NativeStampEnd(cmd, stamp);
            m_bound = {};
            return false;
        }

        if (r.flags & cap::kNativePassReadsScene) {
            if (pingPong) {
                // Zero-copy ping-pong: sample the active backbuffer directly and render into its twin.
                VkImageLayout& srcLayout = m_backbufferLayout[srcIndex];
                if (srcLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                    VkPipelineStageFlags2 srcStage  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    VkAccessFlags2        srcAccess = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                    if (srcLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                        srcStage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                        srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    } else if (srcLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    } else if (srcLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                        srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        srcAccess = 0;
                    } else if (srcLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        srcStage  = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                        srcAccess = 0;
                    }
                    ImageBarrier(vk, cmd, m_backbuffer[srcIndex].handle, VK_IMAGE_ASPECT_COLOR_BIT, srcLayout,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, srcStage, srcAccess,
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
                    srcLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    ++m_frameLayoutChanges;
                    m_gapBits |= kGapLayout;
                }
                push.scene = Slot(m_backbufferSlot[srcIndex], m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
            } else if (!EnsureNativeScene(w, h, format)) {
                remark = "the scene's copy could not be made: it reads no scene";
            } else {
                TransitionTexture(image, VK_IMAGE_ASPECT_COLOR_BIT, *layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mips, layers);
                TransitionTexture(m_nativeScene.handle, VK_IMAGE_ASPECT_COLOR_BIT, m_nativeSceneLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 1);
                VkImageCopy region    = {};
                region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                region.extent         = { w, h, 1 };
                vk.vkCmdCopyImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_nativeScene.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                TransitionTexture(m_nativeScene.handle, VK_IMAGE_ASPECT_COLOR_BIT, m_nativeSceneLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
                push.scene = Slot(m_nativeSceneSlot, m_nativeSamplers[cap::kNativeSamplerLinearClamp]);
                ++m_report.nativeSceneCopies;
            }
        }

        bool depthRead = false;
        if (r.flags & cap::kNativePassReadsDepth) {
            if (r.target) {
                remark = "it reads the depth over a texture target: the window's depth is the back buffer's, it reads none";
            } else if (!m_depthSampleView) {
                remark = "this GPU cannot sample the depth format: it reads no depth";
            } else {
                TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
                push.depth = Slot(m_depthSampleSlot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
                depthRead  = true;
            }
        }

        uint32_t                   missing = 0;
        std::vector<NativeVolume*> stored;
        m_nativeAbsent.clear();
        if (!NativeBindInputs(run, push, stored, missing, why)) {
            NativeStampEnd(cmd, stamp);
            if (depthRead)
                TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
            m_bound = {};
            return false;
        }
        if (!m_nativeAbsent.empty() && remark.empty()) remark = m_nativeAbsent + ": it reads none";
        else if (missing && remark.empty())
            remark = std::format("{} of its {} textures are not held by the host (or are its target): read as none", missing, r.inputCount);
        m_nativeAbsent.clear();

        if (pingPong) {
            VkImageLayout& dstLayout = m_backbufferLayout[dstIndex];
            if (dstLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                VkPipelineStageFlags2 srcStage  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                VkAccessFlags2        srcAccess = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                if (dstLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                    srcStage  = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    srcAccess = 0;
                } else if (dstLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                    srcStage  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                    srcAccess = 0;
                } else if (dstLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                    srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    srcAccess = 0;
                } else if (dstLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                    srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                }
                ImageBarrier(vk, cmd, m_backbuffer[dstIndex].handle, VK_IMAGE_ASPECT_COLOR_BIT, dstLayout,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, srcStage, srcAccess,
                             VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 1, 1);
                dstLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                ++m_frameLayoutChanges;
                m_gapBits |= kGapLayout;
            }
            view = m_backbufferView[dstIndex];
        } else {
            TransitionTexture(image, VK_IMAGE_ASPECT_COLOR_BIT, *layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, mips, layers);
        }

        VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color.imageView   = view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp      = pingPong ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
        color.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo info      = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        info.renderArea           = area;
        info.layerCount           = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments    = &color;
        vk.vkCmdBeginRendering(cmd, &info);

        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        m_bindless->Bind(cmd);
        vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
        const VkViewport viewport = { 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
        vk.vkCmdSetViewport(cmd, 0, 1, &viewport);
        vk.vkCmdSetScissor(cmd, 0, 1, &area);
        vk.vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
        vk.vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);
        vk.vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        vk.vkCmdSetDepthTestEnable(cmd, VK_FALSE);
        vk.vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
        vk.vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_ALWAYS);
        vk.vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
        vk.vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
        const float blendConstants[4] = {};
        vk.vkCmdSetBlendConstants(cmd, blendConstants);
        vk.vkCmdSetStencilTestEnable(cmd, VK_FALSE);
        vk.vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                             VK_COMPARE_OP_ALWAYS);
        vk.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
        vk.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
        vk.vkCmdDraw(cmd, 3, 1, 0, 0);
        vk.vkCmdEndRendering(cmd);
        if (pingPong) {
            m_activeBackbuffer = dstIndex;
            ++m_nativePingPongs;
            ++m_report.nativePingPongs;
        }

        NativeStampEnd(cmd, stamp);
        if (depthRead)
            TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
        m_bound = {};
        return true;
    }

    bool ReplayExecutor::RunNativeCompute(const NativeRun& run, std::string& why, std::string& remark) {
        const std::shared_ptr<const native::Module> module = m_native->Find(run.name, native::Stage::Compute);
        if (!module) {
            why = "its compute program is missing or refused (the registry's line says where it looked)";
            return false;
        }
        const cap::NativePassRecord& r = run.record;
        core::ShaderCode code;
        code.words   = module->words.data();
        code.bytes   = module->words.size() * 4;
        code.entry   = "CsMain";
        code.codeKey = module->hash;
        const VkPipeline pipeline = m_pipelines->GetCompute(code, run.name.c_str());
        if (!pipeline) {
            why = "its compute pipeline was refused (Pipelines' line says why)";
            return false;
        }
        for (uint32_t s = 0; s < cap::kNativeSamplerCount; ++s)
            if (m_nativeSamplers[s] == core::kNoSlot) m_nativeSamplers[s] = m_bindless->Sampler(NativeSamplerKey(s));
        if (m_nativeSamplers[cap::kNativeSamplerLinearClamp] == core::kNoSlot || m_nativeSamplers[cap::kNativeSamplerPointClamp] == core::kNoSlot) {
            why = "no sampler slot left";
            return false;
        }

        shaders::NativePush push = {};
        push.paramBytes = static_cast<uint32_t>(run.params.size());
        push.frame      = m_nativeFrame;
        push.targetSize = { static_cast<float>(m_report.width), static_cast<float>(m_report.height) };
        push.scene      = RENDER_NATIVE_NO_SLOT;
        push.depth      = RENDER_NATIVE_NO_SLOT;
        push.groupsX    = static_cast<uint32_t>(r.rect[0]);
        push.groupsY    = static_cast<uint32_t>(r.rect[1]);
        push.groupsZ    = static_cast<uint32_t>(r.rect[2]);
        for (uint32_t& input : push.inputs) input = RENDER_NATIVE_NO_SLOT;

        EndRendering();
        NativeScenePrepare(run, remark);
        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;
        const int32_t stamp = NativeStampBegin(cmd, run.name);
        if (!NativeWriteParams(run, push, why)) {
            NativeStampEnd(cmd, stamp);
            m_bound = {};
            return false;
        }

        bool depthRead = false;
        if (r.flags & cap::kNativePassReadsDepth) {
            if (!m_depthSampleView) {
                remark = "this GPU cannot sample the depth format: it reads no depth";
            } else {
                TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
                push.depth = Slot(m_depthSampleSlot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
                depthRead  = true;
            }
        }
        uint32_t                   missing = 0;
        std::vector<NativeVolume*> stored;
        m_nativeAbsent.clear();
        const bool                 bound = NativeBindInputs(run, push, stored, missing, why);
        if (bound) {
            if (!m_nativeAbsent.empty() && remark.empty()) remark = m_nativeAbsent + ": it reads none";
            else if (missing && remark.empty())
                remark = std::format("{} of its {} textures are not held by the host: read as none", missing, r.inputCount);
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            m_bindless->Bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            vk.vkCmdDispatch(cmd, push.groupsX, push.groupsY, push.groupsZ);
            MemoryBarrier(vk, cmd);
            for (NativeVolume* volume : stored) volume->written = true;
        }
        m_nativeAbsent.clear();
        NativeStampEnd(cmd, stamp);
        if (depthRead)
            TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
        m_bound = {};
        return bound;
    }

} // namespace wxl::vulkan::render::replay
