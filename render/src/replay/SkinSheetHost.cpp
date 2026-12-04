// 64-bit GPU skin-sheet compositor for retail HD character textures (2048x1024):
// decodes SKN1 recipes, loads BLP2 layers asynchronously on background threads (keeping DXT1/DXT3/DXT5 as raw
// BC1/BC2/BC3 blocks with zero CPU decompression), caches them in a 128 MiB LRU VRAM cache, composites all layers
// in a single fullscreen Vulkan graphics pass (PsSkinCompose) directly into mip 0, and builds mips via vkCmdBlitImage.

#include "replay/ReplayExecutor.hpp"

#include <algorithm>
#include <cstring>
#include <format>

#include "kNativeFullscreenVs.hpp"
#include "kSkinComposePs.hpp"
#include "wxl/vulkan/render/replay/SkinComposeInterface.h"
#include "replay/SkinSheetCache.hpp"

namespace wxl::vulkan::render::replay {

    namespace {
        constexpr size_t kMaxPendingSheetsPerFrame = 24;
    } // namespace

    bool ReplayExecutor::EnsureSkinCompositor() {
        if (!m_skinCache) {
            m_skinCache = std::make_unique<skin::SheetCache>(m_native);
        }
        if (m_skinLinearSampler == core::kNoSlot && m_bindless) {
            core::SamplerKey lin;
            lin.magFilter  = VK_FILTER_LINEAR;
            lin.minFilter  = VK_FILTER_LINEAR;
            lin.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            lin.addressU   = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            lin.addressV   = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            lin.addressW   = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            lin.anisotropy = 1;
            m_skinLinearSampler = m_bindless->Sampler(lin);

            core::SamplerKey pt = lin;
            pt.magFilter        = VK_FILTER_NEAREST;
            pt.minFilter        = VK_FILTER_NEAREST;
            m_skinPointSampler  = m_bindless->Sampler(pt);
        }
        if (!m_skinPipeline && m_pipelines) {
            static const uint64_t vsKey = core::Pipelines::CodeKey(kNativeFullscreenVs, sizeof(kNativeFullscreenVs));
            static const uint64_t psKey = core::Pipelines::CodeKey(kSkinComposePs, sizeof(kSkinComposePs));
            core::GraphicsPipelineDesc desc;
            desc.vertex           = { kNativeFullscreenVs, sizeof(kNativeFullscreenVs), "VsMain" };
            desc.vertex.codeKey   = vsKey;
            desc.fragment         = { kSkinComposePs, sizeof(kSkinComposePs), "PsSkinCompose" };
            desc.fragment.codeKey = psKey;
            desc.colorCount       = 1;
            desc.colorFormats[0]  = VK_FORMAT_B8G8R8A8_UNORM;
            desc.depthFormat      = VK_FORMAT_UNDEFINED;
            desc.name             = "skin-compose";
            m_skinPipeline        = m_pipelines->Get(desc);
        }
        return m_skinPipeline != VK_NULL_HANDLE && m_skinLinearSampler != core::kNoSlot && m_skinPointSampler != core::kNoSlot;
    }

    bool ReplayExecutor::ComposeSkinSheet(const cap::TextureRecord& rec, const uint8_t* recipeData, uint32_t recipeSize) {
        skin::ParsedRecipe recipe;
        if (!skin::ParseSkinRecipe(recipeData, recipeSize, recipe)) return true;
        if (!EnsureSkinCompositor()) {
            m_report.error = "skin-compose pipeline creation failed";
            return false;
        }

        const uint64_t gen = m_skinCache->NextGeneration(rec.id);

        if (m_skinCache->AllLayersResolved(recipe)) {
            if (!m_liveMode || !m_inRenderPass) {
                return RenderSkinSheetGpu(rec, recipe, false, 0.0);
            }
            // Mid-frame with all layers warm: defer to the next BeginFrame so we never split an active render pass.
            skin::ReadySheet ready;
            ready.record     = rec;
            ready.generation = gen;
            ready.recipe     = std::move(recipe);
            m_skinCache->EnqueueReady(std::move(ready));
            return true;
        }

        if (m_liveMode) {
            m_skinCache->SubmitAsync(rec, gen, std::move(recipe));
            return true;
        }

        // Offline single-frame replay / GPU tests: load synchronously so the frame sees the final sheet immediately.
        skin::ReadySheet ready = m_skinCache->LoadSync(rec, gen, std::move(recipe));
        core::Ring&      ring  = m_slot->system ? *m_slot->system : *m_slot->staging;
        EndRendering();
        if (!m_skinCache->UploadPreparedLayers(ready, m_frameSerial, *m_device, *m_allocator, *m_bindless, m_frames.get(),
                                               ring, m_slot->commands, m_report.error)) {
            return false;
        }
        return RenderSkinSheetGpu(ready.record, ready.recipe, false, ready.ioMs);
    }

    bool ReplayExecutor::DrainPendingSkinSheets() {
        if (!m_skinCache || !m_slot) return true;
        std::vector<skin::ReadySheet> batch = m_skinCache->TakeReady(kMaxPendingSheetsPerFrame);
        if (batch.empty()) return true;

        const double t0 = NowUs();
        for (skin::ReadySheet& ready : batch) {
            if (!m_skinCache->IsCurrent(ready.record.id, ready.generation)) continue;
            if (!EnsureSkinCompositor()) {
                m_report.error = "skin-compose pipeline creation failed";
                return false;
            }
            core::Ring& ring = m_slot->system ? *m_slot->system : *m_slot->staging;
            if (!m_skinCache->UploadPreparedLayers(ready, m_frameSerial, *m_device, *m_allocator, *m_bindless,
                                                   m_frames.get(), ring, m_slot->commands, m_report.error)) {
                return false;
            }
            if (!RenderSkinSheetGpu(ready.record, ready.recipe, true, ready.ioMs)) {
                return false;
            }
            if (m_liveMode && m_slot && SlotRingBytes() > (48u << 20)) {
                if (!FlushMidFrame()) return false;
            }
        }
        m_frameTextureUs += NowUs() - t0;
        return true;
    }

    bool ReplayExecutor::RenderSkinSheetGpu(const cap::TextureRecord& rec, const skin::ParsedRecipe& recipe,
                                            bool wasAsync, double ioMs) {
        const double   t0 = NowUs();
        const uint32_t w  = recipe.width;
        const uint32_t h  = recipe.height;

        uint32_t mipCount = 1;
        for (uint32_t side = (std::max)(w, h); (side >> mipCount) > 0; ++mipCount) {}

        cap::TextureRecord hostRec = rec;
        hostRec.width              = w;
        hostRec.height             = h;
        hostRec.format             = 2; // GxTex_Argb8888 -> VK_FORMAT_B8G8R8A8_UNORM
        hostRec.dataFormat         = 2;
        const FormatMapping fmt    = MapTexFormat(hostRec.format, m_depthFormat);

        std::vector<cap::TextureLevelView> shapeLevels(1);
        shapeLevels[0].header.mip    = mipCount - 1;
        shapeLevels[0].header.face   = 0;
        shapeLevels[0].header.width  = 1;
        shapeLevels[0].header.height = 1;
        GpuTexture* tex = GetOrCreateTexture(hostRec, shapeLevels, fmt);
        if (!tex || !tex->rtView) return false;

        std::vector<shaders::SkinComposeLayer> gpuLayers;
        gpuLayers.reserve((std::min)(recipe.layers.size(), static_cast<size_t>(RENDER_SKIN_MAX_LAYERS)));
        for (const skin::RecipeLayer& layer : recipe.layers) {
            if (gpuLayers.size() >= RENDER_SKIN_MAX_LAYERS) break;
            const skin::CachedGpuLayer* cached = m_skinCache->FindLayer(layer.cacheKey, m_frameSerial);
            if (!cached || cached->bindlessSlot == core::kNoSlot) continue;

            const uint32_t mip = skin::ChooseLayerMip(cached->width, cached->height, cached->mips, layer.rect.w, layer.rect.h);
            const bool     lin = skin::UseLinearFilter(cached->width, cached->height, mip, layer.rect.w, layer.rect.h);

            shaders::SkinComposeLayer gl = {};
            gl.rect        = { layer.rect.x, layer.rect.y, layer.rect.w, layer.rect.h };
            gl.texSlot     = cached->bindlessSlot;
            gl.samplerSlot = lin ? m_skinLinearSampler : m_skinPointSampler;
            gl.flags       = (static_cast<uint32_t>(layer.kind) & RENDER_SKIN_FLAG_KIND_MASK)
                           | ((static_cast<uint32_t>(layer.blend) & RENDER_SKIN_FLAG_BLEND_MASK) << RENDER_SKIN_FLAG_BLEND_SHIFT)
                           | (cached->forceOpaque ? RENDER_SKIN_FLAG_FORCE_OPAQUE : 0u)
                           | ((mip & RENDER_SKIN_FLAG_MIP_MASK) << RENDER_SKIN_FLAG_MIP_SHIFT);
            gpuLayers.push_back(gl);
        }

        uint64_t layersAddr = 0;
        if (!gpuLayers.empty()) {
            const size_t         bytes = gpuLayers.size() * sizeof(shaders::SkinComposeLayer);
            const core::RingSpan sp    = m_slot->constants->Allocate(bytes, 16);
            if (!sp.data) {
                m_report.error = "constants ring full (skin-compose)";
                return false;
            }
            std::memcpy(sp.data, gpuLayers.data(), bytes);
            layersAddr = sp.address;
        }

        EndRendering();
        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;

        // Transition mip 0 to COLOR_ATTACHMENT_OPTIMAL for single-pass fullscreen GPU composition.
        const VkImageLayout prevLayout = tex->layout;
        const VkPipelineStageFlags2 prevStage =
            prevLayout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        const VkAccessFlags2 prevAccess =
            prevLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

        ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                     prevLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     prevStage, prevAccess,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     1, 1, 0, 0);

        VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color.imageView                 = tex->rtView;
        color.imageLayout               = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp                    = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
        const VkRect2D  area            = { { 0, 0 }, { w, h } };
        VkRenderingInfo rinfo           = { VK_STRUCTURE_TYPE_RENDERING_INFO };
        rinfo.renderArea                = area;
        rinfo.layerCount                = 1;
        rinfo.colorAttachmentCount      = 1;
        rinfo.pColorAttachments         = &color;

        vk.vkCmdBeginRendering(cmd, &rinfo);
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_skinPipeline);
        m_bindless->Bind(cmd);

        shaders::SkinComposePush push = {};
        push.layersAddress            = layersAddr;
        push.layerCount               = static_cast<uint32_t>(gpuLayers.size());
        push.width                    = w;
        push.height                   = h;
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

        // Build the remaining mip pyramid on the GPU with tight transfer/blit barriers (never ALL_COMMANDS).
        if (mipCount == 1) {
            ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         1, 1, 0, 0);
        } else {
            ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         prevLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         prevStage, prevAccess,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         mipCount - 1, 1, 1, 0);
            ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         1, 1, 0, 0);

            for (uint32_t mip = 1; mip < mipCount; ++mip) {
                VkImageBlit blit    = {};
                blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1 };
                blit.srcOffsets[1]  = { static_cast<int32_t>((std::max)(w >> (mip - 1), 1u)),
                                        static_cast<int32_t>((std::max)(h >> (mip - 1), 1u)), 1 };
                blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 };
                blit.dstOffsets[1]  = { static_cast<int32_t>((std::max)(w >> mip, 1u)),
                                        static_cast<int32_t>((std::max)(h >> mip, 1u)), 1 };
                vk.vkCmdBlitImage(cmd, tex->image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  tex->image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                if (mip + 1 < mipCount) {
                    ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                 1, 1, mip, 0);
                }
            }

            ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         mipCount - 1, 1, 0, 0);
            ImageBarrier(vk, cmd, tex->image.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         1, 1, mipCount - 1, 0);
        }

        tex->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        m_bound     = {};
        m_report.texturesUploaded++;
        m_skinCache->MarkCompleted(rec.id);

        m_skinCache->RecordComposed(wasAsync);
        const skin::CacheStats st = m_skinCache->Stats();
        if (st.composedCount <= 5 || st.composedCount == 10 || st.composedCount == 25 || st.composedCount % 50 == 0) {
            const double recordMs = (NowUs() - t0) / 1000.0;
            m_nativeNotes.push_back(std::format(
                "skin sheet #{} composed on GPU ({}, {}x{}, {} mips, {} layers): record {:.3f} ms, bg I/O {:.2f} ms "
                "(VRAM layer cache {} entries, {:.1f} MiB, {} hits / {} misses, {} absent)",
                st.composedCount, wasAsync ? "async" : "cache-hit", w, h, mipCount, gpuLayers.size(),
                recordMs, ioMs, st.cacheEntries, static_cast<double>(st.cacheBytes) / 1048576.0,
                st.layerHits, st.layerMisses, st.missingCached));
        }

        return true;
    }

    bool ReplayExecutor::IsSkinSheetPending(uint64_t textureId) const {
        return m_skinCache && m_skinCache->IsPending(textureId);
    }

    void ReplayExecutor::CancelSkinSheet(uint64_t textureId) {
        if (m_skinCache) m_skinCache->Cancel(textureId);
    }

    void ReplayExecutor::ShutdownSkinSheets() {
        if (m_skinCache) {
            m_skinCache->Shutdown(m_device, m_allocator);
            m_skinCache.reset();
        }
        m_skinPipeline      = VK_NULL_HANDLE;
        m_skinLinearSampler = core::kNoSlot;
        m_skinPointSampler  = core::kNoSlot;
    }

} // namespace wxl::vulkan::render::replay
