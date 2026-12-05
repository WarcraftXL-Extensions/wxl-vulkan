// TerrainRenderer frame graph pass: frame uniforms and chunk draw recording.

#include "wxl/vulkan/render/terrain/TerrainRenderer.hpp"
#include "terrain/TerrainRendererInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::terrain {

    using namespace detail;

    namespace {

        struct alignas(16) TerrainFrameUniforms {
            float viewProj[16] = {};
            float view[16] = {};
            float cameraPos[3] = { 0.0f, 0.0f, 0.0f };
            float heightBlendSharpness = 0.2f;
            float sunDir[3] = { 0.35f, 0.45f, 0.82f };
            float sunIntensity = 2.4f;
            float sunColor[3] = { 1.0f, 0.95f, 0.85f };
            float ambientIntensity = 0.45f;
            float skyAmbient[3] = { 0.32f, 0.48f, 0.72f };
            float fogStart = 250.0f;
            float groundAmbient[3] = { 0.18f, 0.15f, 0.12f };
            float fogEnd = 900.0f;
            float fogColor[3] = { 0.55f, 0.68f, 0.82f };
            float fogDensity = 0.0f;
            uint64_t lightGridLightsAddr = 0u;
            uint64_t lightGridHeadersAddr = 0u;
            uint64_t lightGridIndicesAddr = 0u;
            float invScreenWidth = 1.0f / 1920.0f;
            float invScreenHeight = 1.0f / 1080.0f;
            uint32_t lightGridTilesX = 0u;
            uint32_t lightGridTilesY = 0u;
            uint32_t lightGridSlicesZ = 0u;
            uint32_t lightGridActiveLights = 0u;
            float lightGridSliceScale = 0.0f;
            float lightGridSliceBias = 0.0f;
            float nearZ = 0.2f;
            float farZ = 1000.0f;
        };
        static_assert(sizeof(TerrainFrameUniforms) == 288,
                      "TerrainFrameUniforms must be 288 bytes to match Terrain.hlsl");
        static_assert(sizeof(TerrainFrameUniforms) <= kFrameUniformsStride);

        struct TerrainPush {
            uint64_t frameUniformsAddress = 0u;
            uint64_t chunkMetaAddress = 0u;
            uint32_t repeatSampler = core::kNoSlot;
            uint32_t clampSampler = core::kNoSlot;
            uint32_t tileFlags = 0u;
            uint32_t pad0 = 0u;
        };
        static_assert(sizeof(TerrainPush) == 32 && sizeof(TerrainPush) <= core::kPushBytes,
                      "TerrainPush must match Terrain.hlsl and fit within kPushBytes");

        void Normalize3(float v[3]) noexcept {
            const float lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if (lenSq > 1.0e-12f) {
                const float inv = 1.0f / std::sqrt(lenSq);
                v[0] *= inv;
                v[1] *= inv;
                v[2] *= inv;
            } else {
                v[0] = 0.0f;
                v[1] = 0.0f;
                v[2] = 1.0f;
            }
        }

    } // namespace

    Result<uint32_t> TerrainRenderer::AddPass(frame::FrameGraph& graph, const TerrainPassDesc& desc) {
        if (desc.hdrColor == frame::kInvalidTarget ||
            desc.normalRoughness == frame::kInvalidTarget ||
            desc.depthStencil == frame::kInvalidTarget) {
            return Error("TerrainRenderer::AddPass: hdrColor, normalRoughness, and depthStencil targets are required");
        }

        graph.AddPass({
            "terrain-mrt",
            {
                { desc.hdrColor, frame::ResourceUse::WriteColor },
                { desc.normalRoughness, frame::ResourceUse::WriteColor },
                { desc.depthStencil, frame::ResourceUse::WriteDepth },
            },
            [this, desc](const frame::FrameContext& fc) {
                const frame::Target* hdr = fc.targets ? fc.targets->Get(desc.hdrColor) : nullptr;
                const frame::Target* nrm = fc.targets ? fc.targets->Get(desc.normalRoughness) : nullptr;
                const frame::Target* ds = fc.targets ? fc.targets->Get(desc.depthStencil) : nullptr;
                if (!hdr || !nrm || !ds || !hdr->view || !nrm->view || !ds->view) {
                    return;
                }

                // 1. Flush any staged ADT tile uploads before entering dynamic rendering.
                FlushPendingUploads(fc.commands);

                const VkPipeline pipeline = PipelineFor(hdr->desc.format, nrm->desc.format, ds->desc.format);
                if (!pipeline) {
                    return;
                }

                // 2. Upload per-frame uniforms into the ring slot for this frame.
                const uint32_t frameSlotIdx = static_cast<uint32_t>(fc.frameIndex % core::kMaxFramesInFlight);
                const uint64_t uboByteOffset = static_cast<uint64_t>(frameSlotIdx) * kFrameUniformsStride;

                TerrainFrameUniforms ubo;
                std::memcpy(ubo.viewProj, desc.viewProj, sizeof(ubo.viewProj));
                std::memcpy(ubo.view, desc.view, sizeof(ubo.view));
                std::memcpy(ubo.cameraPos, desc.cameraPos, sizeof(ubo.cameraPos));
                ubo.heightBlendSharpness = desc.heightBlendSharpness;
                std::memcpy(ubo.sunDir, desc.sunDir, sizeof(ubo.sunDir));
                Normalize3(ubo.sunDir);
                ubo.sunIntensity = desc.sunIntensity;
                std::memcpy(ubo.sunColor, desc.sunColor, sizeof(ubo.sunColor));
                ubo.ambientIntensity = desc.ambientIntensity;
                std::memcpy(ubo.skyAmbient, desc.skyAmbient, sizeof(ubo.skyAmbient));
                ubo.fogStart = desc.fogStart;
                std::memcpy(ubo.groundAmbient, desc.groundAmbient, sizeof(ubo.groundAmbient));
                ubo.fogEnd = desc.fogEnd;
                std::memcpy(ubo.fogColor, desc.fogColor, sizeof(ubo.fogColor));
                ubo.fogDensity = desc.fogDensity;
                ubo.invScreenWidth = 1.0f / static_cast<float>((std::max)(hdr->desc.width, 1u));
                ubo.invScreenHeight = 1.0f / static_cast<float>((std::max)(hdr->desc.height, 1u));
                ubo.nearZ = desc.nearZ;
                ubo.farZ = desc.farZ;

                if (desc.lightGrid && desc.lightGrid->ActiveLightCount() > 0u) {
                    const frame::LightGridConfig& lgCfg = desc.lightGrid->Config();
                    const frame::SliceParams sp = frame::ComputeSliceParams(desc.nearZ, desc.farZ, lgCfg.slicesZ);
                    ubo.lightGridLightsAddr = desc.lightGrid->LightsAddress();
                    ubo.lightGridHeadersAddr = desc.lightGrid->HeadersAddress();
                    ubo.lightGridIndicesAddr = desc.lightGrid->IndicesAddress();
                    ubo.lightGridTilesX = lgCfg.tilesX;
                    ubo.lightGridTilesY = lgCfg.tilesY;
                    ubo.lightGridSlicesZ = lgCfg.slicesZ;
                    ubo.lightGridActiveLights = desc.lightGrid->ActiveLightCount();
                    ubo.lightGridSliceScale = sp.scale;
                    ubo.lightGridSliceBias = sp.bias;
                }

                if (m_frameUniformsBuffer.mapped) {
                    std::memcpy(static_cast<uint8_t*>(m_frameUniformsBuffer.mapped) + uboByteOffset,
                                &ubo, sizeof(ubo));
                    m_allocator->Flush(m_frameUniformsBuffer);
                }

                // 3. SIMD frustum cull each resident tile's 256 chunks and fill indirect draw buffers.
                const world::Frustum frustum = world::Frustum::FromViewProjection(desc.viewProj);
                TerrainFrameStats stats;
                struct TileDrawBatch {
                    uint32_t tileIdx = 0u;
                    uint32_t drawCount = 0u;
                    uint64_t indirectOffset = 0u;
                };
                std::vector<TileDrawBatch> batches;
                batches.reserve(m_tiles.size());

                const uint64_t indirectSlotStride =
                    static_cast<uint64_t>(world::kChunksPerTile) * sizeof(VkDrawIndexedIndirectCommand);

                for (uint32_t ti = 0; ti < m_tiles.size(); ++ti) {
                    TerrainTileGpu& tile = m_tiles[ti];
                    if (!tile.alive || !tile.indirectBuffer.mapped) {
                        continue;
                    }
                    ++stats.loadedTiles;

                    world::CullVisible(tile.bounds, frustum,
                                       world::VisibilityBits::Visible,
                                       world::VisibilityBits::Culled,
                                       m_cullScratch,
                                       desc.scheduler);
                    stats.testedChunks += m_cullScratch.testedCount;

                    const uint64_t slotOffset = static_cast<uint64_t>(frameSlotIdx) * indirectSlotStride;
                    auto* dstCmds = reinterpret_cast<VkDrawIndexedIndirectCommand*>(
                        static_cast<uint8_t*>(tile.indirectBuffer.mapped) + slotOffset);

                    uint32_t drawCount = 0u;
                    for (uint32_t chunkIdx : m_cullScratch.indices) {
                        if (chunkIdx >= world::kChunksPerTile) {
                            continue;
                        }
                        const ChunkDrawMeta& meta = tile.chunkMeta[chunkIdx];
                        if (meta.indexCount == 0u) {
                            continue;
                        }
                        VkDrawIndexedIndirectCommand& cmd = dstCmds[drawCount++];
                        cmd.indexCount = meta.indexCount;
                        cmd.instanceCount = 1u;
                        cmd.firstIndex = meta.firstIndex;
                        cmd.vertexOffset = meta.vertexOffset;
                        cmd.firstInstance = 0u;
                        stats.drawnTriangles += meta.indexCount / 3u;
                    }

                    if (drawCount > 0u) {
                        m_allocator->Flush(tile.indirectBuffer);
                        stats.visibleChunks += drawCount;
                        batches.push_back({ ti, drawCount, slotOffset });
                    }
                }

                // 4. Begin MRT Vulkan 1.3 Dynamic Rendering pass (hdrColor + normalRoughness + depthStencil).
                const VolkDeviceTable& vk = m_device->Vk();
                const bool hasStencil = frame::FormatHasStencil(ds->desc.format);

                VkRenderingAttachmentInfo colors[2] = {};
                colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[0].imageView = hdr->view;
                colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[0].loadOp = desc.clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[0].clearValue.color = { {
                    desc.clearHdrColor[0], desc.clearHdrColor[1], desc.clearHdrColor[2], desc.clearHdrColor[3]
                } };

                colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                colors[1].imageView = nrm->view;
                colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colors[1].loadOp = desc.clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                colors[1].clearValue.color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

                VkRenderingAttachmentInfo depthAtt = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                depthAtt.imageView = (hasStencil && ds->depthStencilView) ? ds->depthStencilView : ds->view;
                depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                depthAtt.loadOp = desc.clearDepthStencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depthAtt.clearValue.depthStencil = { desc.clearDepth, desc.clearStencil };

                VkRenderingAttachmentInfo stencilAtt = depthAtt;

                VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
                rendering.renderArea = { { 0, 0 }, { hdr->desc.width, hdr->desc.height } };
                rendering.layerCount = 1u;
                rendering.colorAttachmentCount = 2u;
                rendering.pColorAttachments = colors;
                rendering.pDepthAttachment = &depthAtt;
                rendering.pStencilAttachment = hasStencil ? &stencilAtt : nullptr;

                vk.vkCmdBeginRendering(fc.commands, &rendering);

                // 5. Bind pipeline, bindless descriptor set, and Vulkan 1.3 dynamic state (including stencil stamp).
                const VkViewport viewport = {
                    0.0f, 0.0f,
                    static_cast<float>(hdr->desc.width),
                    static_cast<float>(hdr->desc.height),
                    0.0f, 1.0f,
                };
                const VkRect2D scissor = { { 0, 0 }, { hdr->desc.width, hdr->desc.height } };

                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                vk.vkCmdSetViewport(fc.commands, 0u, 1u, &viewport);
                vk.vkCmdSetScissor(fc.commands, 0u, 1u, &scissor);
                vk.vkCmdSetCullMode(fc.commands, desc.cullMode);
                vk.vkCmdSetDepthTestEnable(fc.commands, desc.depthTestEnable ? VK_TRUE : VK_FALSE);
                vk.vkCmdSetDepthWriteEnable(fc.commands, desc.depthWriteEnable ? VK_TRUE : VK_FALSE);

                if (hasStencil) {
                    vk.vkCmdSetStencilTestEnable(fc.commands, VK_TRUE);
                    vk.vkCmdSetStencilOp(fc.commands,
                                         VK_STENCIL_FACE_FRONT_AND_BACK,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_REPLACE,
                                         VK_STENCIL_OP_KEEP,
                                         VK_COMPARE_OP_ALWAYS);
                    vk.vkCmdSetStencilCompareMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilWriteMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilReference(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, desc.stencilCategory & 0xFFu);
                } else {
                    vk.vkCmdSetStencilTestEnable(fc.commands, VK_FALSE);
                    vk.vkCmdSetStencilOp(fc.commands,
                                         VK_STENCIL_FACE_FRONT_AND_BACK,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_KEEP,
                                         VK_STENCIL_OP_KEEP,
                                         VK_COMPARE_OP_ALWAYS);
                    vk.vkCmdSetStencilCompareMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
                    vk.vkCmdSetStencilWriteMask(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0x00u);
                    vk.vkCmdSetStencilReference(fc.commands, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
                }

                const VkDescriptorSet bindlessSet = m_bindless->Set();
                vk.vkCmdBindDescriptorSets(fc.commands, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           m_pipelineLayout, 0u, 1u, &bindlessSet, 0u, nullptr);

                const bool multiDraw = m_device->Enabled().multiDrawIndirect;
                const VkDeviceSize vbOffset = 0u;
                const uint64_t frameUniformsAddr = m_frameUniformsBuffer.address + uboByteOffset;

                for (const TileDrawBatch& batch : batches) {
                    const TerrainTileGpu& tile = m_tiles[batch.tileIdx];

                    vk.vkCmdBindVertexBuffers(fc.commands, 0u, 1u, &tile.vertexBuffer.handle, &vbOffset);
                    vk.vkCmdBindIndexBuffer(fc.commands, tile.indexBuffer.handle, 0u, VK_INDEX_TYPE_UINT32);

                    TerrainPush push;
                    push.frameUniformsAddress = frameUniformsAddr;
                    push.chunkMetaAddress = tile.chunkMetaBuffer.address;
                    push.repeatSampler = m_repeatSampler;
                    push.clampSampler = m_clampSampler;
                    push.tileFlags = 0u;
                    vk.vkCmdPushConstants(fc.commands, m_pipelineLayout, kTerrainPushStages,
                                          0u, sizeof(push), &push);

                    if (multiDraw) {
                        vk.vkCmdDrawIndexedIndirect(fc.commands,
                                                    tile.indirectBuffer.handle,
                                                    batch.indirectOffset,
                                                    batch.drawCount,
                                                    sizeof(VkDrawIndexedIndirectCommand));
                        ++stats.indirectDrawCalls;
                    } else {
                        for (uint32_t d = 0u; d < batch.drawCount; ++d) {
                            vk.vkCmdDrawIndexedIndirect(
                                fc.commands,
                                tile.indirectBuffer.handle,
                                batch.indirectOffset + static_cast<uint64_t>(d) * sizeof(VkDrawIndexedIndirectCommand),
                                1u,
                                sizeof(VkDrawIndexedIndirectCommand));
                            ++stats.indirectDrawCalls;
                        }
                    }
                }

                vk.vkCmdEndRendering(fc.commands);
                m_lastStats = stats;
            },
        });

        return 1u;
    }

} // namespace wxl::vulkan::render::terrain
