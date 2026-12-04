// One draw of the stream recorded as Vulkan commands: the draw's programs and fixed state, its textures, its vertex
// layout and pipeline (looked up in the pipelines' flat table), what changed since the draw before
// (push constants, dynamic state, buffers), then the draw itself. This is the host's hot path (about 1.2 us a draw):
// the draw's steps are timed one draw in GxSessionTimes::timingSample (DrawLap).
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

#include <cmath>
#include <format>

namespace wxl::vulkan::render::replay {
    namespace {

        // A triangle fan as a triangle list of indices, made on the CPU (every Vulkan GPU takes it).
        void ExpandTriangleFanIndices(const uint8_t* rawIdx, uint32_t indexSize, uint32_t start, uint32_t count,
                                      bool indexed, std::vector<uint32_t>& out) {
            out.clear();
            if (count < 3) return;
            auto idxAt = [&](uint32_t i) -> uint32_t {
                if (!indexed) return start + i;
                if (indexSize == 2) {
                    uint16_t v = 0;
                    std::memcpy(&v, rawIdx + static_cast<size_t>(start + i) * 2, 2);
                    return v;
                }
                uint32_t v = 0;
                std::memcpy(&v, rawIdx + static_cast<size_t>(start + i) * 4, 4);
                return v;
            };
            const uint32_t v0 = idxAt(0);
            for (uint32_t i = 1; i + 1 < count; i++) {
                out.push_back(v0);
                out.push_back(idxAt(i));
                out.push_back(idxAt(i + 1));
            }
        }

    } // namespace

    bool ReplayExecutor::OnDraw(const cap::DrawRecord& draw) {
        m_drawTimed = (m_frameOnDraws++ % m_timingSample) == 0;
        if (!m_drawTimed) return DrawOne(draw);
        ++m_frameTimedDraws;
        const double drawStartUs = NowUs();
        struct DrawClock {
            double& total;
            double  start;
            ~DrawClock() { total += NowUs() - start; }
        } drawClock{ m_frameDrawUs, drawStartUs };
        m_drawLapUs = drawStartUs;
        return DrawOne(draw);
    }

    bool ReplayExecutor::DrawOne(const cap::DrawRecord& draw) {
        if (m_opt.maxDraws > 0 && m_report.draws >= m_opt.maxDraws) return true;
        // CGxDeviceD3d::Draw 0x006A3620 syncs the states (IStateSync) before anything, even for a draw of nothing.
        m_texGens.Sync(m_state, m_renderStates);
        m_report.draws++;
        m_frameDraws++;
        if (draw.count == 0) {
            m_frameSkippedZero++;
            return true;
        }

        const uint64_t vsId = m_renderStates[gxconst::kRsVertexShader].object;
        const uint64_t psId = m_renderStates[gxconst::kRsPixelShader].object;
        const bool     fixedVs = (vsId == 0);
        const bool     fixedPs = (psId == 0);
        if (fixedVs || fixedPs) m_report.fixedDraws++;
        else m_report.programmableDraws++;

        // On stock maps without a retail skybox overrideSunPosition, DNInfo::m_light0.m_dir is the terrain shadow
        // light (clamped at ~22 deg elevation near sunset) rather than the visual sun disk drawn by DayNight::RenderSky.
        // Capture the exact world-space direction of the rendered sun quad (4-vert fixed-function sky strip at z~1.0)
        // so native sun_shafts align to the visual sun disk to 0.0 px.
        if (m_currentColorTex == 0 && (m_sceneTag & 0xFFu) == 0u && fixedVs && fixedPs && draw.primType == 4 &&
            draw.count == 4 && m_state.viewport[4] >= 0.99f && m_state.viewport[5] == 1.0f &&
            m_renderStates[gxconst::kRsTexture0].object != 0 && m_sceneHasCur && m_envHasCur &&
            !(m_envCur.flags & cap::kNativeEnvHasOverrideSun)) {
            const float* vm = m_state.xforms[10].m;
            const float* wv = m_sceneCur.view;
            const float  vx = vm[12], vy = vm[13], vz = vm[14];
            const float  wx = vx * wv[0] + vy * wv[1] + vz * wv[2];
            const float  wy = vx * wv[4] + vy * wv[5] + vz * wv[6];
            const float  wz = vx * wv[8] + vy * wv[9] + vz * wv[10];
            const float  len2 = wx * wx + wy * wy + wz * wz;
            if (std::isfinite(len2) && len2 > 1.0e-6f) {
                const float inv = 1.0f / std::sqrt(len2);
                const float dx = wx * inv, dy = wy * inv, dz = wz * inv;
                const float dot = dx * m_envCur.sunDir[0] + dy * m_envCur.sunDir[1] + dz * m_envCur.sunDir[2];
                if (dz > -0.15f && dot > 0.3f && (!m_hasVisualSunDir || dot > m_visualSunDot)) {
                    m_visualSunDir[0] = dx;
                    m_visualSunDir[1] = dy;
                    m_visualSunDir[2] = dz;
                    m_visualSunDot    = dot;
                    m_hasVisualSunDir = true;
                }
            }
        }

        const TranslatedShader* vsProg = nullptr;
        const TranslatedShader* psProg = nullptr;
        if (!fixedVs) {
            auto it = m_shaders.find(vsId);
            if (it == m_shaders.end() || !it->second.valid) {
                m_report.drawsSkippedShader++;
                m_frameSkippedShader++;
                if (m_frameSkipNote.empty()) {
                    m_frameSkipNote = std::format("vs={:#x} present={} valid={}", vsId, it != m_shaders.end() ? 1 : 0,
                                                  (it != m_shaders.end() && it->second.valid) ? 1 : 0);
                }
                return true;
            }
            vsProg = &it->second;
        }
        if (!fixedPs) {
            auto it = m_shaders.find(psId);
            if (it == m_shaders.end() || !it->second.valid) {
                m_report.drawsSkippedShader++;
                m_frameSkippedShader++;
                if (m_frameSkipNote.empty()) {
                    m_frameSkipNote = std::format("ps={:#x} present={} valid={}", psId, it != m_shaders.end() ? 1 : 0,
                                                  (it != m_shaders.end() && it->second.valid) ? 1 : 0);
                }
                return true;
            }
            psProg = &it->second;
        }

        // The fixed pipeline's state key (every draw: the alpha test word), and its constants for a draw with a
        // fixed stage. Both are a function of the device state, the render states and the texture
        // generation (m_texGens, synced above: it changes only with a render state), built at each draw before:
        // built again only when a state chunk came since, the constants only when asked.
        shaders::Dx9Push push = {};
        if (m_fixedSerial != m_stateSerial) {
            BuildFixedDescriptor(m_state, m_renderStates, m_texGens, m_fixedDesc, nullptr, nullptr);
            legacy::EncodeDx9Fixed(m_fixedDesc, m_fixedState);
            m_fixedSerial = m_stateSerial;
        }
        std::memcpy(push.fixedState, m_fixedState, sizeof(push.fixedState));
        if ((fixedVs || fixedPs) && m_fixedConstantsSerial != m_stateSerial) {
            legacy::Dx9FixedDesc fixedDesc;
            BuildFixedDescriptor(m_state, m_renderStates, m_texGens, fixedDesc, &m_fixedVertex, &m_fixedPixel);
            m_fixedConstantsSerial = m_stateSerial;
        }
        const shaders::Dx9FixedVertex& fixedVertex = m_fixedVertex;
        const shaders::Dx9FixedPixel&  fixedPixel  = m_fixedPixel;
        if (fixedVs) NoteTexGen(m_fixedDesc);

        if (fixedVs || fixedPs) {
            std::string why;
            if (!legacy::CheckDx9Fixed(push.fixedState, &why)) {
                m_report.drawsSkippedFixed++;
                m_frameSkippedFixed++;
                if (m_frameSkipNote.empty()) m_frameSkipNote = std::format("fixed: {}", why);
                if (m_report.fixedNotes.size() < 16) m_report.fixedNotes.push_back(why);
                return true;
            }
        }

        DrawLap(0);
        // The constants and registers, allocated in the GPU ring.
        const double registersStartUs = m_drawLapUs;  // the lap just taken (DrawLap(0)); unused when the draw is not timed
        if (fixedVs) {
            const core::RingSpan sp = m_slot->constants->Allocate(sizeof(fixedVertex), 16);
            if (!sp.data) {
                m_report.error = "constants ring full (fixed vertex)";
                return false;
            }
            std::memcpy(sp.data, &fixedVertex, sizeof(fixedVertex));
            push.vertexRegisters = sp.address;
        } else {
            if (!RegistersAddress(0, vsProg->translation, push.vertexRegisters)) return false;
        }

        if (fixedPs) {
            const core::RingSpan sp = m_slot->constants->Allocate(sizeof(fixedPixel), 16);
            if (!sp.data) {
                m_report.error = "constants ring full (fixed pixel)";
                return false;
            }
            std::memcpy(sp.data, &fixedPixel, sizeof(fixedPixel));
            push.pixelRegisters = sp.address;
        } else {
            if (!RegistersAddress(1, psProg->translation, push.pixelRegisters)) return false;
        }

        if (m_drawTimed) m_frameRegistersUs += DrawLap(1) - registersStartUs;

        // Textures bindless (stages 0..15); cached per stage against m_texturesVersion (zero hash lookup on hits).
        GpuTexture* stageTextures[RENDER_DX9_STAGES] = {};
        for (uint32_t s = 0; s < RENDER_DX9_STAGES; s++) {
            const uint64_t texId = m_renderStates[gxconst::kRsTexture0 + s].object;
            uint32_t       imgSlot = m_dummySlot;
            uint32_t       smpSlot = m_dummySamplerSlot;
            if (texId) {
                GpuTexture* tex = nullptr;
                if (m_stageTexVersion[s] == m_texturesVersion && m_stageTexId[s] == texId && m_stageTexCache[s] != nullptr) {
                    tex = m_stageTexCache[s];
                } else {
                    auto tit = m_textures.find(texId);
                    if (tit == m_textures.end()) {
                        if (IsSkinSheetPending(texId)) {
                            m_report.draws--;
                            m_frameDraws--;
                            return true;  // Brand-new skin sheet still composing asynchronously: skip instead of flashing white.
                        }
                    } else {
                        tex = &tit->second;
                        m_stageTexCache[s]   = tex;
                        m_stageTexId[s]      = texId;
                        m_stageTexVersion[s] = m_texturesVersion;
                    }
                }
                stageTextures[s] = tex;
                if (tex && tex->bindlessSlot != core::kNoSlot) {
                    imgSlot = tex->bindlessSlot;
                    smpSlot = tex->samplerSlot != core::kNoSlot ? tex->samplerSlot : m_dummySamplerSlot;
                    // A depth texture is read with a depth comparison (Dx9Texture.cpp, bit 15 of the slot).
                    if (tex->isDepth) smpSlot |= RENDER_DX9_SAMPLER_COMPARE;
                    // Render.SwitchShadowAnisotropy: in a pass whose depth target is a texture (the shadow maps),
                    // a texture read with less anisotropy than it asks (its casters' alpha cut read
                    // with up to 16x anisotropy took about 4.5 ms of a frame with the shadow cascades).
                    else if (m_shadowAnisotropy && m_currentDepthTex) {
                        core::SamplerKey key = BuildSamplerKey(tex->record.flags);
                        if (key.anisotropy > m_shadowAnisotropy) {
                            key.anisotropy        = static_cast<uint8_t>(m_shadowAnisotropy);
                            const uint32_t capped = m_bindless->Sampler(key);
                            if (capped != core::kNoSlot) smpSlot = capped;
                        }
                    }
                }
            }
            push.stages[s] = (imgSlot & 0xFFFFu) | ((smpSlot & 0xFFFFu) << 16);
        }

        DrawLap(2);
        // Vertex bindings & attributes
        core::GraphicsPipelineDesc pDesc;
        // Each program's hash is taken once: Pipelines::Get does not hash the SPIR-V per draw.
        if (fixedVs) {
            static const auto     spv = legacy::Dx9FixedVertexProgram();
            static const uint64_t key = core::Pipelines::CodeKey(spv.data(), spv.size_bytes());
            pDesc.vertex         = { spv.data(), spv.size_bytes(), legacy::kDx9FixedVertexEntry };
            pDesc.vertex.codeKey = key;
        } else {
            pDesc.vertex         = { vsProg->translation.spirv.data(), vsProg->translation.spirv.size() * 4, "main" };
            pDesc.vertex.codeKey = vsProg->codeKey;
        }
        if (fixedPs) {
            static const auto     spv = legacy::Dx9FixedPixelProgram();
            static const uint64_t key = core::Pipelines::CodeKey(spv.data(), spv.size_bytes());
            pDesc.fragment         = { spv.data(), spv.size_bytes(), legacy::kDx9FixedPixelEntry };
            pDesc.fragment.codeKey = key;
        } else {
            // Render.SwitchAlphaTestVariants: a draw whose alpha test is off takes the module without it.
            const bool noTest = m_alphaTestVariants && !psProg->noAlphaTest.spirv.empty() &&
                                !(push.fixedState[RENDER_DX9_FIXED_WORD_PIXEL] & RENDER_DX9_FIXED_ALPHA_TEST);
            const legacy::Dx9Translation& module = noTest ? psProg->noAlphaTest : psProg->translation;
            pDesc.fragment         = { module.spirv.data(), module.spirv.size() * 4, "main" };
            pDesc.fragment.codeKey = noTest ? psProg->noAlphaTestKey : psProg->codeKey;
        }

        BoundStream streams[core::kMaxVertexBindings];
        uint32_t    streamCount = 0;
        uint64_t    streamBufIds[core::kMaxVertexBindings] = {};
        uint32_t    boundLocs = 0;
        uint64_t    vertexCapacity = UINT64_MAX;  ///< the vertices the smallest bound GX buffer holds

        const uint32_t requiredLocs = fixedVs
            ? ((1u << RENDER_DX9_INPUT_POSITION) | (1u << RENDER_DX9_INPUT_NORMAL) |
               (1u << RENDER_DX9_INPUT_COLOR0) | (1u << (RENDER_DX9_INPUT_COLOR0 + 1)) |
               (0xFFu << RENDER_DX9_INPUT_TEXCOORD0))
            : vsProg->translation.inputs;

        bool missingBufferCounted = false;
        for (uint32_t a = 0; a < cap::kVertexAttribs; a++) {
            const cap::VertexAttrib& attr = m_state.attribs[a];
            if (!attr.buffer || !(m_state.primVertexMask & (1u << a))) continue;
            const uint32_t loc = MapVertexLocation(attr.attrib);
            if (loc == UINT32_MAX || !(requiredLocs & (1u << loc))) continue;
            const VkFormat fmt = MapAttribFormat(attr.type);
            if (fmt == VK_FORMAT_UNDEFINED) continue;

            const cap::BufferRecord* bufRec  = nullptr;
            GpuPool*                 poolPtr = nullptr;
            BufferPoolCacheEntry&    entry   = m_attribBufCache[a];
            if (entry.version == m_buffersVersion && entry.bufId == attr.buffer && entry.buf && entry.pool) {
                bufRec  = entry.buf;
                poolPtr = entry.pool;
            } else {
                auto bit = m_buffers.find(attr.buffer);
                auto pit = bit == m_buffers.end() ? m_pools.end() : m_pools.find(bit->second.pool);
                if (pit == m_pools.end()) {
                    if (!missingBufferCounted) {
                        m_frameMissingBuffer++;
                        missingBufferCounted = true;
                    }
                    continue;
                }
                bufRec        = &bit->second;
                poolPtr       = &pit->second;
                entry.version = m_buffersVersion;
                entry.bufId   = attr.buffer;
                entry.buf     = bufRec;
                entry.pool    = poolPtr;
            }

            const uint32_t stride = bufRec->itemSize ? bufRec->itemSize : m_state.primVertexSize;
            if (!stride) continue;

            uint32_t bindingIdx = UINT32_MAX;
            for (uint32_t s = 0; s < streamCount; s++) {
                if (streamBufIds[s] == attr.buffer && streams[s].stride == stride) {
                    bindingIdx = s;
                    break;
                }
            }
            if (bindingIdx == UINT32_MAX) {
                if (streamCount >= core::kMaxVertexBindings - 1) continue;
                VkBuffer     source = VK_NULL_HANDLE;
                VkDeviceSize at     = 0;
                if (!PoolSource(*poolPtr, bufRec->index, bufRec->size, source, at)) return false;
                bindingIdx = streamCount++;
                streamBufIds[bindingIdx]       = attr.buffer;
                streams[bindingIdx].buffer     = source;
                streams[bindingIdx].offset     = at;
                streams[bindingIdx].stride     = stride;
                pDesc.vertexLayout.bindings[bindingIdx] = { bindingIdx, stride, VK_VERTEX_INPUT_RATE_VERTEX };
                vertexCapacity = (std::min)(vertexCapacity, static_cast<uint64_t>(bufRec->size / stride));
            }
            if (pDesc.vertexLayout.attributeCount < core::kMaxVertexAttributes) {
                pDesc.vertexLayout.attributes[pDesc.vertexLayout.attributeCount++] = { loc, bindingIdx, fmt, attr.offset };
                boundLocs |= (1u << loc);
            }
        }
        if (streamCount == 0) {
            m_frameSkippedStream0++;
            if (m_frameSkipNote.empty()) {
                m_frameSkipNote = std::format("str0 mask={:#x} req={:#x} fixedVs={} vs={:#x}",
                                              m_state.primVertexMask, requiredLocs, fixedVs ? 1 : 0, vsId);
            }
            return true;
        }

        // Fill every location the vertex shader reads that the format does not give (no validation warning).
        const uint32_t missingLocs = requiredLocs & ~boundLocs;
        if (missingLocs && streamCount < core::kMaxVertexBindings) {
            const uint32_t dummyBinding = streamCount++;
            streams[dummyBinding] = { m_dummyVertex.handle, 0, 0 };
            pDesc.vertexLayout.bindings[dummyBinding] = { dummyBinding, 0, VK_VERTEX_INPUT_RATE_VERTEX };
            for (uint32_t loc = 0; loc < 16 && pDesc.vertexLayout.attributeCount < core::kMaxVertexAttributes; loc++) {
                if (missingLocs & (1u << loc)) {
                    pDesc.vertexLayout.attributes[pDesc.vertexLayout.attributeCount++] = {
                        loc, dummyBinding, VK_FORMAT_R32G32B32A32_SFLOAT, 0
                    };
                }
            }
        }
        pDesc.vertexLayout.bindingCount = streamCount;

        pDesc.topology    = MapTopology(draw.primType);
        pDesc.polygonMode = (m_state.appMasterEnables & (1u << 8)) ? VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE;
        pDesc.colorCount  = 1;
        pDesc.colorFormats[0] = ColorFormat();
        pDesc.depthFormat = ActiveHasDepth() ? m_depthFormat : VK_FORMAT_UNDEFINED;
        const uint32_t colorWrite = (m_state.appMasterEnables & (1u << 4)) ? m_renderStates[gxconst::kRsColorWrite].words[0] : 0u;
        pDesc.blend[0]    = MapBlend(m_renderStates[gxconst::kRsBlendingMode].words[0], colorWrite);
        pDesc.name        = "replay-draw";

        const double     pipelineStartUs = DrawLap(3);
        const VkPipeline pipeline        = m_pipelines->Get(pDesc);
        if (m_drawTimed) m_framePipelineUs += DrawLap(4) - pipelineStartUs;
        if (m_pipelineKeys) {
            const uint64_t key = core::Pipelines::Key(pDesc);
            std::fwrite(&key, sizeof(key), 1, m_pipelineKeys.get());
        }
        if (!pipeline) {
            // A refused pipeline (said once with its VkResult by Pipelines::Get) skips its draws; the
            // session goes on (there is no D3D9 fallback, but one draw is no reason to stop the game).
            m_frameSkippedPipeline++;
            m_report.drawsSkippedPipeline++;
            if (m_frameSkipNote.empty()) {
                m_frameSkipNote = std::format("pipeline {:016x} refused", core::Pipelines::Key(pDesc));
            }
            return true;
        }

        // The textures read moved to SHADER_READ_ONLY before dynamic rendering (the textures found above:
        // nothing is added to or taken from m_textures within a draw).
        for (uint32_t s = 0; s < RENDER_DX9_STAGES; s++) {
            const uint64_t texId = m_renderStates[gxconst::kRsTexture0 + s].object;
            if (!texId) continue;
            GpuTexture* const tex = stageTextures[s];
            if (!tex) m_frameMissingTexture++;
            if (tex && tex->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                EndRendering();
                TransitionTexture(tex->image.handle,
                                  tex->isDepth ? DepthAspectMask() : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT),
                                  tex->layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, tex->mipCount, tex->layerCount);
            }
        }

        const bool zTest  = (m_state.appMasterEnables & (1u << 2)) && (m_renderStates[gxconst::kRsDepthTest].words[0] != 0);
        const bool zWrite = (m_state.appMasterEnables & (1u << 3)) && (m_renderStates[gxconst::kRsDepthWrite].words[0] != 0);
        if (m_currentColorTex == 0 && !zWrite && !fixedPs && (psProg->translation.samplers & (1u << 13)) != 0 &&
            m_renderStates[gxconst::kRsTexture0 + 13].object == 0) {
            if (const uint32_t depthStage13 = SceneDepthStage13()) {
                push.stages[13] = depthStage13;
            }
        }

        // Resolve indexed draw's PoolSource BEFORE EnsureRendering() / BindDrawState() so a stream-pool refresh can
        // never close and reopen the render pass between BindDrawState() and vkCmdDrawIndexed().
        VkBuffer     indexedSource   = VK_NULL_HANDLE;
        VkDeviceSize indexedOffset   = 0;
        VkIndexType  indexedType     = VK_INDEX_TYPE_UINT16;
        uint32_t     indexedBufSize  = 0;
        if (draw.primType != 5 && draw.batches != 0) {
            const cap::BufferRecord* ibRec  = nullptr;
            GpuPool*                 ipPool = nullptr;
            if (m_indexBufCache.version == m_buffersVersion && m_indexBufCache.bufId == m_state.primIndexBuf &&
                m_indexBufCache.buf && m_indexBufCache.pool) {
                ibRec  = m_indexBufCache.buf;
                ipPool = m_indexBufCache.pool;
            } else {
                auto ibIt = m_buffers.find(m_state.primIndexBuf);
                if (ibIt == m_buffers.end()) {
                    m_frameSkippedIndex++;
                    if (m_frameSkipNote.empty()) m_frameSkipNote = std::format("ib={:#x} missing", m_state.primIndexBuf);
                    return true;
                }
                auto ipIt = m_pools.find(ibIt->second.pool);
                if (ipIt == m_pools.end()) {
                    m_frameSkippedIndex++;
                    if (m_frameSkipNote.empty()) m_frameSkipNote = std::format("ipool={:#x} missing", ibIt->second.pool);
                    return true;
                }
                ibRec                   = &ibIt->second;
                ipPool                  = &ipIt->second;
                m_indexBufCache.version = m_buffersVersion;
                m_indexBufCache.bufId   = m_state.primIndexBuf;
                m_indexBufCache.buf     = ibRec;
                m_indexBufCache.pool    = ipPool;
            }
            indexedType    = ipPool->record.target == 2 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
            indexedBufSize = ibRec->size;
            if (!PoolSource(*ipPool, ibRec->index, ibRec->size, indexedSource, indexedOffset)) return false;
        }

        if (m_bufferBarrierNeeded) {
            EndRendering();
            BufferTransferBarrier(m_device->Vk(), m_slot->commands);
            ++m_frameBufferBarriers;
            m_bufferBarrierNeeded = false;
        }

        if ((!fixedVs && !push.vertexRegisters) || (!fixedPs && !push.pixelRegisters)) {
            Suspect("skipped a draw whose register file's address is 0",
                    std::format("vs {:#x} reg {:#x}, ps {:#x} reg {:#x}", vsId, push.vertexRegisters, psId, push.pixelRegisters));
            return true;
        }

        EnsureRendering();
        if (!m_inRenderPass) {
            m_frameSkippedNoRp++;
            if (m_frameSkipNote.empty()) {
                m_frameSkipNote = std::format("norp colorTex={:#x} present={}",
                                              m_currentColorTex, m_textures.contains(m_currentColorTex) ? 1 : 0);
            }
            return true;
        }
        const uint8_t tagCat = static_cast<uint8_t>(m_sceneTag & 0x3Fu);
        const bool writeStencil =
            (m_currentColorTex == 0 && m_currentDepthTex == 0 && DepthHasStencil() && m_activeHasDepth &&
             (m_sceneTag & 0xFFu) != 0u && (zWrite || tagCat == cap::kSceneTagWater));
        if (m_currentColorTex == 0 && m_activeHasDepth && (zWrite || writeStencil)) {
            m_sceneDepthStale = true;
        }

        const auto& vk = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        DrawLap(5);
        BindDrawState(cmd, pipeline, push, pDesc.topology, zTest, zWrite, streams, streamCount,
                      fixedVs ? 0 : vsId, vsProg, fixedPs ? 0 : psId, psProg);

        if (draw.primType == 5) { // GxPrim_TriangleFan -> triangle list
            const uint8_t* rawIdx = nullptr;
            uint32_t idxBytes = 2;
            if (draw.batches != 0) {
                auto ibIt = m_buffers.find(m_state.primIndexBuf);
                if (ibIt == m_buffers.end()) {
                    m_frameSkippedIndex++;
                    if (m_frameSkipNote.empty()) m_frameSkipNote = std::format("fan ib={:#x} missing", m_state.primIndexBuf);
                    return true;
                }
                auto ipIt = m_pools.find(ibIt->second.pool);
                if (ipIt == m_pools.end()) {
                    m_frameSkippedIndex++;
                    if (m_frameSkipNote.empty()) m_frameSkipNote = std::format("fan ipool={:#x} missing", ibIt->second.pool);
                    return true;
                }
                idxBytes = ipIt->second.record.target == 2 ? 4u : 2u;
                const size_t baseOff = ibIt->second.index;
                if (baseOff + static_cast<size_t>(draw.start + draw.count) * idxBytes > ipIt->second.cpuMirror.size()) {
                    m_frameSkippedIndex++;
                    if (m_frameSkipNote.empty()) m_frameSkipNote = "fan idx out-of-range";
                    return true;
                }
                rawIdx = ipIt->second.cpuMirror.data() + baseOff;
            }
            ExpandTriangleFanIndices(rawIdx, idxBytes, draw.start, draw.count, draw.batches != 0, m_fanIndices);
            if (m_fanIndices.empty()) {
                m_frameSkippedIndex++;
                return true;
            }
            const core::RingSpan idxSpan = m_slot->staging->Allocate(m_fanIndices.size() * 4, 4);
            if (!idxSpan.data) {
                m_report.error = "staging ring full (fan indices)";
                return false;
            }
            std::memcpy(idxSpan.data, m_fanIndices.data(), m_fanIndices.size() * 4);
            BindIndex(cmd, idxSpan.buffer, idxSpan.offset, VK_INDEX_TYPE_UINT32);
            TrailDraw(draw, vsProg, psProg, push);
            if (draw.batches != 0 && draw.maxIndex >= vertexCapacity) PastBuffer(draw, "vertices", draw.maxIndex + 1ull, vertexCapacity);
            ProfileBegin(cmd);
            vk.vkCmdDrawIndexed(cmd, static_cast<uint32_t>(m_fanIndices.size()), 1, 0, 0, 0);
        } else if (draw.batches != 0) {
            BindIndex(cmd, indexedSource, indexedOffset, indexedType);
            TrailDraw(draw, vsProg, psProg, push);
            // The GPU reads draw.start + draw.count indices from the GX index buffer's start, and the vertices
            // they name (draw.maxIndex at most, as CGxDeviceD3d::Draw gives D3D9): said when either runs past its buffer.
            const uint64_t indexBytes = (static_cast<uint64_t>(draw.start) + draw.count) * (indexedType == VK_INDEX_TYPE_UINT32 ? 4u : 2u);
            if (indexBytes > indexedBufSize) PastBuffer(draw, "index bytes", indexBytes, indexedBufSize);
            if (draw.maxIndex >= vertexCapacity) PastBuffer(draw, "vertices", draw.maxIndex + 1ull, vertexCapacity);
            ProfileBegin(cmd);
            vk.vkCmdDrawIndexed(cmd, draw.count, 1, draw.start, 0, 0);
        } else {
            TrailDraw(draw, vsProg, psProg, push);
            if (static_cast<uint64_t>(draw.start) + draw.count > vertexCapacity)
                PastBuffer(draw, "vertices", static_cast<uint64_t>(draw.start) + draw.count, vertexCapacity);
            ProfileBegin(cmd);
            vk.vkCmdDraw(cmd, draw.count, 1, draw.start, 0);
        }
        if (m_profiling) ProfileEnd(cmd, draw, vsProg, psProg, push, zTest, zWrite, colorWrite);

        m_report.drawsExecuted++;
        m_frameDrawsExecuted++;
        m_poolsReadSinceBarrier = true;
        DrawLap(8);
        return true;
    }

} // namespace wxl::vulkan::render::replay
