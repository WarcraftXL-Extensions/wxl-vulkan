/// ReplayExecutor integration for the native Vulkan M2 renderer.
/// Handles M2MD/M2IN/M2SV/M2AN/M2TX/M2SB/M2BO/M2MT/M2DR/M2CL capture chunks.

#include "replay/ReplayExecutor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"

namespace wxl::vulkan::render::replay {

    namespace {
        constexpr uint64_t kMaxM2FileBytes  = 64ull << 20; ///< 64 MiB single-file read ceiling
        constexpr uint32_t kM2LogInterval   = 300u;        ///< periodic summary interval in native M2 draws
    } // namespace

    bool ReplayExecutor::EnsureNativeM2() {
        if (m_m2Cache && m_m2Renderer) {
            return true;
        }
        if (!m_device || !m_allocator || !m_bindless) {
            return false;
        }
        if (!m_m2Cache) {
            m2::M2AssetCacheDesc desc;
            desc.workerThreads     = 2u;
            desc.maxModelsPerFlush = 8u;
            desc.maxBytesPerFlush  = 16ull << 20;
            desc.maxAnisotropy     = 8u;
            std::shared_ptr<native::Registry> nativeReg = m_native;
            desc.readFile = [nativeReg](const std::string& path, std::vector<uint8_t>& out) -> bool {
                if (!nativeReg) {
                    return false;
                }
                std::string where;
                return nativeReg->ReadData("wxl-host", path, out, where, kMaxM2FileBytes);
            };
            m_m2Cache = std::make_unique<m2::M2AssetCache>(*m_device, *m_allocator, *m_bindless,
                                                           std::move(desc), m_frames.get());
        }
        if (!m_m2Renderer) {
            m_m2Renderer = std::make_unique<m2::M2Renderer>(*m_device, *m_allocator, *m_bindless,
                                                            *m_m2Cache, m_frames.get());
        }
        return true;
    }

    void ReplayExecutor::FlushNativeM2Uploads() {
        if (!m_m2Cache || !m_slot) {
            return;
        }
        core::Ring& ring = m_slot->system ? *m_slot->system : *m_slot->staging;
        const m2::FlushResult fr = m_m2Cache->FlushPendingUploads(m_slot->commands, ring, m_frames.get());
        if (fr.modelsUploaded > 0u || fr.texturesUploaded > 0u) {
            m_gapBits |= kGapPoolCopy;
        }
    }

    void ReplayExecutor::ShutdownNativeM2() {
        if (m_m2Renderer) {
            m_m2Renderer->Shutdown(nullptr);
            m_m2Renderer.reset();
        }
        if (m_m2Cache) {
            m_m2Cache->Shutdown(nullptr);
            m_m2Cache.reset();
        }
        m_m2FirstLogged     = false;
        m_m2BatchDiagLogged = false;
        m_sawRetailFogPass  = false;
        m_m2LogFrames    = 0u;
        m_m2LogDrawn     = 0u;
        m_m2LogAnimated  = 0u;
        m_m2LogBones     = 0u;
        m_m2LogCulled    = 0u;
        m_m2LogPending     = 0u;
        m_m2LogIndirects   = 0u;
        for (uint64_t& c : m_m2LogLodDraws) {
            c = 0u;
        }
        m_m2LogCrossFade   = 0u;
    }

    bool ReplayExecutor::OnNativeM2Model(const cap::NativeM2ModelView& model) {
        if (!EnsureNativeM2()) {
            return true;
        }
        m2::M2ModelRequest req;
        req.modelKey = model.header.modelKey;
        req.m2Path.assign(model.m2Path);
        req.skinPaths.reserve(model.header.skinCount);
        for (uint16_t i = 0u; i < model.header.skinCount; ++i) {
            req.skinPaths.emplace_back(model.skinPaths[i]);
        }
        req.texturePaths.reserve(model.header.textureCount);
        for (uint16_t i = 0u; i < model.header.textureCount; ++i) {
            req.texturePaths.emplace_back(model.texturePaths[i]);
        }
        m_m2Cache->RequestModel(req);
        return true;
    }

    bool ReplayExecutor::OnNativeM2Instances(const cap::NativeM2InstanceRecord* records, uint32_t count) {
        if (!records || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertInstances({ records, count });
        return true;
    }

    bool ReplayExecutor::OnNativeM2Draw(const cap::NativeM2DrawHeader& header, const uint64_t* visibleBits) {
        if (!m_m2Renderer || !m_m2Cache || !m_slot || !m_hasBackbuffer || m_currentColorTex != 0 ||
            !m_sceneHasCur || !visibleBits || header.wordCount == 0u) {
            return true;
        }

        EndRendering();

        // Ensure backbuffer and depth-stencil attachment layouts are ready for Dynamic Rendering.
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(),
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 1u, 1u);
        if (m_depthLayout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1u, 1u);
        }

        // Refresh per-frame point lights SSBO if a mid-frame submit rotated command buffers.
        if (!m_frameLightsCpu.empty() &&
            (m_frameLightsAddr == 0u || m_frameLightsSlot != m_slot || m_frameLightsBegun != m_slot->begun)) {
            const size_t         lBytes = m_frameLightsCpu.size() * sizeof(cap::NativePointLight);
            const core::RingSpan lsp    = m_slot->constants->Allocate(lBytes, 16u);
            if (lsp.data) {
                std::memcpy(lsp.data, m_frameLightsCpu.data(), lBytes);
                m_frameLightsAddr  = lsp.address;
                m_frameLightsCount = static_cast<uint32_t>(m_frameLightsCpu.size());
                m_frameLightsSlot  = m_slot;
                m_frameLightsBegun = m_slot->begun;
            }
        }

        // Exact world viewport matching ReplayExecutor::CurrentViewport() (including zMin=0.0, zMax=0.94).
        const uint32_t w  = m_report.width;
        const uint32_t h  = m_report.height;
        const float    fw = static_cast<float>(w);
        const float    fh = static_cast<float>(h);
        const float*   v  = m_sceneCur.viewport;
        const float    vx = std::floor(v[0] * fw + 0.5f);
        const float    vy = std::floor((1.0f - v[3]) * fh + 0.5f);
        const float    vw = (std::max)(1.0f, std::floor(v[1] * fw - vx + 0.5f));
        const float    vh = (std::max)(1.0f, std::floor((1.0f - v[2]) * fh - vy + 0.5f));
        const float    hp = m_opt.halfPixelOffset ? 0.5f : 0.0f;

        m2::M2DrawContext ctx;
        ctx.colorView   = ActiveBackbufferView();
        ctx.colorFormat = ColorFormat();
        ctx.depthView   = (DepthHasStencil() && m_depthStencilView) ? m_depthStencilView : m_depthView;
        ctx.depthFormat = m_depthFormat;
        ctx.hasStencil  = DepthHasStencil();
        ctx.renderArea  = { { 0, 0 }, { w, h } };
        ctx.viewport    = { vx + hp, vy + hp, vw, vh, v[4], v[5] };
        ctx.scissor     = {
            { (std::clamp)(static_cast<int32_t>(vx), 0, static_cast<int32_t>(w)),
              (std::clamp)(static_cast<int32_t>(vy), 0, static_cast<int32_t>(h)) },
            { (std::min)(static_cast<uint32_t>(vw), w), (std::min)(static_cast<uint32_t>(vh), h) }
        };

        std::memcpy(ctx.view, m_sceneCur.view, sizeof(ctx.view));
        std::memcpy(ctx.proj, m_sceneCur.projection, sizeof(ctx.proj));
        std::memcpy(ctx.cameraPos, m_sceneCur.camera, sizeof(ctx.cameraPos));

        if ((header.flags & cap::kNativeM2DrawHasLighting) != 0u) {
            // Exact live CM2Lighting captured from CM2SceneRender::m_curLighting during CM2Scene::Draw(0)
            // (matches WoW Diffuse_T1 c10/c11/c12 in sRGB + view-space sun direction bit-for-bit).
            std::memcpy(ctx.sunDir, header.sunDir, sizeof(ctx.sunDir));
            std::memcpy(ctx.directColor, header.sunDiffuse, sizeof(ctx.directColor));
            std::memcpy(ctx.ambientColor, header.sunAmbient, sizeof(ctx.ambientColor));
            std::memcpy(ctx.sunColor, header.sunDiffuse, sizeof(ctx.sunColor));
            ctx.colorsAreLinear   = false;
            ctx.sunDirIsViewSpace = (header.flags & cap::kNativeM2DrawViewSpaceSun) != 0u;
            if (m_envHasCur) {
                ctx.farClip = m_envCur.fogParams[3];
            }
        } else if (m_envHasCur) {
            if (m_hasVisualSunDir && !(m_envCur.flags & cap::kNativeEnvHasOverrideSun)) {
                std::memcpy(ctx.sunDir, m_visualSunDir, sizeof(ctx.sunDir));
            } else {
                std::memcpy(ctx.sunDir, m_envCur.sunDir, sizeof(ctx.sunDir));
            }
            std::memcpy(ctx.sunColor, m_envCur.sunColor, sizeof(ctx.sunColor));
            std::memcpy(ctx.directColor, m_envCur.directColor, sizeof(ctx.directColor));
            std::memcpy(ctx.ambientColor, m_envCur.ambientColor, sizeof(ctx.ambientColor));
            ctx.farClip           = m_envCur.fogParams[3];
            ctx.colorsAreLinear   = true;
            ctx.sunDirIsViewSpace = false;
        }

        // Fog: opaque passes skip per-pixel linear fog when RetailFog post-pass owns opaque depth fog.
        // Transparent passes do not write depth, so they always apply blend-mode-aware per-pixel fog.
        const bool isTransparentPass = (header.flags & cap::kNativeM2DrawTransparent) != 0u;
        const bool retailFogActive =
            m_sawRetailFogPass || (m_envHasCur && (m_envCur.flags & cap::kNativeEnvFromRetailLight) != 0u);
        if (isTransparentPass || !retailFogActive) {
            if ((header.flags & cap::kNativeM2DrawHasFog) != 0u &&
                std::isfinite(header.fogStart) && std::isfinite(header.fogEnd) && header.fogEnd > header.fogStart) {
                std::memcpy(ctx.fogColor, header.fogColor, sizeof(ctx.fogColor));
                ctx.fogStart         = header.fogStart;
                ctx.fogEnd           = header.fogEnd;
                ctx.fogDensity       = (header.fogDensity > 1.0e-4f) ? header.fogDensity : 1.0f;
                ctx.fogColorIsLinear = false;
            } else {
                const bool  gxFogOn    = (m_renderStates[gxconst::kRsFog].words[0] != 0u);
                const float gxFogStart = BitsToFloat(m_renderStates[gxconst::kRsFogStart].words[0]);
                const float gxFogEnd   = BitsToFloat(m_renderStates[gxconst::kRsFogEnd].words[0]);
                if (gxFogOn && std::isfinite(gxFogStart) && std::isfinite(gxFogEnd) && gxFogEnd > gxFogStart) {
                    float rgba[4] = {};
                    UnpackColor(m_renderStates[gxconst::kRsFogColor].words[0], rgba);
                    ctx.fogColor[0]      = rgba[0];
                    ctx.fogColor[1]      = rgba[1];
                    ctx.fogColor[2]      = rgba[2];
                    ctx.fogStart         = gxFogStart;
                    ctx.fogEnd           = gxFogEnd;
                    ctx.fogDensity       = 1.0f;
                    ctx.fogColorIsLinear = false;
                } else if (m_envHasCur && m_envCur.fogParams[1] > m_envCur.fogParams[0]) {
                    std::memcpy(ctx.fogColor, m_envCur.fogColor, sizeof(ctx.fogColor));
                    ctx.fogStart         = m_envCur.fogParams[0];
                    ctx.fogEnd           = m_envCur.fogParams[1];
                    ctx.fogDensity       = (m_envCur.fogParams[2] > 1.0e-4f) ? m_envCur.fogParams[2] : 1.0f;
                    ctx.fogColorIsLinear = true;
                }
            }
        }

        ctx.lightsAddr           = m_frameLightsAddr;
        ctx.lightCount           = m_frameLightsCount;
        ctx.dummySlot            = m_dummySlot;
        ctx.dummySamplerSlot     = m_dummySamplerSlot;
        ctx.resolveGxTexture     = [](void* user, uint64_t gxTexId) noexcept -> uint32_t {
            return static_cast<const ReplayExecutor*>(user)->ResolveLiveGxTextureSlot(gxTexId);
        };
        ctx.resolveGxTextureUser = this;
        const bool indoor    = (header.flags & cap::kNativeM2DrawIndoor) != 0u;
        const uint32_t baseTag = isTransparentPass ? cap::kSceneTagTransparent : cap::kSceneTagM2;
        ctx.stencilRef       = baseTag | (indoor ? cap::kSceneTagIndoorBit : 0u);
        ctx.flipClipY        = true;
        ctx.frameSerial      = m_frameSerial;
        ctx.scheduler        = m_sessionDesc.taskScheduler;
        ctx.enableAnimLod    = true;
        ctx.enableLod        = true;
        ctx.debugTintMode    = (header.flags & cap::kNativeM2DrawDebugTintMode)   ? 2u
                             : (header.flags & cap::kNativeM2DrawDebugTintViolet) ? 1u
                                                                                  : 0u;
        if ((header.flags & cap::kNativeM2DrawHasAnimTime) != 0u) {
            ctx.animTimeMs = header.animTimeMs;
        } else {
            const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - m_tStart).count();
            ctx.animTimeMs = static_cast<uint32_t>(elapsedMs > 0 ? elapsedMs : 0);
        }

        const m2::M2DrawStats stats = isTransparentPass
            ? m_m2Renderer->DrawTransparent(m_slot->commands, m_slot->index, ctx, { visibleBits, header.wordCount })
            : m_m2Renderer->DrawOpaque(m_slot->commands, m_slot->index, ctx, { visibleBits, header.wordCount });

        if (stats.indirectDraws > 0u) {
            m_bound           = {};
            m_sceneDepthStale = true;
            m_gapBits |= kGapPass;
            ++m_m2LogFrames;
            m_m2LogDrawn     += stats.drawnInstances;
            m_m2LogAnimated  += stats.animatedInstances;
            m_m2LogBones     += stats.uploadedBones;
            m_m2LogCulled    += stats.culledInstances;
            m_m2LogPending   += stats.pendingInstances;
            m_m2LogIndirects += stats.indirectDraws;
            for (uint32_t l = 0u; l < 4u; ++l) {
                m_m2LogLodDraws[l] += stats.lodDraws[l];
            }
            m_m2LogCrossFade += stats.crossFadeInstances;

            if (!m_m2FirstLogged || m_m2LogFrames >= kM2LogInterval) {
                const m2::M2CacheStats cs = m_m2Cache->Stats();
                const uint32_t f          = (std::max)(m_m2LogFrames, 1u);
                std::string note = std::format(
                    "native M2 ({}): models ready {} ({} w/LODs, {} lod skins, {} skel, {} extAnim) loading {} failed {}, active slots {}, "
                    "mean/draw: drawn {:.1f} (anim {:.1f}, {:.0f} bones; lod [{:.1f},{:.1f},{:.1f},{:.1f}] xfade {:.1f}) "
                    "culled {:.1f} pending {:.1f} indirects {:.1f}; "
                    "BLP textures {} unique ({} dedup hits, {} failed{}, {:.1f} MiB mesh + {:.1f} MiB tex); "
                    "light: {} amb=({:.2f},{:.2f},{:.2f}) dif=({:.2f},{:.2f},{:.2f}) sun=({:.2f},{:.2f},{:.2f}) retailFog={} tint={}",
                    !m_m2FirstLogged ? "first draw" : "periodic",
                    cs.modelsReady, cs.modelsWithLods, cs.totalLodSkins, cs.modelsWithSkel, cs.externalAnimsLoaded,
                    cs.modelsLoading, cs.modelsFailed,
                    m_m2Renderer->ActiveSlotCount(),
                    static_cast<double>(m_m2LogDrawn) / f,
                    static_cast<double>(m_m2LogAnimated) / f,
                    static_cast<double>(m_m2LogBones) / f,
                    static_cast<double>(m_m2LogLodDraws[0]) / f,
                    static_cast<double>(m_m2LogLodDraws[1]) / f,
                    static_cast<double>(m_m2LogLodDraws[2]) / f,
                    static_cast<double>(m_m2LogLodDraws[3]) / f,
                    static_cast<double>(m_m2LogCrossFade) / f,
                    static_cast<double>(m_m2LogCulled) / f,
                    static_cast<double>(m_m2LogPending) / f,
                    static_cast<double>(m_m2LogIndirects) / f,
                    cs.uniqueTexturesLoaded, cs.textureDedupHits, cs.textureFailures,
                    cs.firstTextureFailure.empty() ? std::string{} : std::format(" [first: {}]", cs.firstTextureFailure),
                    static_cast<double>(cs.gpuMeshBytes) / 1048576.0,
                    static_cast<double>(cs.gpuTextureBytes) / 1048576.0,
                    ctx.sunDirIsViewSpace ? "CM2Lighting(view)" : "NENV(world)",
                    ctx.ambientColor[0], ctx.ambientColor[1], ctx.ambientColor[2],
                    ctx.directColor[0], ctx.directColor[1], ctx.directColor[2],
                    ctx.sunDir[0], ctx.sunDir[1], ctx.sunDir[2],
                    retailFogActive ? 1 : 0,
                    static_cast<unsigned>(ctx.debugTintMode));
                m_report.nativePassNotes.push_back(note);
                m_nativeNotes.push_back(std::move(note));
                if (!m_m2BatchDiagLogged && cs.modelsReady >= 12u) {
                    std::string diag = std::format("native M2 batches (sample): {}", m_m2Cache->DebugBatchSummary(16u));
                    m_report.nativePassNotes.push_back(diag);
                    m_nativeNotes.push_back(std::move(diag));
                    m_m2BatchDiagLogged = true;
                }
                m_m2FirstLogged  = true;
                m_m2LogFrames    = 0u;
                m_m2LogDrawn     = 0u;
                m_m2LogAnimated  = 0u;
                m_m2LogBones     = 0u;
                m_m2LogCulled    = 0u;
                m_m2LogPending   = 0u;
                m_m2LogIndirects = 0u;
                for (uint64_t& c : m_m2LogLodDraws) {
                    c = 0u;
                }
                m_m2LogCrossFade = 0u;
            }
        }
        return true;
    }

    bool ReplayExecutor::OnNativeM2Clear() {
        m_sawRetailFogPass = false;
        if (m_m2Renderer) {
            m_m2Renderer->ClearInstances();
        }
        return true;
    }

    bool ReplayExecutor::OnNativeM2SubmeshVis(const cap::NativeM2SubmeshVisRecord* records, uint32_t count) {
        if (!records || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertSubmeshVisibility({ records, count });
        return true;
    }

    bool ReplayExecutor::OnNativeM2Anim(const cap::NativeM2AnimRecord* records, uint32_t count) {
        if (!records || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertAnimStates({ records, count });
        return true;
    }

    uint32_t ReplayExecutor::ResolveLiveGxTextureSlot(uint64_t gxTexId) const noexcept {
        if (gxTexId == 0u) {
            return core::kNoSlot;
        }
        const auto it = m_textures.find(gxTexId);
        if (it == m_textures.end() || it->second.bindlessSlot == core::kNoSlot) {
            return core::kNoSlot;
        }
        if (it->second.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return core::kNoSlot;
        }
        return it->second.bindlessSlot;
    }

    bool ReplayExecutor::OnNativeM2TexOverrides(const cap::NativeM2TexOverrideView* entries, uint32_t count) {
        if (!entries || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertTexOverrides({ entries, count });
        return true;
    }

    bool ReplayExecutor::OnNativeM2SplitAnim(const cap::NativeM2SplitAnimRecord* records, uint32_t count) {
        if (!records || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertSplitAnims({ records, count });
        return true;
    }

    bool ReplayExecutor::OnNativeM2BoneOverrides(uint32_t slotId,
                                                 const cap::NativeM2BoneOverrideEntry* entries,
                                                 uint32_t count) {
        if (!EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertBoneOverrides(slotId, { entries, count });
        return true;
    }

    bool ReplayExecutor::OnNativeM2ModelTint(const cap::NativeM2ModelTintRecord* records, uint32_t count) {
        if (!records || count == 0u || !EnsureNativeM2()) {
            return true;
        }
        m_m2Renderer->UpsertModelTints({ records, count });
        return true;
    }

} // namespace wxl::vulkan::render::replay
