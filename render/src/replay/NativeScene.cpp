// The scene's information the native passes read (wxl.gxnative version 3):
//   - the frame block: what the terminal's kChunkNativeFrame says of the world at its begin (CGWorldFrame::OnWorldRender),
//     written after every pass's parameters (NativeInterface.h NativeFrame);
//   - the world's linear depth (R32F, yards) and its Hi-Z (RG32F min/max, half the resolution and down), made the first
//     time a pass of the frame asks for them (kNativePassLinearDepth);
//   - the frame before's linear depth and colour (kNativePassHistory): taken at each world's end (kNativeFrameWorldEnd)
//     for kNativeHistoryFrames frames.
//
// Native images and static file uploads (KTX2, DDS) live in NativeImages.cpp; shared volumes live in NativeVolumes.cpp.

#include "replay/ReplayExecutor.hpp"

#include "kNativeHizCs.hpp"
#include "kNativeFullscreenVs.hpp"
#include "kNativeLinearDepthPs.hpp"

#include <array>
#include <cmath>
#include <format>

namespace wxl::vulkan::render::replay {

    namespace {
        /// The frames the history is still taken for after the last pass that asked for it (estimated: two seconds at 60).
        constexpr uint32_t kNativeHistoryFrames = 120;

        using Mat = std::array<double, 16>;

        Mat ToD(const float* m) {
            Mat r{};
            for (int i = 0; i < 16; ++i) r[i] = m[i];
            return r;
        }

        Mat Mul(const Mat& a, const Mat& b) {
            Mat c{};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    double s = 0;
                    for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
                    c[i * 4 + j] = s;
                }
            return c;
        }

        Mat Inverse(const Mat& m) {
            Mat inv{};
            inv[0]  = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
            inv[4]  = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
            inv[8]  = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
            inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
            inv[1]  = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
            inv[5]  = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
            inv[9]  = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
            inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
            inv[2]  = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
            inv[6]  = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
            inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
            inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
            inv[3]  = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
            inv[7]  = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
            inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
            inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
            const double det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
            if (det == 0.0 || !std::isfinite(det)) {
                Mat id{};
                id[0] = id[5] = id[10] = id[15] = 1.0;
                return id;
            }
            for (double& v : inv) v /= det;
            return inv;
        }

        void Rows(shaders::float4 (&out)[4], const Mat& m) {
            for (int i = 0; i < 4; ++i)
                out[i] = { static_cast<float>(m[i * 4 + 0]), static_cast<float>(m[i * 4 + 1]), static_cast<float>(m[i * 4 + 2]),
                           static_cast<float>(m[i * 4 + 3]) };
        }

        shaders::float4 PixelViewport(const float (&v)[6], uint32_t w, uint32_t h) {
            const float fw = static_cast<float>(w), fh = static_cast<float>(h);
            const float vx = std::floor(v[0] * fw + 0.5f);
            const float vy = std::floor((1.0f - v[3]) * fh + 0.5f);
            const float vw = (std::max)(1.0f, std::floor(v[1] * fw - vx + 0.5f));
            const float vh = (std::max)(1.0f, std::floor((1.0f - v[2]) * fh - vy + 0.5f));
            return { vx, vy, vw, vh };
        }

        void WorldRows(const cap::NativeFrameRecord& r, uint32_t w, uint32_t h, shaders::float4 (&view)[4], shaders::float4 (&proj)[4],
                       shaders::float4 (&viewProj)[4], shaders::float4 (&inverse)[4], shaders::float4& viewport, shaders::float4& range,
                       shaders::float4& camera) {
            const Mat v = ToD(r.view), p = ToD(r.projection), vp = Mul(v, p);
            Rows(view, v);
            Rows(proj, p);
            Rows(viewProj, vp);
            Rows(inverse, Inverse(vp));
            viewport = PixelViewport(r.viewport, w, h);
            range    = { r.viewport[4], r.viewport[5], r.projection[14], r.projection[10] };
            camera   = { r.camera[0], r.camera[1], r.camera[2], r.projection[10] != 0.0f ? -r.projection[14] / r.projection[10] : 0.0f };
        }

        uint32_t Slot(uint32_t image, uint32_t sampler) { return (image & 0xFFFFu) | ((sampler & 0xFFFFu) << 16); }
    }

    bool ReplayExecutor::OnNativeFrame(const cap::NativeFrameRecord& frame) {
        if (frame.event == cap::kNativeFrameWorldBegin) {
            if (!(frame.flags & cap::kNativeFrameWorld)) return true;
            if (m_sceneHasCur && m_sceneCurFrame != m_nativeFrame) {
                m_scenePrev    = m_sceneCur;
                m_sceneHasPrev = true;
            }
            m_sceneCur        = frame;
            m_sceneHasCur     = true;
            m_sceneCurFrame   = m_nativeFrame;
            m_hasVisualSunDir = false;
            m_visualSunDot    = -2.0f;
            ++m_worldsBegun;
            if (!m_sceneSaid) {
                m_sceneSaid      = true;
                const float* v   = frame.viewport;
                const float  pa  = frame.projection[14], pb = frame.projection[10];
                std::string note = std::format(
                    "native frame block: first world at client frame {}: viewport x {:.4f}..{:.4f} y {:.4f}..{:.4f}, depth range "
                    "{:.4f}..{:.4f}, projA {:.4f} projB {:.6f} (near {:.3f} yd), eye ({:.1f}, {:.1f}, {:.1f}), clock {:.3f} s; the passes read it "
                    "after their parameters",
                    frame.clientFrame, v[0], v[1], v[2], v[3], v[4], v[5], pa, pb, pb != 0.0f ? -pa / pb : 0.0f, frame.camera[0], frame.camera[1],
                    frame.camera[2], frame.seconds);
                m_report.nativePassNotes.push_back(note);
                m_nativeNotes.push_back(std::move(note));
            }
            return true;
        }
        if (frame.event == cap::kNativeFrameWorldEnd) m_sceneTag = 0;
        if (m_slot && m_hasBackbuffer && m_historyWanted && m_nativeFrame - m_historyWanted <= kNativeHistoryFrames) NativeTakeHistory();
        return true;
    }

    bool ReplayExecutor::OnSceneTag(uint32_t tag) {
        m_sceneTag = tag & 0xFFu;
        return true;
    }

    bool ReplayExecutor::OnNativeEnv(const cap::NativeEnvRecord& env) {
        m_envCur      = env;
        m_envHasCur   = (env.flags & cap::kNativeEnvValid) != 0;
        m_envCurFrame = m_nativeFrame;
        return true;
    }

    bool ReplayExecutor::OnNativeLights(const cap::NativePointLight* lights, uint32_t count) {
        count = (std::min)(count, cap::kNativeLightsMaxCount);
        m_frameLightsCpu.clear();
        m_frameLightsAddr  = 0;
        m_frameLightsCount = 0;
        m_frameLightsSlot  = nullptr;
        m_frameLightsBegun = 0;
        if (!lights || count == 0) return true;
        m_frameLightsCpu.assign(lights, lights + count);
        if (m_slot && m_slot->constants) {
            const size_t         bytes = static_cast<size_t>(count) * sizeof(cap::NativePointLight);
            const core::RingSpan sp    = m_slot->constants->Allocate(bytes, 16);
            if (sp.data) {
                std::memcpy(sp.data, lights, bytes);
                m_frameLightsAddr  = sp.address;
                m_frameLightsCount = count;
                m_frameLightsSlot  = m_slot;
                m_frameLightsBegun = m_slot->begun;
            }
        }
        return true;
    }

    bool ReplayExecutor::NativeWriteParams(const NativeRun& run, shaders::NativePush& push, std::string& why) {
        const size_t paramBytes = run.params.size();
        const size_t at         = RENDER_NATIVE_FRAME_AT(static_cast<uint32_t>(paramBytes));
        const core::RingSpan sp = m_slot->constants->Allocate(at + sizeof(shaders::NativeFrame), 16);
        if (!sp.data) {
            why = "the constants ring is full";
            return false;
        }
        uint8_t* bytes = static_cast<uint8_t*>(sp.data);
        if (paramBytes) std::memcpy(bytes, run.params.data(), paramBytes);
        if (at > paramBytes) std::memset(bytes + paramBytes, 0, at - paramBytes);

        shaders::NativeFrame f = {};
        const uint32_t w = m_report.width, h = m_report.height;
        if (m_sceneHasCur) {
            const cap::NativeFrameRecord& cur  = m_sceneCur;
            const cap::NativeFrameRecord& prev = m_sceneHasPrev ? m_scenePrev : m_sceneCur;
            WorldRows(cur, w, h, f.view, f.projection, f.viewProjection, f.inverseViewProjection, f.viewport, f.depthRange, f.camera);
            WorldRows(prev, w, h, f.prevView, f.prevProjection, f.prevViewProjection, f.prevInverseViewProjection, f.prevViewport, f.prevDepthRange,
                      f.prevCamera);
            f.time = { static_cast<float>(cur.seconds), cur.deltaSeconds, 0.0f, 0.0f };
            uint64_t bits = 0;
            std::memcpy(&bits, &cur.seconds, sizeof bits);
            f.clock = { static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32), m_nativeFrame, cur.clientFrame };
        } else {
            f.clock = { 0, 0, m_nativeFrame, 0 };
        }
        f.window = { static_cast<float>(w), static_cast<float>(h), w ? 1.0f / static_cast<float>(w) : 0.0f, h ? 1.0f / static_cast<float>(h) : 0.0f };
        uint32_t flags = 0;
        if (m_sceneHasCur && m_sceneCurFrame == m_nativeFrame) flags |= RENDER_NATIVE_FRAME_WORLD;
        if (m_sceneHasPrev) flags |= RENDER_NATIVE_FRAME_PREV_WORLD;
        f.slots = { RENDER_NATIVE_NO_SLOT, RENDER_NATIVE_NO_SLOT, RENDER_NATIVE_NO_SLOT, RENDER_NATIVE_NO_SLOT };
        const uint32_t point  = m_nativeSamplers[cap::kNativeSamplerPointClamp];
        const uint32_t linear = m_nativeSamplers[cap::kNativeSamplerLinearClamp];
        const NativeImage& linearNow = m_linearDepths[m_linearIndex];
        if ((run.record.flags & cap::kNativePassLinearDepth) && m_linearFrame == m_nativeFrame && linearNow.image.handle && m_hizBuffer.handle) {
            flags |= RENDER_NATIVE_FRAME_LINEAR_DEPTH;
            f.slots.x    = Slot(linearNow.slot, point);
            f.hiz        = { m_hizLevels, m_hizW0, m_hizH0, m_hizTexels };
            f.hizAddress = { static_cast<uint32_t>(m_hizBuffer.address), static_cast<uint32_t>(m_hizBuffer.address >> 32), 0, 0 };
        }
        if (run.record.flags & cap::kNativePassHistory) {
            const uint32_t k = m_nativeFrame & 1u ? 0u : 1u;
            if (m_historyFrame && m_linearDepths[k].image.handle && m_prevColour[k].image.handle && m_historyFrames[k] == m_nativeFrame - 1 &&
                m_linearFrames[k] == m_nativeFrame - 1) {
                flags |= RENDER_NATIVE_FRAME_HISTORY;
                f.slots.z = Slot(m_linearDepths[k].slot, point);
                f.slots.w = Slot(m_prevColour[k].slot, linear);
            }
        }
        // Semantic 8-bit stencil snapshot in slots.y.
        if ((run.record.flags & cap::kNativePassReadsStencil) && DepthHasStencil() && m_sceneStencilCopySlot != core::kNoSlot &&
            !m_sceneDepthStale) {
            flags |= RENDER_NATIVE_FRAME_STENCIL;
            f.slots.y = Slot(m_sceneStencilCopySlot, point);
        }
        // Rows 45..59 environment block.
        if (m_envHasCur) {
            auto f4 = [](const float (&v)[4]) -> shaders::float4 { return { v[0], v[1], v[2], v[3] }; };
            flags |= RENDER_NATIVE_FRAME_ENV;
            if (m_hasVisualSunDir && !(m_envCur.flags & cap::kNativeEnvHasOverrideSun)) {
                f.sunDir = { m_visualSunDir[0], m_visualSunDir[1], m_visualSunDir[2], m_visualSunDir[2] };
            } else {
                f.sunDir = f4(m_envCur.sunDir);
            }
            f.moonDir      = f4(m_envCur.moonDir);
            f.sunColor     = f4(m_envCur.sunColor);
            f.directColor  = f4(m_envCur.directColor);
            f.ambientColor = f4(m_envCur.ambientColor);
            f.skyTop       = f4(m_envCur.skyTop);
            f.skyMiddle    = f4(m_envCur.skyMiddle);
            f.skyBand1     = f4(m_envCur.skyBand1);
            f.skyBand2     = f4(m_envCur.skyBand2);
            f.skySmog      = f4(m_envCur.skySmog);
            f.skyFog       = f4(m_envCur.skyFog);
            f.fogColor     = f4(m_envCur.fogColor);
            f.fogParams    = f4(m_envCur.fogParams);
            f.weather      = f4(m_envCur.weather);
            f.skybox       = { m_envCur.skybox[0], m_envCur.skybox[1], m_envCur.skybox[2], m_envCur.skybox[3] };
        }
        // Row 60 shared per-frame point lights SSBO (uploaded once per command buffer).
        if (!m_frameLightsCpu.empty() &&
            (m_frameLightsAddr == 0 || m_frameLightsSlot != m_slot || m_frameLightsBegun != m_slot->begun)) {
            const size_t         lBytes = m_frameLightsCpu.size() * sizeof(cap::NativePointLight);
            const core::RingSpan lsp    = m_slot->constants->Allocate(lBytes, 16);
            if (lsp.data) {
                std::memcpy(lsp.data, m_frameLightsCpu.data(), lBytes);
                m_frameLightsAddr  = lsp.address;
                m_frameLightsCount = static_cast<uint32_t>(m_frameLightsCpu.size());
                m_frameLightsSlot  = m_slot;
                m_frameLightsBegun = m_slot->begun;
            }
        }
        if (m_frameLightsAddr != 0 && m_frameLightsCount > 0) {
            flags |= RENDER_NATIVE_FRAME_LIGHTS;
            f.lights = { static_cast<uint32_t>(m_frameLightsAddr), static_cast<uint32_t>(m_frameLightsAddr >> 32), m_frameLightsCount,
                         static_cast<uint32_t>(sizeof(cap::NativePointLight)) };
        } else {
            f.lights = { 0u, 0u, 0u, static_cast<uint32_t>(sizeof(cap::NativePointLight)) };
        }
        f.state = { flags, m_worldsBegun, 0, 0 };
        std::memcpy(bytes + at, &f, sizeof f);
        push.params = sp.address;
        return true;
    }

    void ReplayExecutor::NativeScenePrepare(const NativeRun& run, std::string& remark) {
        if (run.record.flags & cap::kNativePassHistory) {
            if (!m_historyWanted) {
                std::string note = std::format("native pass {} asks for the frame before: its linear depth and colour are kept at each world's end "
                                               "from now on, while a pass asks for them ({} frames after the last)",
                                               run.name, kNativeHistoryFrames);
                m_report.nativePassNotes.push_back(note);
                m_nativeNotes.push_back(std::move(note));
            }
            m_historyWanted = m_nativeFrame;
        }
        if (run.record.flags & cap::kNativePassLinearDepth) {
            std::string why;
            if (!EnsureNativeLinearDepth(why) && remark.empty()) remark = "its linear depth could not be made (" + why + "): it reads none";
        }
        if (run.record.flags & cap::kNativePassReadsStencil) {
            if (!DepthHasStencil()) {
                if (remark.empty()) remark = "this GPU depth format has no stencil aspect: it reads no stencil";
            } else if (!EnsureSceneDepthSnapshot() || m_sceneStencilCopySlot == core::kNoSlot) {
                if (remark.empty()) remark = "its stencil snapshot could not be made: it reads no stencil";
            }
        }
    }

    bool ReplayExecutor::EnsureNativeLinearDepth(std::string& why) {
        if (m_linearFrame == m_nativeFrame && m_linearDepths[m_linearIndex].image.handle) return true;
        if (!m_sceneHasCur) {
            why = "no world frame block (kChunkNativeFrame) before it";
            return false;
        }
        if (m_nativeSamplers[cap::kNativeSamplerPointClamp] == core::kNoSlot) {
            why = "no sampler made yet (no pass ran)";
            return false;
        }
        if (!m_depthSampleView || !m_hasBackbuffer) {
            why = "this GPU cannot sample the depth format";
            return false;
        }
        const uint32_t w = m_report.width, h = m_report.height;
        m_linearIndex     = m_nativeFrame & 1u;
        NativeImage& lin  = m_linearDepths[m_linearIndex];
        if (lin.width != w || lin.height != h) {
            RetireNativeImage(lin);
            m_linearFrames[m_linearIndex] = 0;
            if (!MakeNativeImage(lin, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_SFLOAT, w, h, 1, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                 false, "native-linear-depth", why))
                return false;
        }
        const uint32_t w0 = (w + 1) / 2, h0 = (h + 1) / 2;
        if (m_hizW0 != w0 || m_hizH0 != h0 || !m_hizBuffer.handle) {
            if (m_hizBuffer.handle) {
                rhi::Allocator* alloc = m_allocator;
                rhi::Buffer     old   = m_hizBuffer;
                m_frames->Defer([alloc, old]() mutable { alloc->Destroy(old); });
                m_hizBuffer = {};
            }
            uint32_t levels = 1, texels = 0, lw = w0, lh = h0;
            while (((w0 > h0 ? w0 : h0) >> levels) > 0) ++levels;
            for (uint32_t l = 0; l < levels; ++l) {
                texels += lw * lh;
                lw = (std::max)(lw >> 1, 1u);
                lh = (std::max)(lh >> 1, 1u);
            }
            rhi::BufferDesc bd;
            bd.size  = static_cast<uint64_t>(texels) * 8;
            bd.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bd.use   = rhi::MemoryUse::GpuOnly;
            bd.name  = "native-hiz";
            auto buffer = m_allocator->CreateBuffer(bd);
            if (!buffer) {
                why = std::format("its Hi-Z's memory could not be made: {}", buffer.Failure().what);
                return false;
            }
            m_hizBuffer = buffer.Value();
            m_hizW0     = w0;
            m_hizH0     = h0;
            m_hizLevels = levels;
            m_hizTexels = texels;
            std::string note = std::format("native linear depth: {}x{} R32F (two, one a frame) and its Hi-Z {}x{} of {} levels ({} texels, RG32F "
                                           "by address) made",
                                           w, h, w0, h0, levels, texels);
            m_report.nativePassNotes.push_back(note);
            m_nativeNotes.push_back(std::move(note));
        }
        auto pipelineOf = [&](const uint32_t* words, size_t bytes, const char* entry, VkFormat format) {
            static const uint64_t vertexKey = core::Pipelines::CodeKey(kNativeFullscreenVs, sizeof(kNativeFullscreenVs));
            core::GraphicsPipelineDesc desc;
            desc.vertex           = { kNativeFullscreenVs, sizeof(kNativeFullscreenVs), "VsMain" };
            desc.vertex.codeKey   = vertexKey;
            desc.fragment         = { words, bytes, entry };
            desc.fragment.codeKey = core::Pipelines::CodeKey(words, bytes);
            desc.colorCount       = 1;
            desc.colorFormats[0]  = format;
            desc.depthFormat      = VK_FORMAT_UNDEFINED;
            desc.name             = "native-scene";
            return m_pipelines->Get(desc);
        };
        if (!m_linearPipeline) m_linearPipeline = pipelineOf(kNativeLinearDepthPs, sizeof(kNativeLinearDepthPs), "PsLinearDepth", VK_FORMAT_R32_SFLOAT);
        if (!m_hizPipeline) {
            core::ShaderCode code;
            code.words   = kNativeHizCs;
            code.bytes   = sizeof(kNativeHizCs);
            code.entry   = "CsHiz";
            code.codeKey = core::Pipelines::CodeKey(kNativeHizCs, sizeof(kNativeHizCs));
            m_hizPipeline = m_pipelines->GetCompute(code, "native-hiz");
        }
        if (!m_linearPipeline || !m_hizPipeline) {
            why = "its pipelines were refused (Pipelines' line says why)";
            return false;
        }
        const double zMin = m_sceneCur.viewport[4], zMax = m_sceneCur.viewport[5], range = zMax - zMin;
        const double projA = m_sceneCur.projection[14], projB = m_sceneCur.projection[10];
        const float  linearParams[4] = { static_cast<float>(projA * range), static_cast<float>(zMin + projB * range), static_cast<float>(zMax), 0.0f };
        const core::RingSpan sp = m_slot->constants->Allocate(16 + 32ull * m_hizLevels, 16);
        if (!sp.data) {
            why = "the constants ring is full";
            return false;
        }
        std::memcpy(sp.data, linearParams, 16);
        {
            uint32_t sw = w, sh = h, dw = m_hizW0, dh = m_hizH0, src = 0, dst = 0;
            for (uint32_t l = 0; l < m_hizLevels; ++l) {
                const uint32_t level[8] = { sw, sh, dw, dh, src, dst, l == 0 ? 1u : 0u, 0u };
                std::memcpy(static_cast<uint8_t*>(sp.data) + 16 + 32 * l, level, 32);
                if (l) src += sw * sh;
                dst += dw * dh;
                sw = dw;
                sh = dh;
                dw = (std::max)(dw >> 1, 1u);
                dh = (std::max)(dh >> 1, 1u);
            }
        }

        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;
        int32_t stamp = NativeStampBegin(cmd, "wxl-host/(linear depth)");

        auto draw = [&](VkPipeline pipeline, VkImageView view, uint32_t tw, uint32_t th, const shaders::NativePush& push) {
            VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color.imageView                 = view;
            color.imageLayout               = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp                    = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
            const VkRect2D  area            = { { 0, 0 }, { tw, th } };
            VkRenderingInfo info            = { VK_STRUCTURE_TYPE_RENDERING_INFO };
            info.renderArea                 = area;
            info.layerCount                 = 1;
            info.colorAttachmentCount       = 1;
            info.pColorAttachments          = &color;
            vk.vkCmdBeginRendering(cmd, &info);
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            m_bindless->Bind(cmd);
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            const VkViewport viewport = { 0.0f, 0.0f, static_cast<float>(tw), static_cast<float>(th), 0.0f, 1.0f };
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
        };
        shaders::NativePush push = {};
        push.scene               = RENDER_NATIVE_NO_SLOT;
        for (uint32_t& input : push.inputs) input = RENDER_NATIVE_NO_SLOT;
        push.frame = m_nativeFrame;

        TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);
        NativeImageLayout(lin, 0, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        push.params     = sp.address;
        push.paramBytes = 16;
        push.depth      = Slot(m_depthSampleSlot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
        push.targetSize = { static_cast<float>(w), static_cast<float>(h) };
        draw(m_linearPipeline, lin.view, w, h, push);
        TransitionTexture(m_depthBuffer.handle, DepthAspectMask(), m_depthLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1, 1);
        NativeImageLayout(lin, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        NativeStampEnd(cmd, stamp);
        stamp = NativeStampBegin(cmd, "wxl-host/(hi-z)");

        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hizPipeline);
        m_bindless->Bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
        push.depth      = RENDER_NATIVE_NO_SLOT;
        push.inputs[0]  = Slot(lin.slot, m_nativeSamplers[cap::kNativeSamplerPointClamp]);
        push.buffers[0] = m_hizBuffer.address;
        push.paramBytes = 32;
        uint32_t dw = m_hizW0, dh = m_hizH0;
        for (uint32_t l = 0; l < m_hizLevels; ++l) {
            push.params  = sp.address + 16 + 32ull * l;
            push.groupsX = (dw + 7) / 8;
            push.groupsY = (dh + 7) / 8;
            push.groupsZ = 1;
            vk.vkCmdPushConstants(cmd, m_bindless->PipelineLayout(), core::kPushStages, 0, sizeof(push), &push);
            vk.vkCmdDispatch(cmd, push.groupsX, push.groupsY, 1);
            VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            mb.srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask    = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            mb.dstAccessMask    = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            VkDependencyInfo dep   = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers    = &mb;
            vk.vkCmdPipelineBarrier2(cmd, &dep);
            dw = (std::max)(dw >> 1, 1u);
            dh = (std::max)(dh >> 1, 1u);
        }
        NativeStampEnd(cmd, stamp);
        m_bound                       = {};
        m_linearFrame                 = m_nativeFrame;
        m_linearFrames[m_linearIndex] = m_nativeFrame;
        return true;
    }

    void ReplayExecutor::NativeTakeHistory() {
        EndRendering();
        std::string why;
        if (!EnsureNativeLinearDepth(why)) {
            NativeSay("(history)", why, std::format("native history not taken: {} (said once)", why));
            return;
        }
        const uint32_t w = m_report.width, h = m_report.height, k = m_nativeFrame & 1u;
        NativeImage&   col = m_prevColour[k];
        if (col.width != w || col.height != h) {
            RetireNativeImage(col);
            if (!MakeNativeImage(col, VK_IMAGE_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, w, h, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 false, "native-prev-colour", why)) {
                NativeSay("(history)", why, std::format("native history not taken: {} (said once)", why));
                return;
            }
        }
        const auto&     vk  = m_device->Vk();
        VkCommandBuffer cmd = m_slot->commands;
        m_gapBits |= kGapPass;
        const int32_t stamp = NativeStampBegin(cmd, "wxl-host/(history)");
        VkImageCopy region    = {};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.extent         = { w, h, 1 };
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);
        NativeImageLayout(col, 0, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vk.vkCmdCopyImage(cmd, ActiveBackbuffer().handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, col.image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        NativeImageLayout(col, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TransitionTexture(ActiveBackbuffer().handle, VK_IMAGE_ASPECT_COLOR_BIT, ActiveBackbufferLayout(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 1, 1);
        NativeStampEnd(cmd, stamp);
        m_bound            = {};
        m_historyFrame     = m_nativeFrame;
        m_historyFrames[k] = m_nativeFrame;
    }

    void ReplayExecutor::ShutdownNativeScene() {
        if (m_hizBuffer.handle) m_allocator->Destroy(m_hizBuffer);
        m_hizBuffer = {};
        m_hizW0 = m_hizH0 = m_hizLevels = m_hizTexels = 0;
        for (uint32_t k = 0; k < 2; ++k) {
            DestroyNativeImageNow(m_linearDepths[k]);
            DestroyNativeImageNow(m_prevColour[k]);
            m_linearFrames[k] = m_historyFrames[k] = 0;
        }
        for (auto& [key, file] : m_nativeFiles) DestroyNativeImageNow(file->image);
        m_nativeFiles.clear();
        m_nativeFileBytes = 0;
        m_linearFrame = m_historyFrame = m_historyWanted = 0;
    }

} // namespace wxl::vulkan::render::replay
