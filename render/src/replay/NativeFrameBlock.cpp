// The frame block a native pass reads after its parameters: the world's matrices and viewport (this frame's and the
// one before), the clock, the scene's image slots, the environment and the lights.

#include "replay/ReplayExecutor.hpp"
#include "replay/NativeSlot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>

namespace wxl::vulkan::render::replay {

    using namespace detail;

    namespace {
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

} // namespace wxl::vulkan::render::replay
