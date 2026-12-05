// The world's frame block (kChunkNativeFrame): read from the client at the world's begin, kept for GetScene and,
// while the passes are available, written into the stream at the world's begin and end.

#include "gx/GxNative.hpp"
#include "gx/GxCapture.hpp"
#include "gx/GxDeviceVk.hpp"
#include "gx/SceneTags.hpp"
#include "gx/capture/ClientLayout.hpp"
#include "gx/native/GxNativeInternal.hpp"

#include "wxl/host/capture/NativePass.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace cap = wxl::host::capture;
namespace gxc = wxl::vulkan::extension::gx::capture;
namespace vk  = wxl::vulkan::extension::gx::vkdevice;

namespace
{
    using wxl::vulkan::extension::gx::native::detail::Available;
    using wxl::vulkan::extension::gx::native::detail::OnRenderThread;
    using wxl::vulkan::extension::gx::native::detail::ReadEnv;
    using wxl::vulkan::extension::gx::native::detail::S;
    using wxl::vulkan::extension::gx::native::detail::State;

    namespace off = wxl::vulkan::extension::gx::capture_internal::off;
    using wxl::vulkan::extension::gx::capture_internal::At;
    using wxl::vulkan::extension::gx::capture_internal::PtrAt;

    /// Wow.exe 12340: g_theGxDevicePtr (CGxDevice*), pWorldFrame (CGWorldFrame*, CGWorldFrame::GetActiveCamera
    /// 0x004F5960), CGWorldFrame::m_viewportNDC (a CRect: minY, minX, maxY, maxX; read at 0x004F8EF5..0x004F904D) and the
    /// world's far depth (0x004F9019: fld dword ptr [0x00ADEEE4], 0.94).
    constexpr uintptr_t kGxDevicePtr     = 0x00C5DF88;
    constexpr uintptr_t kWorldFramePtr   = 0x00B7436C;
    /// CGWorldFrame::m_camera and CGCamera::m_position: OnWorldRender hands World::Render &camera->m_position
    /// (0x004F9092 mov ecx, [esi + 0x7E20]; 0x004F909B add ecx, 8).
    constexpr uint32_t  kWorldFrameCamera = 0x7E20;
    constexpr uint32_t  kCameraPosition   = 0x08;
    constexpr uint32_t  kViewportNdc     = 0x330;
    constexpr uintptr_t kWorldZMax       = 0x00ADEEE4;
    constexpr uint32_t  kXformView       = 10;  // EGxXform GxXform_View (engine FixedPipeline.cpp)

    double Seconds(State& s)
    {
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        if (!s.clockFrequency.QuadPart)
        {
            QueryPerformanceFrequency(&s.clockFrequency);
            s.clockOrigin = now;
        }
        return static_cast<double>(now.QuadPart - s.clockOrigin.QuadPart) / static_cast<double>(s.clockFrequency.QuadPart);
    }

    /// The world's block as CGWorldFrame::OnWorldRender is about to draw it (its begin: the view and projection of
    /// OnWorldUpdate's SetupWorldProjection on the device; the viewport it will set, worked out as it does).
    bool ReadWorld(cap::NativeFrameRecord& r)
    {
        const void* device = *reinterpret_cast<void* const*>(kGxDevicePtr);
        const void* frame  = *reinterpret_cast<void* const*>(kWorldFramePtr);
        if (!device || !frame) return false;
        const void* camera = At<const void*>(frame, kWorldFrameCamera);
        if (!camera) return false;
        r.clientFrame = At<uint32_t>(device, off::kFrameCount);
        const uint8_t* stack = PtrAt(device, off::kXforms + kXformView * off::kMatrixStackStride);
        const uint32_t level = (std::min)(At<uint32_t>(stack, 0), 3u);
        float          rel[16];
        std::memcpy(rel, stack + 8 + level * 64, 64);
        // The device's view is the camera's turn alone: CSimpleCamera::SetGxProjectionAndView 0x00607CB0 builds it with
        // GxuXformCreateLookAtSgCompat from an eye at (0, 0, 0), the world being drawn about the camera. The block's
        // view is the world's own: p_view = (p - eye) * rel, its last row -eye * rel + rel's.
        std::memcpy(r.camera, PtrAt(camera, kCameraPosition), sizeof r.camera);
        std::memcpy(r.view, rel, sizeof rel);
        for (int j = 0; j < 4; ++j)
            r.view[12 + j] = rel[12 + j] - (r.camera[0] * rel[0 * 4 + j] + r.camera[1] * rel[1 * 4 + j] + r.camera[2] * rel[2 * 4 + j]);
        std::memcpy(r.projection, PtrAt(device, off::kProjNative), 64);
        // CGWorldFrame::OnWorldRender 0x004F8FD2..0x004F905A: GxXformViewport (the outer viewport), then the frame's
        // m_viewportNDC within it, flipped when a render target is bound, its far depth 0x00ADEEE4.
        float outer[6];
        std::memcpy(outer, PtrAt(device, off::kViewport), sizeof outer);
        const float minY = At<float>(frame, kViewportNdc), minX = At<float>(frame, kViewportNdc + 4);
        const float maxY = At<float>(frame, kViewportNdc + 8), maxX = At<float>(frame, kViewportNdc + 12);
        const bool  target = At<const void*>(device, off::kTextureTarget) != nullptr;
        const float width = outer[1] - outer[0], height = outer[3] - outer[2];
        const float top = target ? 1.0f - minY : maxY, bottom = target ? 1.0f - maxY : minY;
        r.viewport[0] = width * minX + outer[0];
        r.viewport[1] = maxX * width + outer[0];
        r.viewport[2] = height * bottom + outer[2];
        r.viewport[3] = top * height + outer[2];
        r.viewport[4] = outer[4];
        r.viewport[5] = *reinterpret_cast<const float*>(kWorldZMax);
        r.flags = cap::kNativeFrameWorld;
        return true;
    }

    void WriteFrame(State& s, const cap::NativeFrameRecord& r)
    {
        if (!Available()) return;
        const char* why = nullptr;
        if (gxc::NativeFrame(&r, sizeof r, why)) ++s.framesWritten;
        else
        {
            ++s.framesRefused;
            if (s.firstFrameRefusal.empty()) s.firstFrameRefusal = why ? why : "refused";
        }
    }
}

namespace wxl::vulkan::extension::gx::native
{
    void WorldBegin()
    {
        State& s = S();
        if (!OnRenderThread()) return;
        wxl::vulkan::extension::gx::scenetags::WorldBegin();
        cap::NativeFrameRecord r = {};
        r.abi                    = cap::kNativeFrameAbi;
        r.event                  = cap::kNativeFrameWorldBegin;
        r.seconds                = Seconds(s);
        r.deltaSeconds           = s.lastBegin >= 0.0 ? static_cast<float>(r.seconds - s.lastBegin) : 0.0f;
        s.lastBegin              = r.seconds;
        if (!ReadWorld(r)) return;
        if (const char* invalid = cap::NativeFrameInvalid(r))
        {
            ++s.framesRefused;
            if (s.firstFrameRefusal.empty()) s.firstFrameRefusal = invalid;
            return;
        }
        s.scene          = r;
        s.hasScene       = true;
        s.scenePresented = s.vulkanBackend ? vk::Native().presented : 0u;
        ++s.worldsBegun;
        if (!s.sceneSaid)
        {
            s.sceneSaid = true;
            wxl::Log::Info("gx native: frame block: first world: viewport x {:.4f}..{:.4f} y {:.4f}..{:.4f}, depth range {:.4f}..{:.4f} "
                           "(0x00ADEEE4), projA {:.4f} projB {:.6f}, eye ({:.1f}, {:.1f}, {:.1f}); written into the stream at each world's begin "
                           "and end{}",
                           r.viewport[0], r.viewport[1], r.viewport[2], r.viewport[3], r.viewport[4], r.viewport[5], r.projection[14], r.projection[10],
                           r.camera[0], r.camera[1], r.camera[2], Available() ? "" : " (not now: Available() 0)");
        }
        WriteFrame(s, r);
        if (Available())
        {
            cap::NativeEnvRecord env = {};
            ReadEnv(env);
            const char* envWhy = nullptr;
            gxc::NativeEnv(&env, sizeof env, envWhy);
        }
    }

    void WorldEnd()
    {
        State& s = S();
        if (!OnRenderThread()) return;
        wxl::vulkan::extension::gx::scenetags::WorldEnd();
        if (!s.hasScene) return;
        cap::NativeFrameRecord r = s.scene;
        r.event                  = cap::kNativeFrameWorldEnd;
        WriteFrame(s, r);
    }
}
