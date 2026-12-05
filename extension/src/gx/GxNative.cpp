// See GxNative.hpp.

#include "gx/GxNative.hpp"
#include "api/GxNative.hpp"
#include "api/GxNativeApi.h"
#include "gx/GxCapture.hpp"
#include "gx/GxDeviceVk.hpp"
#include "gx/native/GxNativeInternal.hpp"

#include "wxl/host/capture/NativePass.hpp"

#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
#include <string>

namespace cap = wxl::host::capture;
namespace gxc = wxl::vulkan::extension::gx::capture;
namespace vk  = wxl::vulkan::extension::gx::vkdevice;

// The public header and the stream's format say the same.
static_assert(WXL_GXNATIVE_MAX_PARAM_BYTES == cap::kNativePassMaxParamBytes);
static_assert(WXL_GXNATIVE_MAX_INPUTS == cap::kNativePassMaxInputs);
static_assert(WXL_GXNATIVE_MAX_NAME_BYTES == cap::kNativePassMaxNameBytes);
static_assert(WXL_GXNATIVE_READS_SCENE == cap::kNativePassReadsScene && WXL_GXNATIVE_READS_DEPTH == cap::kNativePassReadsDepth &&
              WXL_GXNATIVE_BLEND == cap::kNativePassBlend);
static_assert(WXL_GXNATIVE_INPUT_GX_TEXTURE == cap::kNativeInputGxTexture && WXL_GXNATIVE_INPUT_FILE == cap::kNativeInputFile &&
              WXL_GXNATIVE_INPUT_VOLUME == cap::kNativeInputVolume);
static_assert(WXL_GXNATIVE_COMPUTE == cap::kNativePassCompute && WXL_GXNATIVE_SAMPLER_STORAGE == cap::kNativeSamplerStorage);
static_assert(WXL_GXNATIVE_READS_LINEAR_DEPTH == cap::kNativePassLinearDepth && WXL_GXNATIVE_READS_HISTORY == cap::kNativePassHistory &&
              WXL_GXNATIVE_READS_STENCIL == cap::kNativePassReadsStencil && WXL_GXNATIVE_READS_LIGHTS == cap::kNativePassReadsLights &&
              WXL_GXNATIVE_INPUT_SHARED_VOLUME == cap::kNativeInputSharedVolume && WXL_GXNATIVE_MAX_STRING_BYTES == cap::kNativeStringMaxBytes);
static_assert(sizeof(WXL_GxNativeLight) == sizeof(cap::NativePointLight) && sizeof(WXL_GxNativeLight) == 48);
static_assert(sizeof(WXL_GxNativeScene) == 208 && offsetof(WXL_GxNativeScene, seconds) == 16 && offsetof(WXL_GxNativeScene, width) == 200);
static_assert(WXL_GXNATIVE_VOLUME_RGBA16F == cap::kNativeVolumeRgba16f && WXL_GXNATIVE_VOLUME_RG16F == cap::kNativeVolumeRg16f &&
              WXL_GXNATIVE_VOLUME_R32F == cap::kNativeVolumeR32f && WXL_GXNATIVE_VOLUME_RGBA8 == cap::kNativeVolumeRgba8);
static_assert(WXL_GXNATIVE_SAMPLER_LINEAR_CLAMP == cap::kNativeSamplerLinearClamp && WXL_GXNATIVE_SAMPLER_POINT_CLAMP == cap::kNativeSamplerPointClamp &&
              WXL_GXNATIVE_SAMPLER_LINEAR_WRAP == cap::kNativeSamplerLinearWrap && WXL_GXNATIVE_SAMPLER_POINT_WRAP == cap::kNativeSamplerPointWrap);

namespace wxl::vulkan::extension::gx::native::detail
{
    State& S()
    {
        static auto* s = new State();  // left to the process' exit, as the device's backend
        return *s;
    }

    bool OnRenderThread() { return GetCurrentThreadId() == S().mainThread; }

    uint32_t __cdecl Available()
    {
        const State& s = S();
        return s.vulkanBackend && OnRenderThread() && vk::Native().active && gxc::LiveMirrorActive() ? 1u : 0u;
    }
} // namespace wxl::vulkan::extension::gx::native::detail

namespace
{
    using wxl::vulkan::extension::gx::native::detail::Available;
    using wxl::vulkan::extension::gx::native::detail::OnRenderThread;
    using wxl::vulkan::extension::gx::native::detail::S;
    using wxl::vulkan::extension::gx::native::detail::State;

    /// The smallest WXL_GxNativePass of version 1 (up to `target`).
    constexpr uint32_t kPassV1Bytes = static_cast<uint32_t>(offsetof(WXL_GxNativePass, target) + sizeof(void*));

    thread_local std::string t_lastError;

    uint32_t Refuse(uint32_t code, std::string why)
    {
        State& s = S();
        ++s.refused;
        if (s.firstRefusal.empty()) s.firstRefusal = why;
        t_lastError = std::move(why);
        return code;
    }

    uint32_t __cdecl Pass(const WXL_GxNativePass* pass)
    {
        State& s = S();
        if (!OnRenderThread()) return Refuse(WXL_GXNATIVE_WRONG_THREAD, "called from another thread than the render thread");
        if (!s.vulkanBackend) return Refuse(WXL_GXNATIVE_UNAVAILABLE, "the client's Direct3D 9 draws the game (Render.VulkanBackend off)");
        const vk::NativeTarget target = vk::Native();
        if (!target.active || !gxc::LiveMirrorActive())
            return Refuse(WXL_GXNATIVE_UNAVAILABLE, "the switch is not running or Render.SwitchNativePasses is off");
        if (!gxc::InFrame()) return Refuse(WXL_GXNATIVE_NOT_IN_FRAME, "outside a frame (between the scene's begin and its present)");
        if (!pass || pass->structSize < kPassV1Bytes) return Refuse(WXL_GXNATIVE_INVALID, "no pass, or structSize smaller than version 1's");
        if (!pass->name) return Refuse(WXL_GXNATIVE_INVALID, "no name");
        const size_t nameLength = strnlen(pass->name, cap::kNativePassMaxNameBytes + 1);
        if (pass->inputCount > cap::kNativePassMaxInputs) return Refuse(WXL_GXNATIVE_INVALID, "more than 8 inputs");
        if (pass->inputCount && !pass->inputs) return Refuse(WXL_GXNATIVE_INVALID, "inputs counted but not given");

        gxc::NativeInputRef inputs[cap::kNativePassMaxInputs];
        for (uint32_t i = 0; i < pass->inputCount; ++i)
        {
            // A file's path or another extension's volume's name, zero-terminated.
            const uint32_t kind = pass->inputs[i].kind;
            if (kind == WXL_GXNATIVE_INPUT_FILE || kind == WXL_GXNATIVE_INPUT_SHARED_VOLUME)
            {
                const char* text = static_cast<const char*>(pass->inputs[i].texture);
                if (!text) return Refuse(WXL_GXNATIVE_INVALID, std::format("input {}: no path or name", i));
                if (kind == WXL_GXNATIVE_INPUT_FILE && pass->inputs[i].reserved != 0)
                    return Refuse(WXL_GXNATIVE_INVALID, std::format("input {}: reserved word not 0", i));
                inputs[i] = { kind, pass->inputs[i].sampler, nullptr, kind == WXL_GXNATIVE_INPUT_SHARED_VOLUME ? pass->inputs[i].reserved : 0u,
                              std::string_view(text, strnlen(text, cap::kNativeStringMaxBytes + 1)) };
                continue;
            }
            // A volume's size is its reserved word; any other input keeps it 0.
            const bool volume = kind == WXL_GXNATIVE_INPUT_VOLUME;
            if (!volume && pass->inputs[i].reserved != 0) return Refuse(WXL_GXNATIVE_INVALID, std::format("input {}: reserved word not 0", i));
            inputs[i] = { kind, pass->inputs[i].sampler, pass->inputs[i].texture, volume ? pass->inputs[i].reserved : 0u };
        }
        const std::string_view name(pass->name, nameLength);
        const char*            why = nullptr;
        if (!gxc::NativePass(target.device, pass->flags, name, pass->params, pass->paramBytes, inputs, pass->inputCount, pass->rect,
                             pass->target, why))
            return Refuse(WXL_GXNATIVE_INVALID, std::format("pass '{}': {}", name.substr(0, cap::kNativePassMaxNameBytes), why ? why : "refused"));

        if (s.framePresented != target.presented)
        {
            s.framePresented = target.presented;
            s.framePasses    = 0;
            ++s.frames;
        }
        ++s.framePasses;
        ++s.written;
        const std::string key(name);
        if (s.byName.contains(key) || s.byName.size() < 16) ++s.byName[key];
        else ++s.byName["(other names)"];
        t_lastError.clear();
        return WXL_GXNATIVE_OK;
    }

    uint32_t __cdecl GetFrame(WXL_GxNativeFrame* out)
    {
        if (!out || out->structSize < sizeof(uint32_t)) return 0;
        WXL_GxNativeFrame f;
        std::memset(&f, 0, sizeof f);
        f.structSize            = (std::min)(out->structSize, static_cast<uint32_t>(sizeof f));
        const vk::NativeTarget t = S().vulkanBackend ? vk::Native() : vk::NativeTarget{};
        f.available             = Available();
        f.inFrame               = f.available && gxc::InFrame() ? 1u : 0u;
        f.width                 = t.width;
        f.height                = t.height;
        f.frame                 = t.presented;
        f.passes                = S().framePresented == t.presented ? S().framePasses : 0u;
        f.abi                   = cap::kNativePassAbi;
        std::memcpy(out, &f, f.structSize);
        return f.available;
    }

    const char* __cdecl LastError() { return t_lastError.c_str(); }

    uint32_t __cdecl GetScene(WXL_GxNativeScene* out)
    {
        if (!out || out->structSize < sizeof(uint32_t)) return 0;
        const State& s = S();
        WXL_GxNativeScene f;
        std::memset(&f, 0, sizeof f);
        f.structSize             = (std::min)(out->structSize, static_cast<uint32_t>(sizeof f));
        const vk::NativeTarget t = s.vulkanBackend ? vk::Native() : vk::NativeTarget{};
        f.world                  = s.hasScene && s.scenePresented == t.presented ? 1u : 0u;
        f.worldsBegun            = s.worldsBegun;
        f.width                  = t.width;
        f.height                 = t.height;
        if (s.hasScene)
        {
            const cap::NativeFrameRecord& r = s.scene;
            f.clientFrame                   = r.clientFrame;
            f.seconds                       = r.seconds;
            f.deltaSeconds                  = r.deltaSeconds;
            f.nearPlane                     = r.projection[10] != 0.0f ? -r.projection[14] / r.projection[10] : 0.0f;
            std::memcpy(f.view, r.view, sizeof f.view);
            std::memcpy(f.projection, r.projection, sizeof f.projection);
            std::memcpy(f.viewport, r.viewport, sizeof f.viewport);
            std::memcpy(f.camera, r.camera, sizeof f.camera);
        }
        std::memcpy(out, &f, f.structSize);
        return f.world;
    }

    uint32_t __cdecl SetSceneLights(const WXL_GxNativeLight* lights, uint32_t count)
    {
        State& s = S();
        if (!OnRenderThread()) return Refuse(WXL_GXNATIVE_WRONG_THREAD, "SetSceneLights called from another thread than the render thread");
        if (!s.vulkanBackend) return Refuse(WXL_GXNATIVE_UNAVAILABLE, "the client's Direct3D 9 draws the game (Render.VulkanBackend off)");
        const vk::NativeTarget target = vk::Native();
        if (!target.active || !gxc::LiveMirrorActive())
            return Refuse(WXL_GXNATIVE_UNAVAILABLE, "the switch is not running or Render.SwitchNativePasses is off");
        if (!gxc::InFrame()) return Refuse(WXL_GXNATIVE_NOT_IN_FRAME, "SetSceneLights called outside a frame");
        if (count > cap::kNativeLightsMaxCount) return Refuse(WXL_GXNATIVE_INVALID, "more than 2048 point lights");
        if (count && !lights) return Refuse(WXL_GXNATIVE_INVALID, "lights counted but not given");
        const char* why = nullptr;
        if (!gxc::NativeLights(lights, count, why))
            return Refuse(WXL_GXNATIVE_INVALID, std::format("SetSceneLights: {}", why ? why : "refused"));
        t_lastError.clear();
        return WXL_GXNATIVE_OK;
    }

    const WXL_GxNativeApi g_table = { sizeof(WXL_GxNativeApi), WXL_GXNATIVE_API_VERSION, &Available, &Pass, &GetFrame, &LastError, &GetScene,
                                      &SetSceneLights };
}

namespace wxl::vulkan::extension::gx::native
{
    bool Publish(bool vulkanBackend)
    {
        State& s        = S();
        s.vulkanBackend = vulkanBackend;
        s.mainThread    = GetCurrentThreadId();
        if (!wxl::Publish<GxNative>(&g_table))
        {
            wxl::Log::Warn("gx native: {} v{} not published (the core refused)", WXL_GXNATIVE_API_NAME, WXL_GXNATIVE_API_VERSION);
            return false;
        }
        wxl::Log::Info("gx native: {} v{} published (Available() {}; pass record abi {}, parameters up to {} bytes, {} inputs)",
                       WXL_GXNATIVE_API_NAME, WXL_GXNATIVE_API_VERSION,
                       vulkanBackend ? "1 while the switch runs with Render.SwitchNativePasses on"
                                     : "0: the client's Direct3D 9 draws the game, the extensions keep their own way",
                       cap::kNativePassAbi, cap::kNativePassMaxParamBytes, cap::kNativePassMaxInputs);
        return true;
    }

    void TestPass(int mode)
    {
        static int  s_mode = 0;
        static bool s_failSaid = false;
        static const char* const kNames[] = {
            "",
            "wxl-host/identity",
            "wxl-host/depth_tint",
            "wxl-host/scene_debug",
            "wxl-host/scene_debug",
            "wxl-host/scene_debug",
        };
        static const char* const kWhat[] = {
            "none",
            "the world tinted red (the scene times 1, 0.55, 0.55)",
            "the world turned blue by its depth (far and sky blue, near as it is)",
            "semantic 8-bit stencil categories overlay",
            "perceptual logarithmic linear depth ramp",
            "sun reticle, skyband palette & environment HUD",
        };
        mode = mode < 0 || mode > 5 ? 0 : mode;
        if (mode != s_mode)
        {
            wxl::Log::Info("gx native: test pass (Render.SwitchNativePassTest): {} ({}) -> {} ({}), after the world, before the interface",
                           s_mode, kWhat[s_mode], mode, kWhat[mode]);
            s_mode     = mode;
            s_failSaid = false;
        }
        if (!mode || !Available()) return;
        // Estimated values: the tint and the density (a test to see, not an effect): identity's red tint;
        // depth_tint's blue, its density 1/400 per near plane (the far world takes the colour, a near wall keeps its own).
        static const float    kIdentity[4]  = { 1.0f, 0.55f, 0.55f, 1.0f };
        static const float    kDepthTint[8] = { 0.15f, 0.35f, 1.0f, 0.85f, 1.0f / 400.0f, 0.0f, 0.0f, 0.0f };
        const uint32_t        kDebugMode[4] = { static_cast<uint32_t>(mode), 0u, 0u, 0u };
        WXL_GxNativePass pass;
        std::memset(&pass, 0, sizeof pass);
        pass.structSize = sizeof pass;
        pass.name       = kNames[mode];
        if (mode == 1)
        {
            pass.flags      = WXL_GXNATIVE_READS_SCENE;
            pass.params     = kIdentity;
            pass.paramBytes = sizeof kIdentity;
        }
        else if (mode == 2)
        {
            pass.flags      = WXL_GXNATIVE_READS_SCENE | WXL_GXNATIVE_READS_DEPTH;
            pass.params     = kDepthTint;
            pass.paramBytes = sizeof kDepthTint;
        }
        else
        {
            uint32_t extraFlags = 0u;
            if (mode == 3) extraFlags = WXL_GXNATIVE_READS_STENCIL;
            else if (mode == 4) extraFlags = WXL_GXNATIVE_READS_LINEAR_DEPTH;
            else if (mode == 5) extraFlags = WXL_GXNATIVE_READS_LIGHTS;
            pass.flags      = WXL_GXNATIVE_READS_SCENE | extraFlags;
            pass.params     = kDebugMode;
            pass.paramBytes = sizeof kDebugMode;
        }
        const uint32_t result = Pass(&pass);
        if (result != WXL_GXNATIVE_OK && !s_failSaid)
        {
            s_failSaid = true;
            wxl::Log::Warn("gx native: test pass {} not written ({}): {}", kNames[mode], result, t_lastError);
        }
    }

    std::string Roll(const char* when)
    {
        State& s = S();
        const gxc::NativePassCounts capture = gxc::TakeNativePassCounts();
        if (!s.written && !s.refused && !s.framesWritten && !s.framesRefused) return {};
        std::string names;
        for (const auto& [name, n] : s.byName) names += std::format("{}{} {}", names.empty() ? "" : ", ", name, n);
        const std::string line = std::format("gx native ({}): {} passes written ({} bytes) in {} frames, {} refused{}; by name: {}", when,
                                             s.written, capture.bytes, s.frames, s.refused,
                                             s.firstRefusal.empty() ? std::string() : " (first: " + s.firstRefusal + ")",
                                             names.empty() ? "-" : names);
        const std::string blocks = std::format("; frame blocks {} written, {} refused{}", s.framesWritten, s.framesRefused,
                                               s.firstFrameRefusal.empty() ? std::string() : " (first: " + s.firstFrameRefusal + ")");
        s.written = s.refused = s.frames = 0;
        s.framesWritten = s.framesRefused = 0;
        s.firstRefusal.clear();
        s.firstFrameRefusal.clear();
        s.byName.clear();
        return line + blocks;
    }
}
