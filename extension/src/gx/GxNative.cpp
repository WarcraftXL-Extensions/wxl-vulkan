// See GxNative.hpp.

#include "gx/GxNative.hpp"
#include "api/GxNative.hpp"
#include "api/GxNativeApi.h"
#include "gx/GxCapture.hpp"
#include "gx/GxDeviceVk.hpp"
#include "gx/SceneTags.hpp"
#include "gx/capture/ClientLayout.hpp"

#include "wxl/host/capture/NativePass.hpp"

#include <wxl/abi/Light.h>
#include <wxl/wxl.hpp>

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <vector>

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

namespace
{
    /// The smallest WXL_GxNativePass of version 1 (up to `target`).
    constexpr uint32_t kPassV1Bytes = static_cast<uint32_t>(offsetof(WXL_GxNativePass, target) + sizeof(void*));

    struct State
    {
        bool     vulkanBackend = false;
        uint32_t mainThread    = 0;
        /// The passes written in the frame under way: counted again when the frames presented move on.
        uint32_t framePresented = UINT32_MAX, framePasses = 0;
        // The periodic line.
        uint32_t                        written = 0, refused = 0, frames = 0;
        uint64_t                        bytes = 0;
        std::string                     firstRefusal;
        std::map<std::string, uint32_t> byName;  ///< 16 names at most, the others under "other"
        // The world's frame block (the last world's), the clock's origin, the worlds begun, the blocks written.
        cap::NativeFrameRecord scene = {};
        bool                   hasScene = false;
        uint32_t               scenePresented = UINT32_MAX;  ///< vk::Native().presented at its begin
        uint32_t               worldsBegun = 0, framesWritten = 0, framesRefused = 0;
        LARGE_INTEGER          clockOrigin = {}, clockFrequency = {};
        double                 lastBegin = -1.0;
        std::string            firstFrameRefusal;
        bool                   sceneSaid = false;
    };

    State& S()
    {
        static auto* s = new State();  // left to the process' exit, as the device's backend
        return *s;
    }

    thread_local std::string t_lastError;

    uint32_t Refuse(uint32_t code, std::string why)
    {
        State& s = S();
        ++s.refused;
        if (s.firstRefusal.empty()) s.firstRefusal = why;
        t_lastError = std::move(why);
        return code;
    }

    bool OnRenderThread() { return GetCurrentThreadId() == S().mainThread; }

    uint32_t __cdecl Available()
    {
        const State& s = S();
        return s.vulkanBackend && OnRenderThread() && vk::Native().active && gxc::LiveMirrorActive() ? 1u : 0u;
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

    // Wow.exe 12340 DayNight::g_dnInfo (0x00D38B00, verified against wxl-modern-adt Types.gen.hpp).
    constexpr uintptr_t kDnInfo                 = 0x00D38B00;
    constexpr uint32_t  kDnDayProgression       = 0x004;
    constexpr uint32_t  kDnFarClip              = 0x040;
    constexpr uint32_t  kDnWeatherIntensity     = 0x04C;
    constexpr uint32_t  kDnStormBlend           = 0x088;
    constexpr uint32_t  kDnFogColor             = 0x08C; // CImVector (BGRA)
    constexpr uint32_t  kDnFogStart             = 0x090;
    constexpr uint32_t  kDnFogEnd               = 0x094;
    constexpr uint32_t  kDnFogDensity           = 0x098;
    constexpr uint32_t  kDnInteriorFogBlend     = 0x09C;
    constexpr uint32_t  kDnBandsAmbient         = 0x0D4; // CurrentLight::m_ambient
    constexpr uint32_t  kDnBandsDiffuse         = 0x0D8; // CurrentLight::m_diffuse
    constexpr uint32_t  kDnBandsShadowOpacity   = 0x0DC; // CurrentLight::m_shadowOpacity
    constexpr uint32_t  kDnBandsSkyColors       = 0x0E0; // CurrentLight::m_skyColors[6] (4 bytes each)
    constexpr uint32_t  kDnBandsSunColor        = 0x0F8; // CurrentLight::m_sunCloudColors[0]
    constexpr uint32_t  kDnBandsGlow            = 0x12C; // CurrentLight::m_glow (0xD4 + 0x58)
    constexpr uint32_t  kDnBandsCloudDensity    = 0x134; // CurrentLight::m_cloudDensity (0xD4 + 0x60)
    constexpr uint32_t  kDnLight0Dir            = 0x170; // DNLightState::m_dir (float[3])
    constexpr uint32_t  kDnLight1Dir            = 0x19C; // DNLightState::m_dir (float[3])
    constexpr uint32_t  kDnShowSky              = 0x1CC; // uint32_t
    constexpr uint32_t  kDnSunMoonPath          = 0x1D8; // float

    float FiniteOr(float v, float fallback = 0.0f)
    {
        return std::isfinite(v) ? v : fallback;
    }

    float SrgbToLinear(float c)
    {
        c = std::clamp(FiniteOr(c, 0.0f), 0.0f, 1.0f);
        return c <= 0.04045f ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    void FillLinearRgb(float (&dst)[4], float r, float g, float b, float w)
    {
        dst[0] = SrgbToLinear(r);
        dst[1] = SrgbToLinear(g);
        dst[2] = SrgbToLinear(b);
        dst[3] = FiniteOr(w, 0.0f);
    }

    void FillLinearBgra(float (&dst)[4], uint32_t bgra, float w)
    {
        const float b = static_cast<float>(bgra & 0xFFu) / 255.0f;
        const float g = static_cast<float>((bgra >> 8) & 0xFFu) / 255.0f;
        const float r = static_cast<float>((bgra >> 16) & 0xFFu) / 255.0f;
        FillLinearRgb(dst, r, g, b, w);
    }

    bool Normalize3(float x, float y, float z, float (&out)[3])
    {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
        const float len2 = x * x + y * y + z * z;
        if (!(len2 > 1.0e-8f)) return false;
        const float inv = 1.0f / std::sqrt(len2);
        out[0]          = x * inv;
        out[1]          = y * inv;
        out[2]          = z * inv;
        return true;
    }

    void ReadEnv(cap::NativeEnvRecord& env)
    {
        env     = {};
        env.abi = cap::kNativeEnvAbi;

        const auto* dn = reinterpret_cast<const uint8_t*>(kDnInfo);
        const auto  dnFloat = [dn](uint32_t offBytes, float fb = 0.0f) {
            float v = fb;
            std::memcpy(&v, dn + offBytes, sizeof v);
            return FiniteOr(v, fb);
        };
        const auto dnU32 = [dn](uint32_t offBytes) {
            uint32_t v = 0;
            std::memcpy(&v, dn + offBytes, sizeof v);
            return v;
        };

        // Query wxl.light service (if loaded) for retail LightData / LightParams / LightSkybox state.
        WXL_LightState ls       = {};
        bool           hasLight = false;
        if (const WXL_Api* coreApi = wxl::Api())
        {
            const auto* lightApi = static_cast<const WXL_LightApi*>(coreApi->GetInterface(WXL_LIGHT_API_NAME, WXL_LIGHT_API_VERSION));
            if (lightApi && lightApi->Current && lightApi->Current(&ls) != 0 && ls.valid != 0)
            {
                hasLight = true;
            }
        }

        uint32_t flags = cap::kNativeEnvValid;
        if (hasLight) flags |= cap::kNativeEnvFromRetailLight;

        // Sun direction priority:
        //   1. wxl.light overrideSunPosition (if non-zero)
        //   2. wxl.light (sunPolar, sunAzimuth) spherical angles (if non-zero)
        //   3. Fallback: normalized -DNInfo::m_light0.m_dir (negated: points towards the sun)
        float sun[3] = { 0.0f, 0.0f, 1.0f };
        bool  hasSun = false;
        if (hasLight && Normalize3(ls.overrideSunPosition[0], ls.overrideSunPosition[1], ls.overrideSunPosition[2], sun))
        {
            hasSun = true;
            flags |= cap::kNativeEnvHasOverrideSun;
        }
        else if (hasLight && std::isfinite(ls.sunPolar) && std::isfinite(ls.sunAzimuth) &&
                 (std::fabs(ls.sunPolar) > 1.0e-5f || std::fabs(ls.sunAzimuth) > 1.0e-5f))
        {
            constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
            const bool      inDegrees = (std::fabs(ls.sunPolar) > 6.3f || std::fabs(ls.sunAzimuth) > 6.3f);
            const float     polar     = inDegrees ? ls.sunPolar * kDegToRad : ls.sunPolar;
            const float     azimuth   = inDegrees ? ls.sunAzimuth * kDegToRad : ls.sunAzimuth;
            const float     sp        = std::sin(polar);
            if (Normalize3(sp * std::cos(azimuth), sp * std::sin(azimuth), std::cos(polar), sun))
            {
                hasSun = true;
                flags |= cap::kNativeEnvHasOverrideSun;
            }
        }
        if (!hasSun)
        {
            float d0[3] = {};
            std::memcpy(d0, dn + kDnLight0Dir, sizeof d0);
            if (!Normalize3(-d0[0], -d0[1], -d0[2], sun))
            {
                sun[0] = 0.0f;
                sun[1] = 0.0f;
                sun[2] = 1.0f;
            }
        }
        env.sunDir[0] = sun[0];
        env.sunDir[1] = sun[1];
        env.sunDir[2] = sun[2];
        env.sunDir[3] = sun[2]; // elevation

        // Moon / secondary light direction (-DNInfo::m_light1.m_dir).
        float d1[3]   = {};
        float moon[3] = { -sun[0], -sun[1], -sun[2] };
        std::memcpy(d1, dn + kDnLight1Dir, sizeof d1);
        Normalize3(-d1[0], -d1[1], -d1[2], moon);
        env.moonDir[0] = moon[0];
        env.moonDir[1] = moon[1];
        env.moonDir[2] = moon[2];
        env.moonDir[3] = dnFloat(kDnSunMoonPath, 0.0f);

        const float interiorFogBlend = dnFloat(kDnInteriorFogBlend, 0.0f);
        const float farClip          = dnFloat(kDnFarClip, 1000.0f);
        const float weatherIntensity = dnFloat(kDnWeatherIntensity, 0.0f);
        const float stormBlend       = dnFloat(kDnStormBlend, 0.0f);
        const uint32_t showSky       = dnU32(kDnShowSky);
        const float dayProgression   = dnFloat(kDnDayProgression, 0.0f);

        if (interiorFogBlend > 0.5f || showSky == 0u) flags |= cap::kNativeEnvIndoor;

        if (hasLight)
        {
            FillLinearRgb(env.sunColor, ls.sunColor.r, ls.sunColor.g, ls.sunColor.b, FiniteOr(ls.glow, 0.0f));
            FillLinearRgb(env.directColor, ls.direct.r, ls.direct.g, ls.direct.b, FiniteOr(ls.shadowOpacity, 0.0f));
            FillLinearRgb(env.ambientColor, ls.ambient.r, ls.ambient.g, ls.ambient.b, FiniteOr(ls.cloudDensity, 0.0f));
            FillLinearRgb(env.skyTop, ls.skyTop.r, ls.skyTop.g, ls.skyTop.b, 0.0f);
            FillLinearRgb(env.skyMiddle, ls.skyMiddle.r, ls.skyMiddle.g, ls.skyMiddle.b, 0.0f);
            FillLinearRgb(env.skyBand1, ls.skyBand1.r, ls.skyBand1.g, ls.skyBand1.b, 0.0f);
            FillLinearRgb(env.skyBand2, ls.skyBand2.r, ls.skyBand2.g, ls.skyBand2.b, 0.0f);
            FillLinearRgb(env.skySmog, ls.skySmog.r, ls.skySmog.g, ls.skySmog.b, 0.0f);
            FillLinearRgb(env.skyFog, ls.skyFog.r, ls.skyFog.g, ls.skyFog.b, 0.0f);
            FillLinearRgb(env.fogColor, ls.skyFog.r, ls.skyFog.g, ls.skyFog.b, interiorFogBlend);
            const float fogEnd   = FiniteOr(ls.fogEnd, dnFloat(kDnFogEnd, farClip));
            const float fogStart = FiniteOr(ls.fogScaler, 0.0f) * fogEnd;
            env.fogParams[0]     = FiniteOr(fogStart, dnFloat(kDnFogStart, 0.0f));
            env.fogParams[1]     = fogEnd;
            env.fogParams[2]     = FiniteOr(ls.fogDensity, dnFloat(kDnFogDensity, 0.0f));
            env.fogParams[3]     = farClip;
            env.skybox[0]        = ls.skyboxFdid;
            env.skybox[1]        = ls.celestialSkyboxFdid;
            env.skybox[2]        = ls.skyboxFlags;
        }
        else
        {
            const float shadowAlpha = static_cast<float>((dnU32(kDnBandsShadowOpacity) >> 24) & 0xFFu) / 255.0f;
            FillLinearBgra(env.sunColor, dnU32(kDnBandsSunColor), dnFloat(kDnBandsGlow, 0.0f));
            FillLinearBgra(env.directColor, dnU32(kDnBandsDiffuse), shadowAlpha);
            FillLinearBgra(env.ambientColor, dnU32(kDnBandsAmbient), dnFloat(kDnBandsCloudDensity, 0.0f));
            FillLinearBgra(env.skyTop, dnU32(kDnBandsSkyColors + 0u), 0.0f);
            FillLinearBgra(env.skyMiddle, dnU32(kDnBandsSkyColors + 4u), 0.0f);
            FillLinearBgra(env.skyBand1, dnU32(kDnBandsSkyColors + 8u), 0.0f);
            FillLinearBgra(env.skyBand2, dnU32(kDnBandsSkyColors + 12u), 0.0f);
            FillLinearBgra(env.skySmog, dnU32(kDnBandsSkyColors + 16u), 0.0f);
            FillLinearBgra(env.skyFog, dnU32(kDnBandsSkyColors + 20u), 0.0f);
            FillLinearBgra(env.fogColor, dnU32(kDnFogColor), interiorFogBlend);
            env.fogParams[0] = dnFloat(kDnFogStart, 0.0f);
            env.fogParams[1] = dnFloat(kDnFogEnd, farClip);
            env.fogParams[2] = dnFloat(kDnFogDensity, 0.0f);
            env.fogParams[3] = farClip;
        }

        env.weather[0] = weatherIntensity;
        env.weather[1] = stormBlend;
        env.weather[2] = showSky != 0u ? 1.0f : 0.0f;
        env.weather[3] = dayProgression;
        env.flags      = flags;
        env.skybox[3]  = flags;
    }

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
