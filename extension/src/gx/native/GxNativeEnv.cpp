// The environment block of the world's begin (kChunkNativeEnv): DayNight::g_dnInfo and, when it is loaded, the
// wxl.light service's state, as linear colours, the sun and moon directions, fog and weather.

#include "gx/native/GxNativeInternal.hpp"

#include "wxl/host/capture/NativePass.hpp"

#include <wxl/abi/Light.h>
#include <wxl/wxl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace
{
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
}

namespace wxl::vulkan::extension::gx::native::detail
{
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
} // namespace wxl::vulkan::extension::gx::native::detail
