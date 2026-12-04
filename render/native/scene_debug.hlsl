// Live diagnostic shader for Render.SwitchNativePassTest modes 3, 4, and 5.
//   Mode 3: 8-bit semantic stencil categories (NativeFrame::slots.y) colorized overlay with indoor diagonal hatch.
//   Mode 4: perceptual logarithmic linear depth ramp (NativeFrame::slots.x).
//   Mode 5: projected sun reticle + top-left skyband / sun / indicator HUD + shared point lights BDA indicator.
// See NativeSceneDebugParams in wxl/vulkan/render/native/NativeInterface.h.

#include "wxl/vulkan/render/native/NativeInterface.h"

[[vk::push_constant]] NativePush g_push;
[[vk::binding(0, 0)]] Texture2D       g_textures[];
[[vk::binding(0, 0)]] Texture2D<uint> g_uintTextures[];
[[vk::binding(1, 0)]] SamplerState    g_samplers[];

float4 Sample2D(uint slot, float2 uv) {
    Texture2D tex = g_textures[NonUniformResourceIndex(slot & 0xFFFFu)];
    return tex.SampleLevel(g_samplers[NonUniformResourceIndex(slot >> 16)], uv, 0.0);
}

float3 LinearToSrgb(float3 c) {
    c = max(c, float3(0.0, 0.0, 0.0));
    const float3 lo = c * 12.92;
    const float3 hi = 1.055 * pow(c, float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return saturate(select(c <= 0.0031308, lo, hi));
}

float3 StencilCategoryColor(uint cat) {
    if (cat == RENDER_STENCIL_TERRAIN)     return float3(0.16, 0.76, 0.28); // Terrain: green
    if (cat == RENDER_STENCIL_WMO)         return float3(0.95, 0.62, 0.12); // WMO: amber
    if (cat == RENDER_STENCIL_M2)          return float3(0.12, 0.82, 0.90); // M2: cyan
    if (cat == RENDER_STENCIL_CHARACTER)   return float3(0.96, 0.90, 0.18); // Characters: yellow
    if (cat == RENDER_STENCIL_WATER)       return float3(0.08, 0.56, 0.68); // Water: teal
    if (cat == RENDER_STENCIL_TRANSPARENT) return float3(0.88, 0.22, 0.82); // Transparent: magenta
    return float3(0.10, 0.22, 0.58);                                        // Sky / untagged: deep blue
}

float3 DepthRamp(float t) {
    // 5-stop perceptual ramp: near bright warm white/gold -> magenta -> violet -> deep blue far.
    const float3 c0 = float3(0.99, 0.96, 0.72);
    const float3 c1 = float3(0.97, 0.52, 0.20);
    const float3 c2 = float3(0.75, 0.18, 0.48);
    const float3 c3 = float3(0.26, 0.10, 0.48);
    const float3 c4 = float3(0.04, 0.06, 0.18);
    const float s = saturate(t) * 4.0;
    if (s < 1.0) return lerp(c0, c1, s);
    if (s < 2.0) return lerp(c1, c2, s - 1.0);
    if (s < 3.0) return lerp(c2, c3, s - 2.0);
    return lerp(c3, c4, s - 3.0);
}

float4 RenderStencilMode(int2 px, float4 scene, bool hasScene, uint4 state, uint4 slots) {
    if (!(state.x & RENDER_NATIVE_FRAME_STENCIL) || slots.y == RENDER_NATIVE_NO_SLOT) {
        return hasScene ? scene : float4(0.15, 0.0, 0.15, 1.0);
    }
    const uint raw = g_uintTextures[NonUniformResourceIndex(slots.y & 0xFFFFu)].Load(int3(px, 0)).r;
    const uint cat = raw & RENDER_STENCIL_CATEGORY_MASK;
    const bool indoor = (raw & RENDER_STENCIL_INDOOR_BIT) != 0u;
    float3 col = StencilCategoryColor(cat);
    if (indoor) {
        const bool stripe = (((uint(px.x) + uint(px.y)) & 7u) < 2u);
        col = stripe ? saturate(col * 0.45 + float3(0.55, 0.55, 0.55)) : col * 0.78;
    }
    const float3 outRgb = hasScene ? lerp(scene.rgb, col, 0.60) : col;
    return float4(outRgb, 1.0);
}

float4 RenderLinearDepthMode(int2 px, float4 scene, uint4 state, uint4 slots) {
    if (!(state.x & RENDER_NATIVE_FRAME_LINEAR_DEPTH) || slots.x == RENDER_NATIVE_NO_SLOT) {
        return scene;
    }
    const float d = g_textures[NonUniformResourceIndex(slots.x & 0xFFFFu)].Load(int3(px, 0)).r;
    if (d >= RENDER_NATIVE_SKY_DEPTH * 0.5 || isnan(d) || isinf(d)) {
        return float4(0.03, 0.04, 0.09, 1.0);
    }
    const float t = saturate(log2(1.0 + max(d, 0.0) * 0.08) / log2(1.0 + 1200.0 * 0.08));
    return float4(DepthRamp(t), 1.0);
}

float4 RenderSunHudMode(float2 pos, float4 scene, uint4 state) {
    float3 rgb = scene.rgb;
    const bool hasEnv = (state.x & RENDER_NATIVE_FRAME_ENV) != 0u;
    const bool hasWorld = (state.x & RENDER_NATIVE_FRAME_WORLD) != 0u;
    const bool hasLights = (state.x & RENDER_NATIVE_FRAME_LIGHTS) != 0u;

    if (hasEnv) {
        const float4 sunDir = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SUN_DIR);
        const float4 sunCol = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SUN_COLOR);
        const float3 sunSrgb = LinearToSrgb(sunCol.rgb);
        const float3 reticleCol = lerp(float3(1.0, 0.88, 0.35), max(sunSrgb, float3(0.4, 0.35, 0.15)), 0.5);

        // Project sun direction onto the screen through NativeFrame::viewProjection.
        if (hasWorld && dot(sunDir.xyz, sunDir.xyz) > 1e-4) {
            const float4 cam = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_CAMERA);
            const float4 vpRect = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_VIEWPORT);
            const float4x4 vp = NativeFrameMatrix(g_push, RENDER_NATIVE_FRAME_VIEW_PROJECTION);
            const float3 farSun = cam.xyz + normalize(sunDir.xyz) * 1000.0;
            const float4 clip = mul(float4(farSun, 1.0), vp);

            const float2 vpOrigin = vpRect.xy;
            const float2 vpSize = max(vpRect.zw, float2(1.0, 1.0));
            const float minDim = min(vpSize.x, vpSize.y);
            const float rRing = clamp(minDim * 0.032, 6.0, 26.0);
            const float rCore = clamp(minDim * 0.009, 2.0, 7.0);

            if (clip.w > 1e-4) {
                const float2 ndc = clip.xy / clip.w;
                const float2 sunPx = float2(
                    vpOrigin.x + (ndc.x * 0.5 + 0.5) * vpSize.x,
                    vpOrigin.y + (0.5 - ndc.y * 0.5) * vpSize.y
                );
                const float2 d = pos - sunPx;
                const float dist = length(d);

                // Soft halo + crisp ring + crosshair ticks + glowing core.
                const float glow = exp(-dist / (rRing * 1.1)) * 0.45;
                rgb = saturate(rgb + reticleCol * glow);

                const float ring = 1.0 - smoothstep(1.0, 2.2, abs(dist - rRing));
                const float core = 1.0 - smoothstep(rCore * 0.6, rCore * 1.15, dist);
                const float tickLen = rRing * 1.55;
                const bool onH = abs(d.y) < 1.25 && abs(d.x) > rRing * 0.55 && abs(d.x) < tickLen;
                const bool onV = abs(d.x) < 1.25 && abs(d.y) > rRing * 0.55 && abs(d.y) < tickLen;
                const float ticks = (onH || onV) ? 0.90 : 0.0;

                const float alpha = saturate(max(max(ring, core), ticks));
                const float3 drawCol = core > 0.5 ? float3(1.0, 0.98, 0.88) : reticleCol;
                rgb = lerp(rgb, drawCol, alpha);
            } else {
                // Sun is behind the camera: draw a subtle amber marker clamped to viewport edge.
                const float2 dirNdc = normalize(-clip.xy + float2(1e-5, 0.0));
                const float2 edgePx = vpOrigin + vpSize * 0.5 + float2(dirNdc.x, -dirNdc.y) * (vpSize * 0.46);
                const float dist = length(pos - edgePx);
                if (dist < rCore * 1.4) {
                    rgb = lerp(rgb, float3(1.0, 0.45, 0.12), 1.0 - smoothstep(rCore * 0.7, rCore * 1.4, dist));
                }
            }
        }

        // Top-left skyband palette & environment status HUD (scales down cleanly on small test targets).
        const float scale = g_push.targetSize.x < 256.0 ? 0.25 : 1.0;
        const float margin = 12.0 * scale;
        const float swW = 24.0 * scale;
        const float swH = 20.0 * scale;
        const float gap = 3.0 * scale;
        const float2 local = pos - float2(margin, margin);

        // Row 0: 9 swatches (skyTop, skyMiddle, skyBand1, skyBand2, skySmog, skyFog, sunColor, directColor, ambientColor).
        const float stepX = swW + gap;
        if (local.x >= 0.0 && local.y >= 0.0 && local.y < swH) {
            const uint idx = uint(local.x / stepX);
            const float inCell = local.x - float(idx) * stepX;
            if (idx < 9u && inCell < swW) {
                float3 sw = float3(0.0, 0.0, 0.0);
                if (idx == 0u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_TOP).rgb;
                else if (idx == 1u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_MIDDLE).rgb;
                else if (idx == 2u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_BAND1).rgb;
                else if (idx == 3u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_BAND2).rgb;
                else if (idx == 4u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_SMOG).rgb;
                else if (idx == 5u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_SKY_FOG).rgb;
                else if (idx == 6u) sw = sunCol.rgb;
                else if (idx == 7u) sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_DIRECT_COLOR).rgb;
                else sw = NativeFrameRow(g_push, RENDER_NATIVE_FRAME_AMBIENT_COLOR).rgb;

                const bool border = (inCell < 1.0 || inCell > swW - 1.0 || local.y < 1.0 || local.y > swH - 1.0);
                rgb = border ? float3(0.92, 0.92, 0.92) : LinearToSrgb(sw);
            }
        }

        // Row 1: 4 status bars: [0] retail light, [1] override sun, [2] indoor, [3] shared lights SSBO.
        const float indY0 = swH + 6.0 * scale;
        const float indH = 10.0 * scale;
        const float indW = 54.0 * scale;
        const float indStep = indW + gap;
        if (local.x >= 0.0 && local.y >= indY0 && local.y < indY0 + indH) {
            const uint bar = uint(local.x / indStep);
            const float inBar = local.x - float(bar) * indStep;
            if (bar < 4u && inBar < indW) {
                const uint4 skybox = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_SKYBOX);
                const uint envFlags = skybox.w;
                float3 barCol = float3(0.18, 0.18, 0.22);
                if (bar == 0u) {
                    barCol = (envFlags & RENDER_NATIVE_ENV_FROM_RETAIL_LIGHT) ? float3(0.18, 0.85, 0.35) : float3(0.85, 0.65, 0.15);
                } else if (bar == 1u) {
                    barCol = (envFlags & RENDER_NATIVE_ENV_HAS_OVERRIDE_SUN) ? float3(1.0, 0.85, 0.15) : float3(0.28, 0.30, 0.36);
                } else if (bar == 2u) {
                    barCol = (envFlags & RENDER_NATIVE_ENV_INDOOR) ? float3(0.95, 0.38, 0.12) : float3(0.15, 0.45, 0.85);
                } else {
                    if (hasLights) {
                        const uint4 lightsRow = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_LIGHTS_ROW);
                        const uint64_t addr = NativeLightsAddress(g_push);
                        if (addr != 0 && lightsRow.z > 0u) {
                            // Read light[0].color (offset 16 bytes inside 48-byte NativePointLight) to verify BDA.
                            const float4 lcol = vk::RawBufferLoad<float4>(addr + 16u, 16);
                            barCol = LinearToSrgb(saturate(lcol.rgb * max(lcol.w, 0.25)));
                        }
                    }
                }
                rgb = barCol;
            }
        }
    }
    return float4(rgb, 1.0);
}

float4 PsMain(float4 position : SV_Position) : SV_Target {
    const float2 uv = position.xy / g_push.targetSize;
    const bool hasScene = g_push.scene != RENDER_NATIVE_NO_SLOT;
    const float4 scene = hasScene ? Sample2D(g_push.scene, uv) : float4(0.0, 0.0, 0.0, 1.0);

    uint mode = 3u;
    if (g_push.params != 0 && g_push.paramBytes >= 4u) {
        mode = vk::RawBufferLoad<uint>(g_push.params, 4);
    }

    const uint4 state = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_STATE);
    const uint4 slots = NativeFrameWords(g_push, RENDER_NATIVE_FRAME_SLOTS);
    const int2 px = int2(position.xy);

    if (mode == 3u) return RenderStencilMode(px, scene, hasScene, state, slots);
    if (mode == 4u) return RenderLinearDepthMode(px, scene, state, slots);
    if (mode == 5u) return RenderSunHudMode(position.xy, scene, state);
    return scene;
}
