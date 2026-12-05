// SPDX-License-Identifier: GPL-3.0-or-later
// The pixel stage of the M2 program (M2.hlsl): UV selection, bindless sampling, texture override slots and PsM2.

float2 SelectUv(int slot, VsOut input) {
    if (slot < 0) return input.envUv;
    return (slot == 1) ? input.uv1 : input.uv0;
}

float4 SampleLayer(uint texSlot, uint sampSlot, float2 uv) {
    const uint tSlot = (texSlot != kNoSlot) ? texSlot : g_push.dummySlot;
    const uint sSlot = (sampSlot != kNoSlot) ? sampSlot : g_push.dummySamplerSlot;
    if (tSlot == kNoSlot || sSlot == kNoSlot) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    return g_textures[NonUniformResourceIndex(tSlot)].Sample(
        g_samplers[NonUniformResourceIndex(sSlot)], uv);
}

uint ResolveTexSlot(uint baseSlot, uint modelTexIdx, uint ovMeta) {
    if (ovMeta != kNoSlot && modelTexIdx != 0xFFFFu) {
        const uint ovCount = (ovMeta >> 24u) & 0xFFu;
        if (modelTexIdx < ovCount) {
            const uint64_t ovAddr  = vk::RawBufferLoad<uint64_t>(g_push.frameAddr + 336ull, 8);
            const uint     ovTotal = vk::RawBufferLoad<uint>(g_push.frameAddr + 344ull, 4);
            const uint     idx     = (ovMeta & 0x00FFFFFFu) + modelTexIdx;
            if (ovAddr != 0ull && idx < ovTotal) {
                const uint ovSlot = vk::RawBufferLoad<uint>(ovAddr + uint64_t(idx) * 4ull, 4);
                if (ovSlot != kNoSlot) {
                    return ovSlot;
                }
            }
        }
    }
    return baseSlot;
}

float4 PsM2(VsOut input) : SV_Target0 {
    const uint64_t bAddr = g_push.batchAddr + uint64_t(input.batchIndex) * uint64_t(kBatchStride);
    const uint4 bWords1  = vk::RawBufferLoad<uint4>(bAddr + 16ull, 16);
    const uint4 bWords2  = vk::RawBufferLoad<uint4>(bAddr + 32ull, 16);
    const uint4 texSlots = vk::RawBufferLoad<uint4>(bAddr + 48ull, 16);
    const uint4 smpSlots = vk::RawBufferLoad<uint4>(bAddr + 64ull, 16);

    const uint materialFlags = bWords1.x & 0xFFFFu;
    const uint blendMode     = bWords1.x >> 16u;
    const uint shaderId      = bWords1.y & 0xFFFFu;
    const uint textureCount  = bWords1.z & 0xFFFFu;

    const int tcSlot0 = UnpackI16Lo(bWords2.x);
    const int tcSlot1 = UnpackI16Hi(bWords2.x);
    const int tcSlot2 = UnpackI16Lo(bWords2.y);

    const uint texModelIdx0 = bWords2.z & 0xFFFFu;
    const uint texModelIdx1 = bWords2.z >> 16u;
    const uint texModelIdx2 = bWords2.w & 0xFFFFu;

    const uint texSlot0 = ResolveTexSlot(texSlots.x, texModelIdx0, input.texOverrideMeta);
    const uint texSlot1 = ResolveTexSlot(texSlots.y, texModelIdx1, input.texOverrideMeta);
    const uint texSlot2 = ResolveTexSlot(texSlots.z, texModelIdx2, input.texOverrideMeta);

    // Optional per-instance/batch material state (diffuse tint, emissive tint, and layer-0/layer-1 UV transforms).
    // Slot 0 stores the per-instance base model tint; animated batches address slots 1..N via g_push.materialSlot.
    float4 matColor    = float4(1.0, 1.0, 1.0, 1.0);
    float3 matEmissive = float3(0.0, 0.0, 0.0);
    float2 uvLayer0    = SelectUv(tcSlot0, input);
    float2 uvLayer1    = SelectUv(tcSlot1, input);
    if (input.materialBase != kNoSlot) {
        const uint64_t matAddr  = vk::RawBufferLoad<uint64_t>(g_push.frameAddr + 352ull, 8);
        const uint     matCount = vk::RawBufferLoad<uint>(g_push.frameAddr + 360ull, 4);
        const uint     matIdx   = (g_push.materialSlot != kNoSlot)
                                      ? (input.materialBase + g_push.materialSlot)
                                      : input.materialBase;
        if (matAddr != 0ull && matIdx < matCount) {
            const uint64_t mBase = matAddr + uint64_t(matIdx) * uint64_t(kMaterialStride);
            matColor             = vk::RawBufferLoad<float4>(mBase + 0ull, 16);
            const float4 u0r0    = vk::RawBufferLoad<float4>(mBase + 16ull, 16);
            const float4 u0r1    = vk::RawBufferLoad<float4>(mBase + 32ull, 16);
            const float4 u1r0    = vk::RawBufferLoad<float4>(mBase + 48ull, 16);
            const float4 u1r1    = vk::RawBufferLoad<float4>(mBase + 64ull, 16);
            matEmissive          = vk::RawBufferLoad<float4>(mBase + 80ull, 16).rgb;
            const float4 bUv0    = float4(uvLayer0, 0.0, 1.0);
            const float4 bUv1    = float4(uvLayer1, 0.0, 1.0);
            uvLayer0             = float2(dot(u0r0, bUv0), dot(u0r1, bUv0));
            uvLayer1             = float2(dot(u1r0, bUv1), dot(u1r1, bUv1));
        }
    }

    const float4 t0 = SampleLayer(texSlot0, smpSlots.x, uvLayer0);
    const bool   hasSecond = (textureCount >= 2u && texSlot1 != kNoSlot);
    const float4 t1 = hasSecond ? SampleLayer(texSlot1, smpSlots.y, uvLayer1) : float4(1.0, 1.0, 1.0, 1.0);

    const uint frameFlags = vk::RawBufferLoad<uint>(g_push.frameAddr + 316ull, 4);

    // Directional sun + ambient + optional dynamic point lights (matching WoW Diffuse_T1 sRGB lighting).
    float3 lightRgb = float3(1.0, 1.0, 1.0);
    if ((materialFlags & kMatFlagUnlit) == 0u) {
        const float3 N           = SafeNormalize(input.worldNormal);
        const float3 sunDir      = SafeNormalize(LoadFrameFloat4(13u).xyz);
        const float3 directSrgb  = LoadFrameFloat4(15u).rgb;
        const float3 ambientSrgb = LoadFrameFloat4(16u).rgb;

        // When kFrameFlagViewSun is set, sunDir is WoW's view-space CM2Lighting::m_sunDir (FROM light TO surface, c12):
        // Diffuse_T1 evaluates saturate(dot(-sunDir_view, viewNormal)) * sunDiffuse + sunAmbient.
        const float NdotL = ((frameFlags & kFrameFlagViewSun) != 0u)
                                ? saturate(dot(SafeNormalize(input.viewNormal), -sunDir))
                                : saturate(dot(N, sunDir));
        float3 lightSum = ambientSrgb + directSrgb * (input.diffuseScale * NdotL);

        const uint64_t lightsAddr = vk::RawBufferLoad<uint64_t>(g_push.frameAddr + 304ull, 8);
        const uint     lightCount = min(vk::RawBufferLoad<uint>(g_push.frameAddr + 312ull, 4), kMaxPointLights);
        if (lightsAddr != 0ull && lightCount > 0u) {
            for (uint i = 0u; i < lightCount; ++i) {
                const uint64_t lAddr = lightsAddr + uint64_t(i) * uint64_t(kPointLightStride);
                const float4 posRad  = vk::RawBufferLoad<float4>(lAddr + 0ull, 16);
                const float4 colInt  = vk::RawBufferLoad<float4>(lAddr + 16ull, 16);
                const float  radius  = posRad.w;
                if (radius <= 1.0e-4 || colInt.w <= 0.0) {
                    continue;
                }
                const float3 toLight = posRad.xyz - input.worldPos;
                const float  distSq  = dot(toLight, toLight);
                if (distSq >= radius * radius) {
                    continue;
                }
                const float  dist   = sqrt(max(distSq, 1.0e-6));
                const float3 L      = toLight / dist;
                const float  pNdotL = saturate(dot(N, L));
                if (pNdotL <= 0.0) {
                    continue;
                }
                const float ratio  = saturate(dist / radius);
                const float window = saturate(1.0 - ratio * ratio * ratio * ratio);
                const float atten  = (window * window) / (distSq + 1.0);
                lightSum += LinearToSrgb(colInt.rgb) * (colInt.w * atten * pNdotL);
            }
        }

        // WoW Diffuse_T1 clamps accumulated diffuse lighting to [0, 1] before multiplying the texture.
        lightRgb = saturate(lightSum);
    }

    const float3 v       = saturate(matColor.rgb * lightRgb + matEmissive);
    const float  a       = matColor.a;
    const float3 addTint = matColor.rgb * saturate(a);

    // WoW M2 texture combiners matching retail 12.1.7 combiners_uber_2_2 / combiners_uber_3_3 formulas.
    float4 c;
    if (!hasSecond) {
        const uint op0 = ((shaderId & 0x8000u) == 0u) ? ((shaderId >> 4u) & 7u) : ((blendMode == 0u) ? 0u : 1u);
        if (op0 == 0u) {
            // Combiners_Opaque
            c = float4(t0.rgb * v, a);
        } else if (op0 == 2u) {
            // Combiners_Decal
            c = float4(lerp(v, t0.rgb, t0.a), a);
        } else if (op0 == 3u) {
            // Combiners_Add
            c = float4(t0.rgb + v, (t0.a + 1.0) * a);
        } else if (op0 == 4u) {
            // Combiners_Mod2x
            c = float4(t0.rgb * 2.0 * v, 2.0 * a * t0.a);
        } else if (op0 == 5u) {
            // Combiners_Fade
            c = float4(lerp(v, t0.rgb, a), a);
        } else {
            // Combiners_Mod (op0 == 1)
            c = float4(t0.rgb * v, t0.a * a);
        }
    } else if ((shaderId & 0x8000u) != 0u) {
        const uint eff = shaderId & 0x7FFFu;
        if (eff == 1u) {
            // Combiners_Opaque_Mod2xNA_Alpha
            const float3 m = t0.rgb * t1.rgb * 2.0;
            c = float4(lerp(m, t0.rgb, t0.a) * v, a);
        } else if (eff == 2u) {
            // Combiners_Opaque_AddAlpha (emissive layer scaled by material tint/alpha)
            c = float4(t0.rgb * v + t1.rgb * t1.a * addTint, a);
        } else if (eff == 3u) {
            // Combiners_Opaque_AddAlpha_Alpha (emissive layer masked by 1 - t0.a, scaled by material tint/alpha)
            c = float4(t0.rgb * v + t1.rgb * t1.a * (1.0 - t0.a) * addTint, a);
        } else if (eff == 4u) {
            // Combiners_Opaque_Mod2xNA_Alpha_Add (3 textures)
            const float3 m  = t0.rgb * t1.rgb * 2.0;
            const float4 t2 = (textureCount >= 3u && texSlot2 != kNoSlot)
                                  ? SampleLayer(texSlot2, smpSlots.z, SelectUv(tcSlot2, input))
                                  : float4(0.0, 0.0, 0.0, 0.0);
            c = float4(lerp(m, t0.rgb, t0.a) * v + t2.rgb * t2.a * addTint, a);
        } else if (eff == 5u) {
            // Combiners_Mod_AddAlpha (emissive layer scaled by material tint/alpha)
            c = float4(t0.rgb * v + t1.rgb * t1.a * addTint, t0.a * a);
        } else if (eff == 6u) {
            // Combiners_Opaque_Alpha
            c = float4(lerp(t0.rgb, t1.rgb, t1.a) * v, a);
        } else if (eff == 7u) {
            // Combiners_Mod_Add
            c = float4(t0.rgb * v + t1.rgb * addTint, (t0.a + t1.a) * a);
        } else if (eff == 8u) {
            // Combiners_Mod_AddAlpha_Alpha
            const float addLum = dot(t1.rgb, float3(0.30, 0.59, 0.11));
            c = float4(t0.rgb * v + t1.rgb * t1.a * (1.0 - t0.a) * addTint, (t0.a + t1.a * addLum) * a);
        } else if (eff == 9u) {
            // Combiners_Opaque_Alpha_Alpha
            const float3 blended = lerp(t0.rgb, t1.rgb, t1.a);
            c = float4(lerp(blended, t0.rgb, t0.a) * v, a);
        } else if (eff == 10u) {
            // Combiners_Mod_Add_Alpha
            c = float4(t0.rgb * v + t1.rgb * (1.0 - t0.a) * addTint, (t0.a + t1.a) * a);
        } else if (eff == 11u) {
            // Combiners_Opaque_ModNA_Alpha
            c = float4(lerp(t0.rgb * t1.rgb, t0.rgb, t0.a) * v, a);
        } else {
            c = float4(t0.rgb * t1.rgb * v, t0.a * t1.a * a);
        }
    } else {
        const uint op0 = (shaderId >> 4u) & 7u;
        const uint op1 = shaderId & 7u;
        if (op0 == 3u) {
            // Add_*
            if (op1 == 3u) {
                c = float4(t0.rgb + t1.rgb + v, (t0.a + t1.a + 1.0) * a);
            } else if (op1 == 4u) {
                c = float4(t0.rgb * t1.rgb * 2.0 + t1.rgb * 2.0 * v, 2.0 * (t0.a + 1.0) * t1.a * a);
            } else if (op1 == 0u) {
                c = float4(t0.rgb * t1.rgb + t1.rgb * v, (t0.a + 1.0) * a);
            } else {
                c = float4(t0.rgb * t1.rgb + t1.rgb * v, (t0.a + 1.0) * t1.a * a);
            }
        } else {
            const float  s0     = (op0 == 4u) ? 2.0 : 1.0;
            const float  t0aEff = (op0 == 0u) ? 1.0 : (s0 * t0.a);
            const float  a0     = t0aEff * a;
            const float3 rgb0   = t0.rgb * (s0 * v);
            if (op1 == 0u) {
                // *_Opaque
                c = float4(rgb0 * t1.rgb, a0);
            } else if (op1 == 3u) {
                // *_Add
                c = float4(rgb0 + t1.rgb * addTint, (t0aEff + t1.a) * a);
            } else if (op1 == 4u) {
                // *_Mod2x
                c = float4(rgb0 * t1.rgb * 2.0, a0 * t1.a * 2.0);
            } else if (op1 == 6u) {
                // *_Mod2xNA
                c = float4(rgb0 * t1.rgb * 2.0, a0);
            } else if (op1 == 7u) {
                // *_AddNA
                c = float4(rgb0 + t1.rgb * addTint, a0);
            } else {
                // *_Mod (op1 == 1)
                c = float4(rgb0 * t1.rgb, a0 * t1.a);
            }
        }
    }

    const uint  fadeAlphaByte = (input.lodMeta >> 12u) & 0xFFu;
    const float fadeFrac      = float(fadeAlphaByte) * (1.0 / 255.0);

    if (kTransparent == 0u && kAlphaTest != 0u) {
        if (matColor.a <= 1.0e-4 || fadeAlphaByte == 0u) {
            discard;
        }
        const uint lodFade = input.lodMeta & 0xFFu;
        if (lodFade > 0u || fadeAlphaByte < 255u) {
            // Interleaved Gradient Noise (Jorge Jimenez, 2014): high-frequency blue-noise-like spectrum,
            // zero periodic 4x4 Bayer dot grid, zero temporal shimmer, exact complementary dissolve.
            const float2 px  = floor(input.position.xy);
            const float  ign = frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
            if (lodFade > 0u) {
                const float thr       = float(lodFade) * (1.0 / 255.0);
                const uint  lodInvert = (input.lodMeta >> 8u) & 1u;
                if (lodInvert != 0u) {
                    if (ign >= thr) {
                        discard;
                    }
                } else {
                    if (ign < thr) {
                        discard;
                    }
                }
            }
            if (fadeAlphaByte < 255u) {
                const float fadeIgn = (lodFade > 0u)
                    ? frac(52.9829189 * frac(dot(px + float2(17.0, 31.0), float2(0.06711056, 0.00583715))))
                    : ign;
                if (fadeIgn >= fadeFrac) {
                    discard;
                }
            }
        }
        if (blendMode == 1u && c.a < kAlphaKeyRef) {
            discard;
        }
    } else if (kTransparent != 0u) {
        if (matColor.a <= 1.0e-4 || fadeAlphaByte == 0u) {
            discard;
        }
    }

    float3 color = c.rgb;

    // Optional WoW view-Z fog (blend-mode aware for transparent passes).
    if ((materialFlags & kMatFlagUnfogged) == 0u && (frameFlags & kFrameFlagHasFog) != 0u) {
        const float4 fogColor   = LoadFrameFloat4(17u);
        const float4 fogParams  = LoadFrameFloat4(18u);
        const float  fogStart   = fogParams.x;
        const float  fogEnd     = fogParams.y;
        const float  fogDensity = max(fogParams.z, 1.0e-4);
        if (fogEnd > fogStart) {
            const float linearKeep = saturate((fogEnd - abs(input.viewZ)) / max(fogEnd - fogStart, 1.0e-4));
            const float keep       = min(pow(linearKeep, fogDensity), 1.0);
            float3      fogTarget  = fogColor.rgb;
            if (kTransparent != 0u) {
                if (blendMode == 3u || blendMode == 4u) {
                    fogTarget = float3(0.0, 0.0, 0.0);
                } else if (blendMode == 5u) {
                    fogTarget = float3(1.0, 1.0, 1.0);
                } else if (blendMode == 6u) {
                    fogTarget = float3(0.5, 0.5, 0.5);
                }
            }
            color = lerp(fogTarget, color, keep);
        }
    }

    // Live diagnostic coverage & LOD/animation tint (Render.SwitchNativeM2DebugTint: 0 = off, 1 = violet, 2 = mode color-code).
    const uint debugTint = (frameFlags >> kFrameFlagDebugTintShift) & 3u;
    if (debugTint == 1u) {
        color = lerp(color, float3(0.72, 0.18, 0.98), 0.50);
    } else if (debugTint == 2u) {
        const uint lodLevel   = (input.lodMeta >> 9u) & 3u;
        const uint isAnimated = (input.lodMeta >> 11u) & 1u;
        float3 tintColor;
        if (lodLevel >= 3u) {
            tintColor = float3(0.98, 0.35, 0.10); // Orange-Red: LOD 3+
        } else if (lodLevel == 2u) {
            tintColor = float3(0.98, 0.85, 0.12); // Yellow: LOD 2
        } else if (lodLevel == 1u) {
            tintColor = float3(0.15, 0.92, 0.30); // Green: LOD 1
        } else if (isAnimated != 0u) {
            tintColor = float3(0.10, 0.85, 0.98); // Cyan: Animated LOD 0
        } else {
            tintColor = float3(0.72, 0.18, 0.98); // Violet: Static LOD 0
        }
        color = lerp(color, tintColor, 0.50);
    }

    if (kTransparent != 0u) {
        const float effAlpha = saturate(c.a) * fadeFrac;
        if (blendMode == 3u) {
            // NoAlphaAdd (ONE / ONE) ignores texture alpha and scales RGB by material and fade alpha.
            color *= saturate(matColor.a) * fadeFrac;
        } else if (blendMode == 5u) {
            // Mod (DstColor / Zero) blends toward neutral white according to effective alpha.
            color = lerp(float3(1.0, 1.0, 1.0), color, effAlpha);
        } else if (blendMode == 6u) {
            // Mod2x (DstColor / SrcColor) blends toward neutral 0.5 according to effective alpha.
            color = lerp(float3(0.5, 0.5, 0.5), color, effAlpha);
        }
        return float4(saturate(color), effAlpha);
    }

    return float4(saturate(color), 1.0);
}
