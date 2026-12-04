// The fixed-function pipeline of the stream's draws that name no program (see FixedPipeline.hpp). Formulas are those of
// the client's D3D9 backend (CGxDeviceD3d, addresses in the comments), the 4x4 matrices row-major as D3DMATRIX.

#include "replay/FixedPipeline.hpp"

#include <algorithm>
#include <cstring>

#include "replay/Common.hpp"
#include "replay/GxConstants.hpp"
#include "replay/GxMapping.hpp"

namespace wxl::vulkan::render::replay {

    // --- The texture coordinates the fixed pipeline generates --------------------------------------
    // C44Matrix is row-major and multiplies row vectors (v * M), as D3DMATRIX: a0..a3 = m[0..3], d0..d3 = m[12..15].

    cap::Matrix Identity44() {
        cap::Matrix m = {};
        m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        return m;
    }

    /// C44Matrix::operator* (a then b, for row vectors).
    cap::Matrix Mul44(const cap::Matrix& a, const cap::Matrix& b) {
        cap::Matrix r;
        for (uint32_t i = 0; i < 4; i++) {
            for (uint32_t j = 0; j < 4; j++) {
                r.m[i * 4 + j] = a.m[i * 4 + 0] * b.m[0 * 4 + j] + a.m[i * 4 + 1] * b.m[1 * 4 + j] + a.m[i * 4 + 2] * b.m[2 * 4 + j] +
                                 a.m[i * 4 + 3] * b.m[3 * 4 + j];
            }
        }
        return r;
    }

    /// C44Matrix::AffineInverse() 0x004C2FC0: the 3x3 part transposed, the translation moved through it.
    cap::Matrix AffineInverse44(const cap::Matrix& v) {
        const float* m = v.m;
        cap::Matrix  r = {};
        r.m[0] = m[0], r.m[1] = m[4], r.m[2] = m[8];
        r.m[4] = m[1], r.m[5] = m[5], r.m[6] = m[9];
        r.m[8] = m[2], r.m[9] = m[6], r.m[10] = m[10];
        r.m[15]       = 1.0f;
        const float x = -m[12], y = -m[13], z = -m[14];
        r.m[12]       = m[0] * x + m[1] * y + m[2] * z;
        r.m[13]       = m[4] * x + m[6] * z + y * m[5];
        r.m[14]       = z * m[10] + y * m[9] + x * m[8];
        return r;
    }

    /// A general inverse (cofactors), for C44Matrix::Inverse in ISetTexGen's object-linear case; a singular matrix
    /// gives the identity (inferred, not confirmed against the client: what C44Matrix::Inverse returns then is not read).
    cap::Matrix Inverse44(const cap::Matrix& v) {
        const float* m = v.m;
        float        inv[16];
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
        const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if (det == 0.0f) return Identity44();
        cap::Matrix r;
        for (uint32_t i = 0; i < 16; i++) r.m[i] = inv[i] / det;
        return r;
    }

    void TexGenSync::Sync(const cap::DeviceState& state, const cap::RenderState (&rs)[cap::kRenderStates]) {
        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            const uint32_t texGen = rs[gxconst::kRsTexGen0 + s].words[0];
            if (texGen == sent[s]) continue;
            sent[s] = texGen;
            // EGxTexGen: 0 Disabled, 1 ObjectLinear, 2 World, 3 View, 4 ReflectionMap, 5 Normal, 6 SphereMap.
            if (texGen == 1 || texGen == 2) {
                matrix[s] = AffineInverse44(state.xforms[10]);  // GxXform_View
                if (texGen == 1) matrix[s] = Mul44(matrix[s], Inverse44(state.xforms[8]));  // GxXform_World
                identity[s] = false;
            } else if (texGen == 6) {
                matrix[s]       = Identity44();
                matrix[s].m[0]  = 0.5f;
                matrix[s].m[5]  = 0.5f;
                matrix[s].m[12] = 0.5f;
                matrix[s].m[13] = 0.5f;
                identity[s]     = false;
            } else {
                matrix[s]   = Identity44();
                identity[s] = true;
            }
        }
    }

    /// The fixed pipeline's description of a draw, and with @p fvOut and @p fpOut its constants (a draw
    /// whose two programs are the game's needs the description only, for its state key).
    void BuildFixedDescriptor(const cap::DeviceState& state, const cap::RenderState (&rs)[cap::kRenderStates], const TexGenSync& texGens,
                              legacy::Dx9FixedDesc& desc, shaders::Dx9FixedVertex* fvOut, shaders::Dx9FixedPixel* fpOut) {
        desc = {};
        const bool constants = fvOut && fpOut;
        if (constants) {
            std::memset(fvOut, 0, sizeof(*fvOut));
            std::memset(fpOut, 0, sizeof(*fpOut));
        }

        // Pixel word
        const int32_t alphaRef = static_cast<int32_t>(rs[gxconst::kRsAlphaRef].words[0]);
        desc.alphaTest = alphaRef > 0;
        desc.alphaFunc = legacy::kD3dCmpGreaterEqual;
        desc.alphaRef  = static_cast<uint32_t>(std::clamp(alphaRef, 0, 255));
        desc.fog       = (state.appMasterEnables & (1u << 1)) && (rs[gxconst::kRsFog].words[0] != 0);
        const float specPower = BitsToFloat(rs[gxconst::kRsMatSpecularExp].words[0]);
        desc.specularAdd      = (specPower > 0.0f) && (rs[gxconst::kRsMatSpecular].words[0] != 0);
        desc.pointSprite      = rs[gxconst::kRsPointSprite].words[0] != 0;

        // Vertex word
        desc.lighting         = (state.appMasterEnables & (1u << 0)) && (rs[gxconst::kRsLighting].words[0] != 0);
        desc.specular         = desc.specularAdd;
        desc.localViewer      = true; // CGxDeviceD3d::IStateSetD3DDefaults: LOCALVIEWER = TRUE
        desc.normalizeNormals = rs[gxconst::kRsNormalizeNorms].words[0] != 0;

        const uint32_t colMat = rs[gxconst::kRsColorMaterial].words[0];
        const bool hasColor0  = (state.primVertexMask & 0x400u) != 0 || state.attribs[4].buffer != 0;
        const bool hasColor1  = state.attribs[5].buffer != 0;
        desc.diffuseSource    = (colMat && hasColor0) ? RENDER_DX9_FIXED_SOURCE_COLOR0 : RENDER_DX9_FIXED_SOURCE_MATERIAL;
        desc.ambientSource    = desc.diffuseSource;
        desc.specularSource   = RENDER_DX9_FIXED_SOURCE_MATERIAL;
        desc.emissiveSource   = RENDER_DX9_FIXED_SOURCE_MATERIAL;
        desc.fogVertexMode    = desc.fog ? 3u : 0u; // D3DFOG_LINEAR
        desc.rangeFog         = false;
        desc.clipPlanes       = state.clipPlaneMask & rs[gxconst::kRsClipPlaneMask].words[0] & 0x3Fu;
        desc.hasNormal        = (state.primVertexMask & 0x200u) != 0 || state.attribs[3].buffer != 0;
        desc.hasColor0        = hasColor0;
        desc.hasColor1        = hasColor1;

        for (uint32_t i = 0; i < cap::kLights && i < RENDER_DX9_FIXED_LIGHTS; i++) {
            const cap::Light& l = state.lights[i];
            if (!l.enable) {
                desc.lights[i] = RENDER_DX9_FIXED_LIGHT_OFF;
                continue;
            }
            desc.lights[i] = (l.dir[3] == 1.0f) ? RENDER_DX9_FIXED_LIGHT_POINT : RENDER_DX9_FIXED_LIGHT_DIRECTIONAL;
            if (!constants) continue;
            shaders::Dx9FixedVertex& fv = *fvOut;
            fv.lights[i].diffuse  = { l.diffuse[0], l.diffuse[1], l.diffuse[2], 1.0f };
            fv.lights[i].specular = { l.specular[0], l.specular[1], l.specular[2], 1.0f };
            fv.lights[i].ambient  = { l.ambient[0], l.ambient[1], l.ambient[2], 1.0f };
            fv.lights[i].position  = { l.dir[0], l.dir[1], l.dir[2], 0.0f };
            fv.lights[i].direction = { l.dir[0], l.dir[1], l.dir[2], 0.0f };
            fv.lights[i].attenuation = { l.attenuation[0], l.attenuation[1], l.attenuation[2], 10000.0f };
        }

        // Attribs / texcoords
        for (uint32_t t = 0; t < RENDER_DX9_FIXED_TEXCOORD_SETS; t++) {
            if ((state.primVertexMask & (1u << (1 + t))) || state.attribs[6 + t].buffer != 0) {
                desc.texcoordSets |= (1u << t);
                desc.texcoordComponents[t] = TexCoordComponents(state.attribs[6 + t].type);
            }
        }

        // ColorOp/AlphaOp (CGxDeviceD3d::s_texOp & s_texArgs)
        static constexpr uint32_t kGxOpToD3dOp[6] = {
            RENDER_DX9_TOP_MODULATE,           // 0 Modulate
            RENDER_DX9_TOP_MODULATE2X,         // 1 Modulate2x
            RENDER_DX9_TOP_ADD,                // 2 Add
            RENDER_DX9_TOP_SELECTARG2,         // 3 SelectArg2 (passthrough)
            RENDER_DX9_TOP_BLENDCURRENTALPHA,  // 4 BlendCurrentAlpha
            RENDER_DX9_TOP_BLENDDIFFUSEALPHA,  // 5 BlendDiffuseAlpha
        };
        static constexpr uint32_t kGxOpToArg1[6] = {
            legacy::kD3dTaTexture, legacy::kD3dTaTexture, legacy::kD3dTaTexture,
            legacy::kD3dTaTexture, legacy::kD3dTaCurrent, legacy::kD3dTaTexture,
        };
        static constexpr uint32_t kGxOpToArg2[6] = {
            legacy::kD3dTaCurrent, legacy::kD3dTaCurrent, legacy::kD3dTaCurrent,
            legacy::kD3dTaCurrent, legacy::kD3dTaTexture, legacy::kD3dTaCurrent,
        };

        for (uint32_t s = 0; s < RENDER_DX9_FIXED_STAGES; s++) {
            const uint64_t texObj = rs[gxconst::kRsTexture0 + s].object;
            if (!texObj) {
                desc.stages[s].colorOp = RENDER_DX9_TOP_DISABLE;
                desc.stages[s].alphaOp = RENDER_DX9_TOP_DISABLE;
                break;
            }
            const uint32_t cOp = rs[gxconst::kRsColorOp0 + s].words[0];
            const uint32_t aOp = rs[gxconst::kRsAlphaOp0 + s].words[0];
            if (cOp < 6) {
                desc.stages[s].colorOp   = kGxOpToD3dOp[cOp];
                desc.stages[s].colorArg1 = kGxOpToArg1[cOp];
                desc.stages[s].colorArg2 = kGxOpToArg2[cOp];
            } else {
                desc.stages[s].colorOp = RENDER_DX9_TOP_DISABLE;
            }
            if (aOp < 6) {
                desc.stages[s].alphaOp   = kGxOpToD3dOp[aOp];
                desc.stages[s].alphaArg1 = kGxOpToArg1[aOp];
                desc.stages[s].alphaArg2 = kGxOpToArg2[aOp];
            } else {
                desc.stages[s].alphaOp = RENDER_DX9_TOP_DISABLE;
            }
            desc.stages[s].texcoordSet = rs[gxconst::kRsTextureCoord0 + s].words[0] & 7u;
            const uint32_t texGen = rs[gxconst::kRsTexGen0 + s].words[0];
            // The generated coordinate, as CGxDeviceD3d::ISetTexCoordIndex 0x006A4100 names it for EGxTexGen
            // (0 Disabled, 1 ObjectLinear, 2 World, 3 View, 4 ReflectionMap, 5 Normal, 6 SphereMap): the sphere map
            // is the camera-space reflection vector through ISetTexGen's 0.5 matrix, not D3DTSS_TCI_SPHEREMAP.
            switch (texGen) {
                case 1:
                case 2:
                case 3: desc.stages[s].generation = RENDER_DX9_FIXED_GEN_POSITION; break;
                case 4:
                case 6: desc.stages[s].generation = RENDER_DX9_FIXED_GEN_REFLECTION; break;
                case 5: desc.stages[s].generation = RENDER_DX9_FIXED_GEN_NORMAL; break;
                default: desc.stages[s].generation = RENDER_DX9_FIXED_GEN_PASSTHRU; break;  // inferred past 6: ISetTexCoordIndex leaves the index
            }

            // The stage's matrix and count, as CGxDeviceD3d::IXformSetTex 0x006A5AA0 makes them from the
            // generation matrix (TexGenSync) and the stage's GxXform_Tex<s>, by GxRs_TextureShader<s>. The generation
            // matrix alone (the identity in a switch capture) would not do: the projected selection circles and shadow
            // blobs (ProjectTex::Render2d 0x007E4370: GxXform_Tex0/1 the box, GxRs_TexGen0/1 World,
            // GxRs_TextureShader0/1 1) would be placed by the camera, not by the unit.
            const cap::Matrix& generation = texGens.matrix[s];
            cap::Matrix        matrix     = generation;
            uint32_t           count      = 0;
            bool               projected  = false;
            switch (rs[gxconst::kRsTextureShader0 + s].words[0]) {
                case 0: count = texGens.identity[s] ? 0u : 3u; break;  // D3DTTFF_DISABLE with the identity, else COUNT3
                case 1:
                    matrix = Mul44(generation, state.xforms[s]);
                    if (texGen != 0) {
                        count = 3;
                    } else {
                        // D3DTTFF_COUNT2: (u, v) goes through as (u, v, 1, 0), the translation from the third row.
                        count       = 2;
                        matrix.m[8] = matrix.m[12];
                        matrix.m[9] = matrix.m[13];
                    }
                    break;
                case 2:
                    matrix    = Mul44(generation, state.xforms[s]);
                    count     = 3;
                    projected = true;  // D3DTTFF_COUNT3 | D3DTTFF_PROJECTED
                    break;
                default: break;  // D3DTTFF_DISABLE
            }
            desc.stages[s].transformCount = count;
            desc.stages[s].projected      = projected;
            if (constants) std::memcpy(fvOut->texture[s].m, matrix.m, 64);
        }
        if (!constants) return;
        shaders::Dx9FixedVertex& fv = *fvOut;
        shaders::Dx9FixedPixel&  fp = *fpOut;

        // Matrices: GxXform_World=8, Projection=9, View=10
        std::memcpy(fv.world.m, state.xforms[8].m, 64);
        std::memcpy(fv.view.m, state.xforms[10].m, 64);
        std::memcpy(fv.projection.m, state.projNative.m, 64);

        UnpackColor(rs[gxconst::kRsMatDiffuse].words[0], fv.diffuse);
        fv.ambient = fv.diffuse;
        UnpackColor(rs[gxconst::kRsMatSpecular].words[0], fv.specular);
        UnpackColor(rs[gxconst::kRsMatEmissive].words[0], fv.emissive);
        fv.power      = { specPower, 0.0f, 0.0f, 0.0f };
        fv.fog        = { BitsToFloat(rs[gxconst::kRsFogStart].words[0]), BitsToFloat(rs[gxconst::kRsFogEnd].words[0]), 0.0f, 0.0f };
        fv.point      = { BitsToFloat(rs[gxconst::kRsPointScale].words[0]), BitsToFloat(rs[gxconst::kRsPointMin].words[0]),
                          BitsToFloat(rs[gxconst::kRsPointMax].words[0]),
                          state.window[2] > state.window[0] ? (state.window[2] - state.window[0]) : state.window[2] };
        fv.pointScale = { BitsToFloat(rs[gxconst::kRsPointAtten].words[0]), BitsToFloat(rs[gxconst::kRsPointAtten].words[1]),
                          BitsToFloat(rs[gxconst::kRsPointAtten].words[2]), 0.0f };
        for (uint32_t i = 0; i < RENDER_DX9_FIXED_CLIP_PLANES; i++) {
            std::memcpy(&fv.clipPlanes[i], state.clipPlanes[i], 16);
        }

        const float bf = BitsToFloat(rs[gxconst::kRsBlendFactor].words[0]);
        fp.textureFactor = { bf, bf, bf, bf };
        UnpackColor(rs[gxconst::kRsFogColor].words[0], fp.fogColor);
    }

} // namespace wxl::vulkan::render::replay
