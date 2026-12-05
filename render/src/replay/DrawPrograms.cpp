// SPDX-License-Identifier: GPL-3.0-or-later
// A draw's programs (Draws.cpp): the stream's translated programs looked up by id, the modules the draw's pipeline
// takes (the fixed pipeline's or the translated ones, with the alpha test variant), and the visual sun direction
// taken from the sky's sun quad.

#include "replay/ReplayExecutor.hpp"

#include <cmath>
#include <format>

namespace wxl::vulkan::render::replay {

    void ReplayExecutor::NoteVisualSun(const cap::DrawRecord& draw, bool fixedVs, bool fixedPs) {
        // On stock maps without a retail skybox overrideSunPosition, DNInfo::m_light0.m_dir is the terrain shadow
        // light (clamped at ~22 deg elevation near sunset) rather than the visual sun disk drawn by DayNight::RenderSky.
        // Capture the exact world-space direction of the rendered sun quad (4-vert fixed-function sky strip at z~1.0)
        // so native sun_shafts align to the visual sun disk to 0.0 px.
        if (m_currentColorTex == 0 && (m_sceneTag & 0xFFu) == 0u && fixedVs && fixedPs && draw.primType == 4 &&
            draw.count == 4 && m_state.viewport[4] >= 0.99f && m_state.viewport[5] == 1.0f &&
            m_renderStates[gxconst::kRsTexture0].object != 0 && m_sceneHasCur && m_envHasCur &&
            !(m_envCur.flags & cap::kNativeEnvHasOverrideSun)) {
            const float* vm = m_state.xforms[10].m;
            const float* wv = m_sceneCur.view;
            const float  vx = vm[12], vy = vm[13], vz = vm[14];
            const float  wx = vx * wv[0] + vy * wv[1] + vz * wv[2];
            const float  wy = vx * wv[4] + vy * wv[5] + vz * wv[6];
            const float  wz = vx * wv[8] + vy * wv[9] + vz * wv[10];
            const float  len2 = wx * wx + wy * wy + wz * wz;
            if (std::isfinite(len2) && len2 > 1.0e-6f) {
                const float inv = 1.0f / std::sqrt(len2);
                const float dx = wx * inv, dy = wy * inv, dz = wz * inv;
                const float dot = dx * m_envCur.sunDir[0] + dy * m_envCur.sunDir[1] + dz * m_envCur.sunDir[2];
                if (dz > -0.15f && dot > 0.3f && (!m_hasVisualSunDir || dot > m_visualSunDot)) {
                    m_visualSunDir[0] = dx;
                    m_visualSunDir[1] = dy;
                    m_visualSunDir[2] = dz;
                    m_visualSunDot    = dot;
                    m_hasVisualSunDir = true;
                }
            }
        }
    }

    const TranslatedShader* ReplayExecutor::DrawProgram(uint64_t id, const char* stage) {
        auto it = m_shaders.find(id);
        if (it != m_shaders.end() && it->second.valid) return &it->second;
        m_report.drawsSkippedShader++;
        m_frameSkippedShader++;
        if (m_frameSkipNote.empty()) {
            m_frameSkipNote = std::format("{}={:#x} present={} valid={}", stage, id, it != m_shaders.end() ? 1 : 0,
                                          (it != m_shaders.end() && it->second.valid) ? 1 : 0);
        }
        return nullptr;
    }

    void ReplayExecutor::DrawModules(core::GraphicsPipelineDesc& desc, const TranslatedShader* vsProg,
                                     const TranslatedShader* psProg, const shaders::Dx9Push& push) const {
        // Each program's hash is taken once: Pipelines::Get does not hash the SPIR-V per draw.
        if (!vsProg) {
            static const auto     spv = legacy::Dx9FixedVertexProgram();
            static const uint64_t key = core::Pipelines::CodeKey(spv.data(), spv.size_bytes());
            desc.vertex         = { spv.data(), spv.size_bytes(), legacy::kDx9FixedVertexEntry };
            desc.vertex.codeKey = key;
        } else {
            desc.vertex         = { vsProg->translation.spirv.data(), vsProg->translation.spirv.size() * 4, "main" };
            desc.vertex.codeKey = vsProg->codeKey;
        }
        if (!psProg) {
            static const auto     spv = legacy::Dx9FixedPixelProgram();
            static const uint64_t key = core::Pipelines::CodeKey(spv.data(), spv.size_bytes());
            desc.fragment         = { spv.data(), spv.size_bytes(), legacy::kDx9FixedPixelEntry };
            desc.fragment.codeKey = key;
        } else {
            // Render.SwitchAlphaTestVariants: a draw whose alpha test is off takes the module without it.
            const bool noTest = m_alphaTestVariants && !psProg->noAlphaTest.spirv.empty() &&
                                !(push.fixedState[RENDER_DX9_FIXED_WORD_PIXEL] & RENDER_DX9_FIXED_ALPHA_TEST);
            const legacy::Dx9Translation& module = noTest ? psProg->noAlphaTest : psProg->translation;
            desc.fragment         = { module.spirv.data(), module.spirv.size() * 4, "main" };
            desc.fragment.codeKey = noTest ? psProg->noAlphaTestKey : psProg->codeKey;
        }
    }

} // namespace wxl::vulkan::render::replay
