/// Per-pass animated M2Color, M2TextureWeight, and M2TextureTransform GPU material evaluation for M2Renderer.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"
#include "m2/M2RendererInternal.hpp"
#include "wxl/vulkan/animation/M2MaterialEval.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    using namespace detail;

    namespace {

        /// Returns true if @p tint equals neutral diffuse (1,1,1) and emissive (0,0,0).
        bool IsNeutralTint(const M2InstanceModelTint& tint) noexcept {
            return std::fabs(tint.diffuse[0] - 1.0f) <= 1.0e-4f &&
                   std::fabs(tint.diffuse[1] - 1.0f) <= 1.0e-4f &&
                   std::fabs(tint.diffuse[2] - 1.0f) <= 1.0e-4f &&
                   std::fabs(tint.emissive[0]) <= 1.0e-4f &&
                   std::fabs(tint.emissive[1]) <= 1.0e-4f &&
                   std::fabs(tint.emissive[2]) <= 1.0e-4f;
        }

        inline uint64_t MakeSlotLodKey(uint32_t slotId, uint8_t lodIdx) noexcept {
            return (static_cast<uint64_t>(slotId) << 8u) | static_cast<uint64_t>(lodIdx);
        }

        /// Builds an AnimSampleState for evaluating material tracks on @p slotId.
        animation::AnimSampleState BuildMaterialSampleState(
            const M2DrawContext& ctx,
            const M2InstanceAnimState* animOverride,
            const GpuM2Model& model,
            M2AssetCache* cache) noexcept {
            animation::AnimSampleState st{};
            if (animOverride) {
                st.seqIndex     = animOverride->seqIndex;
                st.timeMs       = EffectiveAnimTimeMs(*animOverride, ctx.animTimeMs);
                st.prevSeqIndex = animOverride->prevSeqIndex;
                st.prevTimeMs   = animOverride->prevTimeMs;
                st.blendWeight  = animOverride->blendWeight;
                st.globalTimeMs = ctx.animTimeMs;
                st.loopSequence = animOverride->loopSequence;
            } else {
                st.seqIndex     = 0u;
                st.timeMs       = ctx.animTimeMs;
                st.globalTimeMs = ctx.animTimeMs;
                st.loopSequence = true;
            }
            if (cache) {
                st.currAnim = cache->GetOrRequestModelAnim(model.modelKey, st.seqIndex, ctx.frameSerial);
                if (st.blendWeight > 0.0f) {
                    st.prevAnim = cache->GetOrRequestModelAnim(model.modelKey, st.prevSeqIndex, ctx.frameSerial);
                }
            }
            return st;
        }

    } // namespace

    void M2Renderer::UpsertModelTints(std::span<const wxl::host::capture::NativeM2ModelTintRecord> records) {
        for (const wxl::host::capture::NativeM2ModelTintRecord& rec : records) {
            if (rec.slotId >= kMaxSlots) {
                continue;
            }
            if ((rec.flags & wxl::host::capture::kNativeM2TintClear) != 0u) {
                ClearInstanceModelTint(rec.slotId);
                continue;
            }
            M2InstanceModelTint tint{};
            for (int c = 0; c < 3; ++c) {
                tint.diffuse[c]  = std::isfinite(rec.diffuse[c]) ? (std::max)(0.0f, rec.diffuse[c]) : 1.0f;
                tint.emissive[c] = std::isfinite(rec.emissive[c]) ? (std::max)(0.0f, rec.emissive[c]) : 0.0f;
            }
            SetInstanceModelTint(rec.slotId, tint);
        }
    }

    void M2Renderer::SetInstanceModelTint(uint32_t slotId, const M2InstanceModelTint& tint) {
        if (slotId >= kMaxSlots) {
            return;
        }
        M2InstanceModelTint clean{};
        for (int c = 0; c < 3; ++c) {
            clean.diffuse[c]  = std::isfinite(tint.diffuse[c]) ? (std::max)(0.0f, tint.diffuse[c]) : 1.0f;
            clean.emissive[c] = std::isfinite(tint.emissive[c]) ? (std::max)(0.0f, tint.emissive[c]) : 0.0f;
        }
        if (IsNeutralTint(clean)) {
            m_modelTints.erase(slotId);
            return;
        }
        m_modelTints[slotId] = clean;
    }

    void M2Renderer::ClearInstanceModelTint(uint32_t slotId) noexcept {
        m_modelTints.erase(slotId);
    }

    uint32_t M2Renderer::EvaluatePassMaterials(uint32_t usedGroups,
                                               const M2DrawContext& ctx,
                                               uint32_t baseMaterialOffset) {
        m_passMaterialData.clear();
        m_slotLodMatBase.clear();
        m_slotLodMatLocal.clear();
        m_slotLodHasHiddenOpaque.clear();

        constexpr uint32_t kFloatsPerMaterial = sizeof(M2GpuMaterialState) / sizeof(float);
        static_assert(kFloatsPerMaterial == 24u);

        const bool anyModelTints = !m_modelTints.empty();
        uint32_t   totalMaterials = 0u;
        for (uint32_t g = 0u; g < usedGroups; ++g) {
            const ModelGroup& group = m_groups[g];
            const GpuM2Model* model = group.model;
            if (!model || group.lodIndex >= model->lods.size() || group.entries.empty()) {
                continue;
            }
            const GpuM2SkinLod& lod           = model->lods[group.lodIndex];
            const uint32_t      batchMatCount = static_cast<uint32_t>(lod.animatedMaterials.size());
            if (batchMatCount == 0u && !anyModelTints) {
                continue;
            }

            for (const GroupEntry& ge : group.entries) {
                const uint64_t key = MakeSlotLodKey(ge.slotId, group.lodIndex);
                if (m_slotLodMatBase.contains(key)) {
                    continue;
                }

                const M2InstanceModelTint* tintPtr = nullptr;
                if (anyModelTints) {
                    if (const auto tIt = m_modelTints.find(ge.slotId); tIt != m_modelTints.end()) {
                        tintPtr = &tIt->second;
                    }
                }
                if (batchMatCount == 0u && !tintPtr) {
                    continue;
                }

                // Slot 0 stores the per-instance base model tint; slots 1..batchMatCount store animated batches.
                const uint32_t slotCount  = 1u + batchMatCount;
                const uint32_t localBase  = totalMaterials;
                const uint32_t globalBase = baseMaterialOffset + localBase;
                m_passMaterialData.resize(static_cast<size_t>(localBase + slotCount) * kFloatsPerMaterial);

                const float difR = tintPtr ? tintPtr->diffuse[0] : 1.0f;
                const float difG = tintPtr ? tintPtr->diffuse[1] : 1.0f;
                const float difB = tintPtr ? tintPtr->diffuse[2] : 1.0f;
                const float emiR = tintPtr ? tintPtr->emissive[0] : 0.0f;
                const float emiG = tintPtr ? tintPtr->emissive[1] : 0.0f;
                const float emiB = tintPtr ? tintPtr->emissive[2] : 0.0f;

                M2GpuMaterialState baseMat{};
                baseMat.colorTint[0] = difR;
                baseMat.colorTint[1] = difG;
                baseMat.colorTint[2] = difB;
                baseMat.colorTint[3] = 1.0f;
                baseMat.emissive[0]  = emiR;
                baseMat.emissive[1]  = emiG;
                baseMat.emissive[2]  = emiB;
                baseMat.emissive[3]  = 0.0f;
                std::memcpy(m_passMaterialData.data() + static_cast<size_t>(localBase) * kFloatsPerMaterial,
                            &baseMat, sizeof(baseMat));

                bool anyHiddenOpaque = false;
                if (batchMatCount > 0u) {
                    const auto                 ovIt    = m_animOverrides.find(ge.slotId);
                    const M2InstanceAnimState* ovPtr   = (ovIt != m_animOverrides.end()) ? &ovIt->second : nullptr;
                    const animation::AnimSampleState sample = BuildMaterialSampleState(ctx, ovPtr, *model, m_cache);

                    for (uint32_t mIdx = 0u; mIdx < batchMatCount; ++mIdx) {
                        const GpuM2AnimatedBatchRef& ref = lod.animatedMaterials[mIdx];
                        M2GpuMaterialState           mat{};

                        float rgb[3]     = { 1.0f, 1.0f, 1.0f };
                        float colorAlpha = 1.0f;
                        if (ref.colorIndex != 0xFFFFu) {
                            animation::EvaluateColorTrack(model->cpuModel, ref.colorIndex, sample, rgb, colorAlpha);
                        }
                        float texWeight = 1.0f;
                        if (ref.transparencyIndex != 0xFFFFu) {
                            texWeight = animation::EvaluateTextureWeight(model->cpuModel, ref.transparencyIndex, sample);
                        }

                        mat.colorTint[0] = rgb[0] * difR;
                        mat.colorTint[1] = rgb[1] * difG;
                        mat.colorTint[2] = rgb[2] * difB;
                        mat.colorTint[3] = colorAlpha * texWeight;
                        mat.emissive[0]  = emiR;
                        mat.emissive[1]  = emiG;
                        mat.emissive[2]  = emiB;
                        mat.emissive[3]  = 0.0f;

                        if (ref.texTransform0 != 0xFFFFu) {
                            animation::EvaluateTextureTransform(model->cpuModel, ref.texTransform0, sample,
                                                                mat.uv0Row0, mat.uv0Row1);
                        }
                        if (ref.texTransform1 != 0xFFFFu) {
                            animation::EvaluateTextureTransform(model->cpuModel, ref.texTransform1, sample,
                                                                mat.uv1Row0, mat.uv1Row1);
                        }

                        if (ref.isOpaque != 0u && mat.colorTint[3] <= 1.0e-4f) {
                            anyHiddenOpaque = true;
                        }

                        float* dst = m_passMaterialData.data() +
                                     static_cast<size_t>(localBase + 1u + mIdx) * kFloatsPerMaterial;
                        std::memcpy(dst, &mat, sizeof(mat));
                    }
                }

                m_slotLodMatBase.emplace(key, globalBase);
                m_slotLodMatLocal.emplace(key, localBase);
                if (anyHiddenOpaque) {
                    m_slotLodHasHiddenOpaque.insert(key);
                }
                totalMaterials += slotCount;
            }
        }

        return totalMaterials;
    }

} // namespace wxl::vulkan::render::m2
