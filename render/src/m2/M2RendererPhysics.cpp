/// Per-slot PFDC physics state management and Follow-parent skeleton bone-CRC mapping for M2Renderer.

#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <algorithm>
#include <cstring>

namespace wxl::vulkan::render::m2 {

    namespace {

        /// Returns the active bone span for a loaded GpuM2Model (external skeleton if present, else inline M2 bones).
        std::span<const vulkan::m2::M2Bone> ActiveBonesOf(const GpuM2Model& model) noexcept {
            if (model.hasSkeleton && !model.skeleton.bones.empty()) {
                return model.skeleton.bones;
            }
            return model.cpuModel.bones;
        }

    } // namespace

    animation::PhysicsInstanceState* M2Renderer::PreparePhysicsState(uint32_t slotId,
                                                                     uint32_t animTimeMs,
                                                                     float& outDtSec) {
        PhysicsSlotState& ps = m_physicsStates[slotId];
        if (!ps.hasLastTime) {
            ps.lastAnimTimeMs = animTimeMs;
            ps.hasLastTime    = true;
            outDtSec          = 0.0f;
        } else {
            const uint32_t deltaMs = animTimeMs - ps.lastAnimTimeMs;
            ps.lastAnimTimeMs      = animTimeMs;
            if (deltaMs == 0u || deltaMs > 250u) {
                if (deltaMs > 1000u) {
                    ps.sim.Reset();
                }
                outDtSec = 0.0f;
            } else {
                outDtSec = static_cast<float>(deltaMs) * 0.001f;
            }
        }
        return &ps.sim;
    }

    void M2Renderer::EvictPhysicsSlot(uint32_t slotId) noexcept {
        m_physicsStates.erase(slotId);
    }

    void M2Renderer::ClearPhysicsStates() noexcept {
        m_physicsStates.clear();
        m_followBoneMaps.clear();
        m_followParentMatIdx.clear();
        m_usedFollowParentMats = 0u;
        m_followChildMats.clear();
        m_followJobs.clear();
        m_slotFollowBoneOff.clear();
        m_followBoneArena.clear();
    }

    const std::vector<int32_t>& M2Renderer::GetOrBuildFollowBoneMap(const GpuM2Model& childModel,
                                                                    const GpuM2Model& parentModel) {
        const FollowMapKey key{ childModel.modelKey, parentModel.modelKey };
        if (auto it = m_followBoneMaps.find(key); it != m_followBoneMaps.end()) {
            return it->second;
        }

        const std::span<const vulkan::m2::M2Bone> childBones  = ActiveBonesOf(childModel);
        const std::span<const vulkan::m2::M2Bone> parentBones = ActiveBonesOf(parentModel);
        const uint32_t                        childCount  = static_cast<uint32_t>(childBones.size());
        const uint32_t                        parentCount = static_cast<uint32_t>(parentBones.size());

        ankerl::unordered_dense::map<uint32_t, int32_t> parentByCrc;
        parentByCrc.reserve(parentCount);
        for (uint32_t p = 0u; p < parentCount; ++p) {
            if (parentBones[p].boneNameCRC != 0u) {
                parentByCrc.try_emplace(parentBones[p].boneNameCRC, static_cast<int32_t>(p));
            }
        }

        std::vector<int32_t> map(childCount, -1);
        for (uint32_t c = 0u; c < childCount; ++c) {
            const uint32_t crc = childBones[c].boneNameCRC;
            if (crc != 0u) {
                if (auto pIt = parentByCrc.find(crc); pIt != parentByCrc.end()) {
                    map[c] = pIt->second;
                }
            }
        }

        // Fallback for unnamed helper bones: inherit the nearest matched ancestor's parent bone index.
        for (uint32_t c = 0u; c < childCount; ++c) {
            if (map[c] >= 0) {
                continue;
            }
            int32_t cur = childBones[c].parentBone;
            for (uint32_t hops = 0u; hops < childCount && cur >= 0 && static_cast<uint32_t>(cur) < childCount; ++hops) {
                if (map[static_cast<uint32_t>(cur)] >= 0) {
                    map[c] = map[static_cast<uint32_t>(cur)];
                    break;
                }
                const int16_t next = childBones[static_cast<uint32_t>(cur)].parentBone;
                if (next == cur) {
                    break;
                }
                cur = next;
            }
            if (map[c] < 0 && parentCount > 0u) {
                map[c] = 0;
            }
        }

        auto [insIt, ok] = m_followBoneMaps.emplace(key, std::move(map));
        return insIt->second;
    }

    uint32_t M2Renderer::EvaluateFollowChildren(const M2DrawContext& ctx,
                                                uint32_t baseBoneOffset,
                                                const animation::WindParams& wind) {
        m_followBoneArena.clear();
        m_slotFollowBoneOff.clear();
        if (m_followJobs.empty()) {
            return 0u;
        }

        for (const FollowChildJob& fj : m_followJobs) {
            if (!fj.childModel || !fj.parentModel || fj.boneCount == 0u) {
                continue;
            }
            const auto pmIt = m_followParentMatIdx.find(fj.parentSlotId);
            if (pmIt == m_followParentMatIdx.end() || m_followParentMatPool[pmIt->second].empty()) {
                continue;
            }
            const std::vector<animation::Mat4>& parentMats = m_followParentMatPool[pmIt->second];
            const std::vector<int32_t>&         boneMap    = GetOrBuildFollowBoneMap(*fj.childModel, *fj.parentModel);

            m_followChildMats.resize(fj.boneCount);
            const uint32_t localStart = static_cast<uint32_t>(m_followBoneArena.size());
            m_followBoneArena.resize(static_cast<size_t>(localStart) + fj.boneCount);
            animation::BoneMat3x4* dst = m_followBoneArena.data() + localStart;

            for (uint32_t c = 0u; c < fj.boneCount; ++c) {
                const int32_t pIdx = (c < boneMap.size()) ? boneMap[c] : -1;
                if (pIdx >= 0 && static_cast<size_t>(pIdx) < parentMats.size()) {
                    m_followChildMats[c] = parentMats[static_cast<size_t>(pIdx)];
                } else {
                    m_followChildMats[c] = animation::Mat4::Identity();
                }
                dst[c] = animation::PackBone3x4(m_followChildMats[c]);
            }

            // Simulate PFDC physics on Follow collections (e.g. skinned 3D capes) after copying parent pose.
            if (fj.childModel->physicsRig.valid && fj.slotId < m_slots.size()) {
                float                            dtSec = 0.0f;
                animation::PhysicsInstanceState* phys  = PreparePhysicsState(fj.slotId, ctx.animTimeMs, dtSec);
                const InstanceSlot&              slot  = m_slots[fj.slotId];
                const animation::Mat4            world = animation::UnpackMat3x4(slot.worldRow0, slot.worldRow1, slot.worldRow2);
                animation::StepPhysics(fj.childModel->physicsRig, ActiveBonesOf(*fj.childModel),
                                       *phys, dtSec, wind, world, m_followChildMats,
                                       std::span<animation::BoneMat3x4>(dst, fj.boneCount));
            }

            m_slotFollowBoneOff.emplace(fj.slotId, baseBoneOffset + localStart);
        }

        return static_cast<uint32_t>(m_followBoneArena.size());
    }

} // namespace wxl::vulkan::render::m2
