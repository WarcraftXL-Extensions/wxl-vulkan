/// Unlimited-bone M2 skeleton hierarchy solver implementation.

#include "wxl/vulkan/animation/M2SkeletonSolver.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace wxl::vulkan::animation {

    namespace {

        Mat4 FilterParentMatrix(const Mat4& parentMat, uint32_t boneFlags) noexcept {
            const uint32_t mask = boneFlags & (M2BoneFlag::IgnoreParentTranslate |
                                               M2BoneFlag::IgnoreParentScale |
                                               M2BoneFlag::IgnoreParentRotation);
            if (mask == 0u) {
                return parentMat;
            }

            const Vec3 r0{ parentMat.m[0], parentMat.m[1], parentMat.m[2] };
            const Vec3 r1{ parentMat.m[4], parentMat.m[5], parentMat.m[6] };
            const Vec3 r2{ parentMat.m[8], parentMat.m[9], parentMat.m[10] };

            float sx = Length(r0);
            float sy = Length(r1);
            float sz = Length(r2);

            Vec3 u0 = (sx > 1.0e-6f) ? (r0 * (1.0f / sx)) : Vec3{ 1.0f, 0.0f, 0.0f };
            Vec3 u1 = (sy > 1.0e-6f) ? (r1 * (1.0f / sy)) : Vec3{ 0.0f, 1.0f, 0.0f };
            Vec3 u2 = (sz > 1.0e-6f) ? (r2 * (1.0f / sz)) : Vec3{ 0.0f, 0.0f, 1.0f };

            if ((mask & M2BoneFlag::IgnoreParentRotation) != 0u) {
                u0 = { 1.0f, 0.0f, 0.0f };
                u1 = { 0.0f, 1.0f, 0.0f };
                u2 = { 0.0f, 0.0f, 1.0f };
            }
            if ((mask & M2BoneFlag::IgnoreParentScale) != 0u) {
                sx = 1.0f;
                sy = 1.0f;
                sz = 1.0f;
            }

            Mat4 out = Mat4::Identity();
            out.m[0] = u0.x * sx; out.m[1] = u0.y * sx; out.m[2]  = u0.z * sx;
            out.m[4] = u1.x * sy; out.m[5] = u1.y * sy; out.m[6]  = u1.z * sy;
            out.m[8] = u2.x * sz; out.m[9] = u2.y * sz; out.m[10] = u2.z * sz;
            if ((mask & M2BoneFlag::IgnoreParentTranslate) == 0u) {
                out.m[12] = parentMat.m[12];
                out.m[13] = parentMat.m[13];
                out.m[14] = parentMat.m[14];
            }
            return out;
        }

        struct CameraModelBasis {
            Vec3 pos{};
            Vec3 right{ 1.0f, 0.0f, 0.0f };
            Vec3 up{ 0.0f, 0.0f, 1.0f };
            Vec3 forward{ 0.0f, 1.0f, 0.0f };
            bool computed = false;
        };

        void EnsureCameraModelBasis(const SkeletonEvalInput& in, CameraModelBasis& basis) noexcept {
            if (basis.computed) {
                return;
            }
            const Mat4 invWorld = InvertRigidOrAffine(in.instanceWorld);
            basis.pos           = TransformPoint(invWorld, { in.cameraPos[0], in.cameraPos[1], in.cameraPos[2] });
            basis.right         = Normalize(TransformVec(invWorld, { in.cameraRight[0], in.cameraRight[1], in.cameraRight[2] }),
                                            { 1.0f, 0.0f, 0.0f });
            basis.up            = Normalize(TransformVec(invWorld, { in.cameraUp[0], in.cameraUp[1], in.cameraUp[2] }),
                                            { 0.0f, 0.0f, 1.0f });
            basis.forward       = Normalize(TransformVec(invWorld, { in.cameraForward[0], in.cameraForward[1], in.cameraForward[2] }),
                                            { 0.0f, 1.0f, 0.0f });
            basis.computed      = true;
        }

        void ApplyBillboard(Mat4& modelMat,
                            Vec3 pivot,
                            uint32_t flags,
                            const CameraModelBasis& cam) noexcept {
            const Vec3 bonePos = TransformPoint(modelMat, pivot);
            const Vec3 r0{ modelMat.m[0], modelMat.m[1], modelMat.m[2] };
            const Vec3 r1{ modelMat.m[4], modelMat.m[5], modelMat.m[6] };
            const Vec3 r2{ modelMat.m[8], modelMat.m[9], modelMat.m[10] };
            const float sx = (LengthSq(r0) > 1.0e-12f) ? Length(r0) : 1.0f;
            const float sy = (LengthSq(r1) > 1.0e-12f) ? Length(r1) : 1.0f;
            const float sz = (LengthSq(r2) > 1.0e-12f) ? Length(r2) : 1.0f;

            Vec3 toCam = cam.pos - bonePos;
            if (LengthSq(toCam) < 1.0e-10f) {
                toCam = -cam.forward;
            }
            toCam = Normalize(toCam, { 1.0f, 0.0f, 0.0f });

            Vec3 axisX{ 1.0f, 0.0f, 0.0f };
            Vec3 axisY{ 0.0f, 1.0f, 0.0f };
            Vec3 axisZ{ 0.0f, 0.0f, 1.0f };

            if ((flags & M2BoneFlag::SphericalBillboard) != 0u) {
                axisX = toCam;
                axisY = Normalize(Cross(cam.up, axisX), cam.right);
                axisZ = Normalize(Cross(axisX, axisY), cam.up);
            } else if ((flags & M2BoneFlag::CylindricalBillboardLockZ) != 0u) {
                axisZ      = Normalize(r2, { 0.0f, 0.0f, 1.0f });
                Vec3 projX = toCam - axisZ * Dot(toCam, axisZ);
                axisX      = Normalize(projX, Normalize(r0, { 1.0f, 0.0f, 0.0f }));
                axisY      = Normalize(Cross(axisZ, axisX), { 0.0f, 1.0f, 0.0f });
            } else if ((flags & M2BoneFlag::CylindricalBillboardLockY) != 0u) {
                axisY      = Normalize(r1, { 0.0f, 1.0f, 0.0f });
                Vec3 projX = toCam - axisY * Dot(toCam, axisY);
                axisX      = Normalize(projX, Normalize(r0, { 1.0f, 0.0f, 0.0f }));
                axisZ      = Normalize(Cross(axisX, axisY), { 0.0f, 0.0f, 1.0f });
            } else if ((flags & M2BoneFlag::CylindricalBillboardLockX) != 0u) {
                axisX      = Normalize(r0, { 1.0f, 0.0f, 0.0f });
                Vec3 projZ = cam.up - axisX * Dot(cam.up, axisX);
                axisZ      = Normalize(projZ, Normalize(r2, { 0.0f, 0.0f, 1.0f }));
                axisY      = Normalize(Cross(axisZ, axisX), { 0.0f, 1.0f, 0.0f });
            }

            Mat4 bb = Mat4::Identity();
            bb.m[0] = axisX.x * sx; bb.m[1] = axisX.y * sx; bb.m[2]  = axisX.z * sx;
            bb.m[4] = axisY.x * sy; bb.m[5] = axisY.y * sy; bb.m[6]  = axisY.z * sy;
            bb.m[8] = axisZ.x * sz; bb.m[9] = axisZ.y * sz; bb.m[10] = axisZ.z * sz;

            const Vec3 rotPivot = TransformVec(bb, pivot);
            bb.m[12] = bonePos.x - rotPivot.x;
            bb.m[13] = bonePos.y - rotPivot.y;
            bb.m[14] = bonePos.z - rotPivot.z;
            modelMat = bb;
        }

        Quat ComputeWindSwayQuat(const SkeletonEvalInput& in,
                                 const m2::M2Bone& bone,
                                 uint32_t boneIdx,
                                 Vec3 windAxisModel) noexcept {
            const float strength = std::clamp(in.wind.strength, 0.0f, 2.0f);
            if (strength <= 1.0e-5f) {
                return Quat::Identity();
            }
            const float worldPhase = in.instanceWorld.m[12] * 0.17f + in.instanceWorld.m[13] * 0.23f + in.wind.gustPhase;
            const float heightAmp  = std::clamp(std::fabs(bone.pivot[2]) * 0.25f + 0.15f, 0.15f, 1.0f);
            const float phase      = in.wind.timeSec * 2.1f + worldPhase + static_cast<float>(boneIdx) * 0.43f;
            const float gust       = 0.65f * std::sin(phase) + 0.35f * std::sin(phase * 1.73f + 0.8f);
            const float angleRad   = std::clamp(gust * strength * heightAmp * 0.18f, -0.35f, 0.35f);
            return QuatFromAxisAngle(windAxisModel, angleRad);
        }

        const BoneOverride* FindOverride(std::span<const BoneOverride> overrides, uint32_t boneIdx) noexcept {
            for (const BoneOverride& ov : overrides) {
                if (ov.boneIndex == boneIdx) {
                    return &ov;
                }
            }
            return nullptr;
        }

    } // namespace

    uint32_t ActiveBoneCount(const m2::M2ModelData* model,
                             const m2::M2SkeletonData* skeleton) noexcept {
        if (skeleton && !skeleton->bones.empty()) {
            return static_cast<uint32_t>(skeleton->bones.size());
        }
        if (model && !model->bones.empty()) {
            return static_cast<uint32_t>(model->bones.size());
        }
        return 0u;
    }

    uint32_t EvaluateSkeleton(const SkeletonEvalInput& in,
                              std::span<Mat4> outModelMats,
                              std::span<BoneMat3x4> outGpuBones) noexcept {
        const bool useSkel = (in.skeleton != nullptr && !in.skeleton->bones.empty());
        if (!useSkel && (!in.model || in.model->bones.empty())) {
            return 0u;
        }

        const std::span<const m2::M2Bone>     bones      = useSkel ? std::span<const m2::M2Bone>(in.skeleton->bones)
                                                                       : std::span<const m2::M2Bone>(in.model->bones);
        const std::span<const m2::M2Sequence> sequences  = useSkel ? std::span<const m2::M2Sequence>(in.skeleton->sequences)
                                                                       : std::span<const m2::M2Sequence>(in.model->sequences);
        const std::span<const uint32_t>           globalSeqs = useSkel ? std::span<const uint32_t>(in.skeleton->globalSequences)
                                                                       : std::span<const uint32_t>(in.model->globalSequences);
        const m2::M2TrackPool&                trackPool  = useSkel ? in.skeleton->tracks : in.model->tracks;

        const uint32_t boneCount = static_cast<uint32_t>(bones.size());
        if (boneCount == 0u) {
            return 0u;
        }

        // Resolve sequence aliases and wrap looping timestamps once per skeleton.
        auto prepareSample = [&](AnimSampleState s) noexcept -> AnimSampleState {
            s.seqIndex = ResolveSequenceIndex(sequences, s.seqIndex);
            if (s.loopSequence && s.seqIndex < sequences.size() && sequences[s.seqIndex].duration > 0u) {
                s.timeMs %= sequences[s.seqIndex].duration;
            }
            if (s.blendWeight > 0.0f) {
                s.prevSeqIndex = ResolveSequenceIndex(sequences, s.prevSeqIndex);
                if (s.loopSequence && s.prevSeqIndex < sequences.size() && sequences[s.prevSeqIndex].duration > 0u) {
                    s.prevTimeMs %= sequences[s.prevSeqIndex].duration;
                }
            }
            return s;
        };
        const AnimSampleState sample = prepareSample(in.anim);
        const AnimSampleState sample2 = in.hasSecondaryAnim ? prepareSample(in.secondaryAnim) : AnimSampleState{};

        // Fallback scratch storage when caller didn't pass outModelMats (stack buffer for <= 256 bones).
        Mat4              stackMats[256];
        std::vector<Mat4> heapMats;
        std::span<Mat4>   mats = outModelMats;
        if (mats.size() < boneCount) {
            if (boneCount <= 256u) {
                mats = std::span<Mat4>(stackMats, boneCount);
            } else {
                heapMats.resize(boneCount);
                mats = heapMats;
            }
        }

        // Precompute wind sway axis in model space if wind is enabled.
        Vec3 windAxisModel{ 0.0f, 1.0f, 0.0f };
        const bool windActive = in.enableWindSway && in.wind.strength > 1.0e-5f;
        if (windActive) {
            const Mat4 invWorld     = InvertRigidOrAffine(in.instanceWorld);
            const Vec3 windDirWorld = Normalize({ in.wind.dir[0], in.wind.dir[1], in.wind.dir[2] }, { 1.0f, 0.0f, 0.0f });
            const Vec3 windDirModel = Normalize(TransformVec(invWorld, windDirWorld), { 1.0f, 0.0f, 0.0f });
            windAxisModel           = Normalize(Cross({ 0.0f, 0.0f, 1.0f }, windDirModel), { 0.0f, 1.0f, 0.0f });
        }

        CameraModelBasis camBasis;

        auto evalBone = [&](uint32_t i) noexcept {
            const m2::M2Bone& bone = bones[i];
            const BoneOverride*   ov   = in.overrides.empty() ? nullptr : FindOverride(in.overrides, i);
            if (ov && ov->replace) {
                mats[i] = ov->transform;
                return;
            }

            const Vec3 pivot{ bone.pivot[0], bone.pivot[1], bone.pivot[2] };
            const bool hasTracks = (bone.translation.seqRangeCount > 0u) ||
                                   (bone.rotation.seqRangeCount > 0u) ||
                                   (bone.scale.seqRangeCount > 0u);

            Vec3 T{ 0.0f, 0.0f, 0.0f };
            Quat R = Quat::Identity();
            Vec3 S{ 1.0f, 1.0f, 1.0f };

            if (hasTracks) {
                const bool useSecondary =
                    in.hasSecondaryAnim && i < 256u && ((in.secondaryBoneMask[i >> 6u] & (1ull << (i & 63u))) != 0ull);
                const AnimSampleState& boneSample = useSecondary ? sample2 : sample;
                T = EvalTrackVec3(bone.translation, trackPool, globalSeqs, boneSample, T);
                R = EvalTrackCompQuat(bone.rotation, trackPool, globalSeqs, boneSample, R);
                S = EvalTrackVec3(bone.scale, trackPool, globalSeqs, boneSample, S);
            }
            if (windActive && bone.parentBone >= 0 && (bone.flags & M2BoneFlag::Transformed) != 0u) {
                R = MulQuat(R, ComputeWindSwayQuat(in, bone, i, windAxisModel));
            }

            const Mat4* procOpt = (ov && !ov->replace) ? &ov->transform : nullptr;
            const bool  isIdent = !hasTracks && !windActive && !procOpt;
            Mat4        local   = isIdent ? Mat4::Identity() : ComposeBoneLocal(pivot, T, R, S, procOpt);

            if (bone.parentBone >= 0 && static_cast<uint32_t>(bone.parentBone) < boneCount &&
                static_cast<uint32_t>(bone.parentBone) != i) {
                const Mat4 effParent = FilterParentMatrix(mats[static_cast<uint32_t>(bone.parentBone)], bone.flags);
                mats[i]              = isIdent ? effParent : MulMat4(local, effParent);
            } else {
                mats[i] = local;
            }

            if ((bone.flags & M2BoneFlag::BillboardMask) != 0u) {
                EnsureCameraModelBasis(in, camBasis);
                ApplyBillboard(mats[i], pivot, bone.flags, camBasis);
            }
        };

        // Fast linear check: 99.9% of WoW skeletons have parentBone < i.
        bool isTopoSorted = true;
        for (uint32_t i = 0u; i < boneCount; ++i) {
            if (bones[i].parentBone >= static_cast<int32_t>(i)) {
                isTopoSorted = false;
                break;
            }
        }

        if (isTopoSorted) {
            for (uint32_t i = 0u; i < boneCount; ++i) {
                evalBone(i);
            }
        } else {
            // Safe memoized topological traversal with cycle guard for arbitrary parent order.
            uint8_t              stackState[256] = {};
            std::vector<uint8_t> heapState;
            uint8_t*             state = stackState;
            if (boneCount > 256u) {
                heapState.assign(boneCount, 0u);
                state = heapState.data();
            }

            auto visit = [&](auto&& self, uint32_t idx) noexcept -> void {
                if (state[idx] == 2u) {
                    return;
                }
                if (state[idx] == 1u) {
                    // Cycle broken cleanly with Identity.
                    mats[idx] = Mat4::Identity();
                    return;
                }
                state[idx] = 1u;
                const int16_t p = bones[idx].parentBone;
                if (p >= 0 && static_cast<uint32_t>(p) < boneCount && static_cast<uint32_t>(p) != idx) {
                    self(self, static_cast<uint32_t>(p));
                }
                evalBone(idx);
                state[idx] = 2u;
            };

            for (uint32_t i = 0u; i < boneCount; ++i) {
                if (state[i] == 0u) {
                    visit(visit, i);
                }
            }
        }

        const uint32_t packCount = static_cast<uint32_t>((std::min)(static_cast<size_t>(boneCount), outGpuBones.size()));
        for (uint32_t i = 0u; i < packCount; ++i) {
            outGpuBones[i] = PackBone3x4(mats[i]);
        }
        return boneCount;
    }

} // namespace wxl::vulkan::animation
