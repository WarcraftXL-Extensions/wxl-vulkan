/// PFDC physics chunk parser and lightweight XPBD/pendulum chain solver implementation.

#include "wxl/vulkan/animation/M2PhysicsSolver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace wxl::vulkan::animation {

    namespace {

        constexpr uint32_t MakeTag(char a, char b, char c, char d) noexcept {
            return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
        }

        // WoW .phys / PFDC uses reversed 4CC tags on disk (e.g. 'SYHP', '4YDB', '2PHS', 'SPAC', 'NIOJ', '2JHS', '3JLW').
        // Accept both reversed and forward forms for tool compatibility.
        inline constexpr uint32_t kTagSYHP = MakeTag('S', 'Y', 'H', 'P');
        inline constexpr uint32_t kTagPHYS = MakeTag('P', 'H', 'Y', 'S');
        inline constexpr uint32_t kTagPHYV = MakeTag('P', 'H', 'Y', 'V');
        inline constexpr uint32_t kTagVHYP = MakeTag('V', 'H', 'Y', 'P');
        inline constexpr uint32_t kTag4YDB = MakeTag('4', 'Y', 'D', 'B');
        inline constexpr uint32_t kTagBDY4 = MakeTag('B', 'D', 'Y', '4');
        inline constexpr uint32_t kTag2PHS = MakeTag('2', 'P', 'H', 'S');
        inline constexpr uint32_t kTagSHP2 = MakeTag('S', 'H', 'P', '2');
        inline constexpr uint32_t kTagSPAC = MakeTag('S', 'P', 'A', 'C');
        inline constexpr uint32_t kTagCAPS = MakeTag('C', 'A', 'P', 'S');
        inline constexpr uint32_t kTagNIOJ = MakeTag('N', 'I', 'O', 'J');
        inline constexpr uint32_t kTagJOIN = MakeTag('J', 'O', 'I', 'N');
        inline constexpr uint32_t kTag2JHS = MakeTag('2', 'J', 'H', 'S');
        inline constexpr uint32_t kTagSHJ2 = MakeTag('S', 'H', 'J', '2');
        inline constexpr uint32_t kTag3JLW = MakeTag('3', 'J', 'L', 'W');
        inline constexpr uint32_t kTagWLJ3 = MakeTag('W', 'L', 'J', '3');

        uint16_t RdU16(std::span<const uint8_t> b, size_t at) noexcept {
            uint16_t v = 0u;
            std::memcpy(&v, b.data() + at, 2u);
            return v;
        }

        uint32_t RdU32(std::span<const uint8_t> b, size_t at) noexcept {
            uint32_t v = 0u;
            std::memcpy(&v, b.data() + at, 4u);
            return v;
        }

        float RdF32(std::span<const uint8_t> b, size_t at) noexcept {
            float v = 0.0f;
            std::memcpy(&v, b.data() + at, 4u);
            return v;
        }

        /// Computes shortest-arc quaternion rotating unit vector @p from to unit vector @p to.
        Quat QuatFromTwoUnitVecs(Vec3 from, Vec3 to) noexcept {
            const float d = std::clamp(Dot(from, to), -1.0f, 1.0f);
            if (d > 0.99999f) {
                return Quat::Identity();
            }
            if (d < -0.99999f) {
                Vec3 ortho = Cross({ 1.0f, 0.0f, 0.0f }, from);
                if (LengthSq(ortho) < 1.0e-6f) {
                    ortho = Cross({ 0.0f, 1.0f, 0.0f }, from);
                }
                return QuatFromAxisAngle(Normalize(ortho), 3.14159265f);
            }
            const Vec3 c = Cross(from, to);
            return Normalize({ c.x, c.y, c.z, 1.0f + d });
        }

        /// Clamps unit direction @p dir within @p maxAngleRad of unit @p refDir.
        Vec3 ClampDirectionToCone(Vec3 dir, Vec3 refDir, float maxAngleRad) noexcept {
            const float cosMax = std::cos(std::clamp(maxAngleRad, 0.01f, 3.13f));
            const float cosCur = std::clamp(Dot(dir, refDir), -1.0f, 1.0f);
            if (cosCur >= cosMax) {
                return dir;
            }
            Vec3 tangent = dir - refDir * cosCur;
            if (LengthSq(tangent) < 1.0e-10f) {
                tangent = Cross(refDir, { 1.0f, 0.0f, 0.0f });
                if (LengthSq(tangent) < 1.0e-10f) {
                    tangent = Cross(refDir, { 0.0f, 1.0f, 0.0f });
                }
            }
            tangent = Normalize(tangent);
            const float sinMax = std::sqrt((std::max)(0.0f, 1.0f - cosMax * cosMax));
            return Normalize(refDir * cosMax + tangent * sinMax);
        }

    } // namespace

    bool ParsePfdcChunk(std::span<const uint8_t> pfdcBytes, PhysicsRig& rig) noexcept {
        rig.bodies.clear();
        rig.joints.clear();
        rig.pfdcVersion = 0u;
        rig.valid       = false;

        if (pfdcBytes.size() < 8u) {
            return false;
        }

        size_t   cursor         = 0u;
        bool     recognizedAny  = false;
        uint32_t shjCursor      = 0u;

        while (cursor + 8u <= pfdcBytes.size()) {
            const uint32_t tag  = RdU32(pfdcBytes, cursor);
            const uint32_t size = RdU32(pfdcBytes, cursor + 4u);
            cursor += 8u;
            if (size > pfdcBytes.size() - cursor) {
                return false;
            }
            const std::span<const uint8_t> payload = pfdcBytes.subspan(cursor, size);
            cursor += size;

            if (tag == kTagSYHP || tag == kTagPHYS || tag == kTagPHYV || tag == kTagVHYP) {
                if (payload.size() >= 4u) {
                    rig.pfdcVersion = RdU32(payload, 0u);
                    recognizedAny   = true;
                }
            } else if (tag == kTag4YDB || tag == kTagBDY4) {
                // Compact 28-byte or standard 44/48-byte BDY4 record:
                //   u16 type, u16 boneIndex, f32 pos[3], f32 mass, f32 drag, ...
                constexpr size_t kMinBodyStride = 24u;
                size_t           stride         = 44u;
                if (payload.size() % 48u == 0u) {
                    stride = 48u;
                } else if (payload.size() % 44u == 0u) {
                    stride = 44u;
                } else if (payload.size() % 28u == 0u) {
                    stride = 28u;
                } else if (payload.size() % kMinBodyStride == 0u) {
                    stride = kMinBodyStride;
                } else {
                    continue;
                }
                const size_t count = payload.size() / stride;
                rig.bodies.reserve(rig.bodies.size() + count);
                for (size_t i = 0u; i < count; ++i) {
                    const size_t   at = i * stride;
                    PhysicsBodyDef b{};
                    b.boneIndex   = RdU16(payload, at + 2u);
                    b.position[0] = RdF32(payload, at + 4u);
                    b.position[1] = RdF32(payload, at + 8u);
                    b.position[2] = RdF32(payload, at + 12u);
                    const float m = RdF32(payload, at + 16u);
                    const float d = RdF32(payload, at + 20u);
                    b.mass        = (std::isfinite(m) && m > 0.0f) ? m : 1.0f;
                    b.drag        = (std::isfinite(d) && d >= 0.0f) ? std::clamp(d, 0.01f, 0.95f) : 0.12f;
                    rig.bodies.push_back(b);
                }
                recognizedAny = true;
            } else if (tag == kTagNIOJ || tag == kTagJOIN) {
                // JOIN record: 8 bytes (u32 bodyA/bodyB/type/index packed as u16[4]).
                constexpr size_t kJoinStride = 8u;
                const size_t     count       = payload.size() / kJoinStride;
                rig.joints.reserve(rig.joints.size() + count);
                for (size_t i = 0u; i < count; ++i) {
                    const size_t    at = i * kJoinStride;
                    PhysicsJointDef j{};
                    j.bodyA     = RdU16(payload, at + 0u);
                    j.bodyB     = RdU16(payload, at + 2u);
                    j.jointType = RdU16(payload, at + 4u);
                    rig.joints.push_back(j);
                }
                recognizedAny = true;
            } else if (tag == kTag2JHS || tag == kTagSHJ2) {
                // SHJ2 spherical joint parameters (28+ bytes: anchorA[3], anchorB[3], maxConeRad).
                constexpr size_t kShjStride = 28u;
                const size_t     count      = payload.size() / kShjStride;
                for (size_t i = 0u; i < count; ++i) {
                    const float cone = RdF32(payload, i * kShjStride + 24u);
                    if (shjCursor < rig.joints.size() && std::isfinite(cone) && cone > 0.01f && cone <= 3.14f) {
                        rig.joints[shjCursor].maxConeRad = cone;
                    }
                    ++shjCursor;
                }
                recognizedAny = true;
            } else if (tag == kTag2PHS || tag == kTagSHP2 || tag == kTagSPAC || tag == kTagCAPS ||
                       tag == kTag3JLW || tag == kTagWLJ3) {
                recognizedAny = true;
            }
        }

        rig.valid = recognizedAny;
        return recognizedAny;
    }

    PhysicsRig BuildPhysicsRig(std::span<const m2::M2Bone> bones,
                               std::span<const uint8_t> pfdcBytes) {
        PhysicsRig rig;
        if (!pfdcBytes.empty()) {
            ParsePfdcChunk(pfdcBytes, rig);
        }

        const uint32_t boneCount = static_cast<uint32_t>(bones.size());
        if (boneCount == 0u) {
            return rig;
        }

        // Collect physics-flagged bones (flag 0x400) or bones referenced by PFDC bodies.
        std::vector<uint8_t> isPhysBone(boneCount, 0u);
        for (uint32_t i = 0u; i < boneCount; ++i) {
            if ((bones[i].flags & M2BoneFlag::Physics) != 0u) {
                isPhysBone[i] = 1u;
            }
        }
        for (const PhysicsBodyDef& b : rig.bodies) {
            if (b.boneIndex < boneCount && b.mass > 0.0f) {
                isPhysBone[b.boneIndex] = 1u;
            }
        }

        // Precompute first child pivot per bone to derive accurate rest segment direction & length.
        std::vector<int32_t> firstChild(boneCount, -1);
        for (uint32_t i = 0u; i < boneCount; ++i) {
            const int16_t p = bones[i].parentBone;
            if (p >= 0 && static_cast<uint32_t>(p) < boneCount && firstChild[static_cast<uint32_t>(p)] < 0) {
                firstChild[static_cast<uint32_t>(p)] = static_cast<int32_t>(i);
            }
        }

        for (uint32_t i = 0u; i < boneCount; ++i) {
            if (!isPhysBone[i]) {
                continue;
            }
            const m2::M2Bone& bone = bones[i];
            PhysicsChainNode      node{};
            node.boneIndex  = static_cast<uint16_t>(i);
            node.parentBone = bone.parentBone;

            const Vec3 pivot{ bone.pivot[0], bone.pivot[1], bone.pivot[2] };
            Vec3       seg{ 0.0f, 0.0f, -0.35f };
            if (firstChild[i] >= 0) {
                const m2::M2Bone& ch = bones[static_cast<uint32_t>(firstChild[i])];
                seg = Vec3{ ch.pivot[0] - pivot.x, ch.pivot[1] - pivot.y, ch.pivot[2] - pivot.z };
            } else if (bone.parentBone >= 0 && static_cast<uint32_t>(bone.parentBone) < boneCount) {
                const m2::M2Bone& par = bones[static_cast<uint32_t>(bone.parentBone)];
                seg = Vec3{ pivot.x - par.pivot[0], pivot.y - par.pivot[1], pivot.z - par.pivot[2] };
            }
            const float len = Length(seg);
            node.restLength = (len > 0.02f) ? len : 0.35f;
            node.restDir    = (len > 0.02f) ? (seg * (1.0f / len)) : Vec3{ 0.0f, 0.0f, -1.0f };

            // Override mass/damping/cone from PFDC bodies & joints if present.
            for (size_t bi = 0u; bi < rig.bodies.size(); ++bi) {
                if (rig.bodies[bi].boneIndex == i) {
                    node.mass    = rig.bodies[bi].mass;
                    node.damping = rig.bodies[bi].drag;
                    for (const PhysicsJointDef& j : rig.joints) {
                        if (j.bodyB == bi || j.bodyA == bi) {
                            node.maxConeRad = j.maxConeRad;
                            break;
                        }
                    }
                    break;
                }
            }
            rig.nodes.push_back(node);
        }

        if (!rig.nodes.empty()) {
            rig.valid = true;
        }
        return rig;
    }

    void StepPhysics(const PhysicsRig& rig,
                     std::span<const m2::M2Bone> bones,
                     PhysicsInstanceState& state,
                     float dtSec,
                     const WindParams& wind,
                     const Mat4& instanceWorld,
                     std::span<Mat4> modelMats,
                     std::span<BoneMat3x4> outGpuBones) noexcept {
        if (rig.nodes.empty() || bones.empty() || modelMats.empty()) {
            return;
        }

        const float dt = std::clamp(dtSec, 0.0f, 1.0f / 30.0f);
        if (state.nodes.size() != rig.nodes.size()) {
            state.nodes.resize(rig.nodes.size());
            state.initialized = false;
        }

        const Mat4 invWorld     = InvertRigidOrAffine(instanceWorld);
        const Vec3 gravityModel = Normalize(TransformVec(invWorld, { 0.0f, 0.0f, -1.0f }), { 0.0f, 0.0f, -1.0f }) * 9.81f;
        const Vec3 windForce    = (wind.strength > 1.0e-5f)
                                      ? TransformVec(invWorld, Normalize(Vec3{ wind.dir[0], wind.dir[1], wind.dir[2] }) * (wind.strength * 6.0f))
                                      : Vec3{};

        // Transfer tip positions from the previous frame's model frame into the current model frame so root
        // motion and rotation impart real inertia; reset cleanly on large teleports (> 10 yd).
        bool teleported = false;
        Mat4 prevToCurr = Mat4::Identity();
        bool applyFrameTransfer = false;
        if (state.initialized && state.hasPrevWorld) {
            const float dx = instanceWorld.m[12] - state.prevWorld.m[12];
            const float dy = instanceWorld.m[13] - state.prevWorld.m[13];
            const float dz = instanceWorld.m[14] - state.prevWorld.m[14];
            if (dx * dx + dy * dy + dz * dz > 100.0f) {
                teleported = true;
            } else {
                prevToCurr         = MulMat4(state.prevWorld, invWorld);
                applyFrameTransfer = true;
            }
        }

        const uint32_t boneCount = static_cast<uint32_t>((std::min)(bones.size(), modelMats.size()));
        Mat4              stackDelta[256];
        uint8_t           stackHasDelta[256] = {};
        int32_t           stackNodeForBone[256];
        std::vector<Mat4>    heapDelta;
        std::vector<uint8_t> heapHasDelta;
        std::vector<int32_t> heapNodeForBone;
        Mat4*    deltaMats   = stackDelta;
        uint8_t* hasDelta    = stackHasDelta;
        int32_t* nodeForBone = stackNodeForBone;
        if (boneCount > 256u) {
            heapDelta.resize(boneCount);
            heapHasDelta.assign(boneCount, 0u);
            heapNodeForBone.assign(boneCount, -1);
            deltaMats   = heapDelta.data();
            hasDelta    = heapHasDelta.data();
            nodeForBone = heapNodeForBone.data();
        } else {
            for (uint32_t i = 0u; i < boneCount; ++i) {
                nodeForBone[i] = -1;
            }
        }
        for (size_t ni = 0u; ni < rig.nodes.size(); ++ni) {
            const uint16_t bi = rig.nodes[ni].boneIndex;
            if (bi < boneCount) {
                nodeForBone[bi] = static_cast<int32_t>(ni);
            }
        }

        for (uint32_t bi = 0u; bi < boneCount; ++bi) {
            const m2::M2Bone& bone    = bones[bi];
            const Mat4            origMat = modelMats[bi];
            bool                  carried = false;

            if (bone.parentBone >= 0 && static_cast<uint32_t>(bone.parentBone) < bi &&
                hasDelta[static_cast<uint32_t>(bone.parentBone)] != 0u) {
                const uint32_t p = static_cast<uint32_t>(bone.parentBone);
                modelMats[bi]    = MulMat4(origMat, deltaMats[p]);
                deltaMats[bi]    = deltaMats[p];
                hasDelta[bi]     = 1u;
                carried          = true;
            }

            const int32_t ni = nodeForBone[bi];
            if (ni < 0) {
                if (carried && bi < outGpuBones.size()) {
                    outGpuBones[bi] = PackBone3x4(modelMats[bi]);
                }
                continue;
            }

            const PhysicsChainNode& node = rig.nodes[static_cast<size_t>(ni)];
            const Vec3              pivot{ bone.pivot[0], bone.pivot[1], bone.pivot[2] };
            const Mat4&             animMat   = modelMats[bi];
            const Vec3              anchorPos = TransformPoint(animMat, pivot);
            const Vec3              restAxis  = Normalize(TransformVec(animMat, node.restDir), node.restDir);
            const Vec3              restTip   = anchorPos + restAxis * node.restLength;

            auto& ns = state.nodes[static_cast<size_t>(ni)];
            if (!state.initialized || teleported || dt <= 1.0e-6f) {
                ns.pos     = restTip;
                ns.prevPos = restTip;
                if (carried && bi < outGpuBones.size()) {
                    outGpuBones[bi] = PackBone3x4(modelMats[bi]);
                }
                continue;
            }

            if (applyFrameTransfer) {
                ns.pos     = TransformPoint(prevToCurr, ns.pos);
                ns.prevPos = TransformPoint(prevToCurr, ns.prevPos);
            }

            // Verlet integration with damping + gravity + wind.
            const float retain = std::clamp(1.0f - node.damping, 0.05f, 0.995f);
            const Vec3  vel    = (ns.pos - ns.prevPos) * retain;
            const Vec3  accel  = gravityModel + windForce * (node.windScale / (std::max)(node.mass, 0.1f));
            const Vec3  next   = ns.pos + vel + accel * (dt * dt);
            ns.prevPos         = ns.pos;

            // XPBD distance + cone constraints relative to animated anchor & rest direction.
            Vec3 dir = Normalize(next - anchorPos, restAxis);
            dir      = ClampDirectionToCone(dir, restAxis, node.maxConeRad);
            ns.pos   = anchorPos + dir * node.restLength;

            // Apply delta rotation aligning restAxis -> simulated dir around anchorPos.
            const Quat deltaQ = QuatFromTwoUnitVecs(restAxis, dir);
            const Mat4 deltaM = QuatToMat4(deltaQ);

            Mat4 updated = animMat;
            const Vec3 r0 = TransformVec(deltaM, { animMat.m[0], animMat.m[1], animMat.m[2] });
            const Vec3 r1 = TransformVec(deltaM, { animMat.m[4], animMat.m[5], animMat.m[6] });
            const Vec3 r2 = TransformVec(deltaM, { animMat.m[8], animMat.m[9], animMat.m[10] });
            updated.m[0] = r0.x; updated.m[1] = r0.y; updated.m[2]  = r0.z;
            updated.m[4] = r1.x; updated.m[5] = r1.y; updated.m[6]  = r1.z;
            updated.m[8] = r2.x; updated.m[9] = r2.y; updated.m[10] = r2.z;

            const Vec3 rotPivot = TransformVec(updated, pivot);
            updated.m[12]       = anchorPos.x - rotPivot.x;
            updated.m[13]       = anchorPos.y - rotPivot.y;
            updated.m[14]       = anchorPos.z - rotPivot.z;

            modelMats[bi] = updated;
            deltaMats[bi] = MulMat4(InvertRigidOrAffine(origMat), updated);
            hasDelta[bi]  = 1u;
            if (bi < outGpuBones.size()) {
                outGpuBones[bi] = PackBone3x4(updated);
            }
        }

        state.prevWorld    = instanceWorld;
        state.hasPrevWorld = true;
        state.initialized  = true;
    }

} // namespace wxl::vulkan::animation
