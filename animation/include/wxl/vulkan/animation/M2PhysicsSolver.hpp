/// PFDC physics parser and lightweight XPBD/pendulum chain solver for M2 bones with flag 0x400.
/// Supports swinging doodads, capes, chains, and belts with deterministic lock-free per-instance state.

#ifndef WXL_VULKAN_ANIMATION_M2PHYSICSSOLVER_HPP
#define WXL_VULKAN_ANIMATION_M2PHYSICSSOLVER_HPP

#include "wxl/vulkan/animation/M2Math.hpp"
#include "wxl/vulkan/animation/M2SkeletonSolver.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace wxl::vulkan::animation {

    /// Parsed PFDC rigid body record (from BDY4 / 4YDB chunk).
    struct PhysicsBodyDef {
        uint16_t boneIndex   = 0xFFFFu;
        float    mass        = 1.0f;
        float    drag        = 0.12f;
        float    position[3] = {};
    };

    /// Parsed PFDC joint constraint connecting two bodies (from JOIN / SHJ2 / WLJ3 chunks).
    struct PhysicsJointDef {
        uint16_t bodyA      = 0u;
        uint16_t bodyB      = 0u;
        uint16_t jointType  = 0u;    ///< 0 = spherical/pendulum, 1 = weld
        float    maxConeRad = 0.65f; ///< Maximum swing half-angle around rest axis (radians)
    };

    /// One simulated pendulum/XPBD bone link derived from PFDC or M2BoneFlag::Physics (0x400).
    struct PhysicsChainNode {
        uint16_t boneIndex   = 0u;
        int16_t  parentBone  = -1;
        float    restLength  = 0.25f;
        Vec3     restDir     = { 0.0f, 0.0f, -1.0f }; ///< Rest direction from parent pivot to node tip
        float    mass        = 1.0f;
        float    damping     = 0.12f;
        float    maxConeRad  = 0.70f;
        float    windScale   = 0.35f;
    };

    /// Immutable per-model physics rig built once from M2 bones and optional PFDC bytes.
    struct PhysicsRig {
        uint32_t                     pfdcVersion = 0u;
        std::vector<PhysicsBodyDef>  bodies;
        std::vector<PhysicsJointDef> joints;
        std::vector<PhysicsChainNode> nodes;
        bool                         valid = false;
    };

    /// Per-instance mutable Verlet/XPBD state (owned by each animated instance, zero shared locks).
    struct PhysicsInstanceState {
        struct NodeState {
            Vec3 pos{};
            Vec3 prevPos{};
        };
        std::vector<NodeState> nodes;
        Mat4                   prevWorld    = Mat4::Identity();
        bool                   hasPrevWorld = false;
        bool                   initialized  = false;

        void Reset() noexcept {
            nodes.clear();
            prevWorld    = Mat4::Identity();
            hasPrevWorld = false;
            initialized  = false;
        }
    };

    /// Parses a WoW PFDC chunk (SYHP/4YDB/2PHS/SPAC/NIOJ/2JHS/3JLW or forward-4CC equivalents) into @p rig.
    /// Returns true if at least one recognized physics chunk was parsed without bounds errors.
    bool ParsePfdcChunk(std::span<const uint8_t> pfdcBytes, PhysicsRig& rig) noexcept;

    /// Builds a complete PhysicsRig from M2 bones (flag 0x400) and optional PFDC payload.
    PhysicsRig BuildPhysicsRig(std::span<const m2::M2Bone> bones,
                               std::span<const uint8_t> pfdcBytes = {});

    /// Advances the XPBD/pendulum chain solver by @p dtSec (clamped internally for stability) and updates
    /// both @p modelMats and @p outGpuBones for all simulated physics bones.
    void StepPhysics(const PhysicsRig& rig,
                     std::span<const m2::M2Bone> bones,
                     PhysicsInstanceState& state,
                     float dtSec,
                     const WindParams& wind,
                     const Mat4& instanceWorld,
                     std::span<Mat4> modelMats,
                     std::span<BoneMat3x4> outGpuBones) noexcept;

} // namespace wxl::vulkan::animation

#endif
