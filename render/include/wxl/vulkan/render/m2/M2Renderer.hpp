/// Native Vulkan 1.3 M2 Renderer.
/// Manages the dense M2 slot table, tight world-space AABBs, SIMD frustum culling via wxl::vulkan::world::CullVisible,
/// multithreaded skeletal/material/physics evaluation, and opaque/transparent Dynamic Rendering passes.

#ifndef WXL_VULKAN_RENDER_M2_M2RENDERER_HPP
#define WXL_VULKAN_RENDER_M2_M2RENDERER_HPP

#include <ankerl/unordered_dense.h>

#include <cstdint>
#include <span>
#include <vector>

#include "wxl/vulkan/animation/M2AnimationSystem.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2LodSelector.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"
#include "wxl/vulkan/world/Culling.hpp"

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::render::m2 {

    namespace detail {
        struct M2GpuInstance;
    }

    /// Render target, camera, lighting, fog, and stencil parameters for one M2 draw pass.
    struct M2DrawContext {
        VkImageView colorView   = VK_NULL_HANDLE;
        VkFormat    colorFormat = VK_FORMAT_B8G8R8A8_UNORM;
        VkImageView depthView   = VK_NULL_HANDLE;
        VkFormat    depthFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        bool        hasStencil  = true;

        VkRect2D   renderArea = {};
        VkViewport viewport   = {};
        VkRect2D   scissor    = {};

        float view[16]     = {}; ///< row-major D3D9 view matrix (p_view = p_world * view)
        float proj[16]     = {}; ///< row-major D3D9 projection matrix
        float cameraPos[3] = {};

        float sunDir[3]       = { 0.35f, 0.45f, 0.82f }; ///< unit vector towards sun
        float sunColor[3]     = { 1.0f, 0.95f, 0.85f };  ///< linear RGB
        float directColor[3]  = { 0.85f, 0.82f, 0.78f }; ///< linear RGB (converted to sRGB if colorsAreLinear)
        float ambientColor[3] = { 0.28f, 0.30f, 0.34f }; ///< linear RGB (converted to sRGB if colorsAreLinear)
        float fogColor[3]     = { 0.55f, 0.65f, 0.78f }; ///< linear or sRGB (controlled by fogColorIsLinear)
        float fogStart        = 0.0f;
        float fogEnd          = 0.0f; ///< <= fogStart disables linear fog
        float fogDensity      = 0.0f;
        float farClip         = 1000.0f;

        bool colorsAreLinear   = true;  ///< true when direct/ambient/sun colors come from linear NENV
        bool fogColorIsLinear  = true;  ///< true when fogColor is linear (false when sRGB from GX / CM2Lighting)
        bool sunDirIsViewSpace = false; ///< true when sunDir is WoW view-space CM2Lighting::m_sunDir (FROM light TO surface)

        uint64_t lightsAddr = 0u; ///< optional BDA to NativePointLight[]
        uint32_t lightCount = 0u;

        uint32_t dummySlot        = core::kNoSlot;
        uint32_t dummySamplerSlot = core::kNoSlot;

        uint32_t stencilRef  = 3u;   ///< kSceneTagM2 (3) or kSceneTagM2 | kSceneTagIndoorBit (0x43)
        bool     flipClipY   = true; ///< true for WoW D3D9 (+Y up) projection into Vulkan (+Y down) NDC
        uint64_t frameSerial = 0u;   ///< monotonic frame counter; resets per-slot bump cursors when changed

        const WXL_HostSchedulerApi* scheduler     = nullptr;
        uint32_t                    animTimeMs    = 0u;
        float                       windDir[3]    = { 1.0f, 0.0f, 0.0f };
        float                       windStrength  = 0.0f;
        bool                        enableAnimLod = true;

        bool        enableLod     = true;
        M2LodConfig lodConfig     = {};
        uint8_t     debugTintMode = 0u; ///< 0 = off, 1 = violet coverage overlay, 2 = LOD/animated color-code

        /// Optional callback resolving a live host GX texture ID to its current bindless image slot.
        uint32_t (*resolveGxTexture)(void* user, uint64_t gxTexId) = nullptr;
        void* resolveGxTextureUser = nullptr;
    };

    /// Per-slot split-body upper animation track and optional Follow-parent skeleton binding.
    struct M2InstanceSplitAnim {
        bool     hasUpperTrack    = false;
        uint32_t upperSeqIndex    = 0u;
        uint32_t upperTimeMs      = 0u;
        uint32_t upperPrevSeqIdx  = 0u;
        uint32_t upperPrevTimeMs  = 0u;
        float    upperBlendWeight = 0.0f;
        uint64_t upperBoneMask[4] = {};
        bool     followParent     = false;
        uint32_t followParentSlot = 0u;
    };

    /// Explicit animation state override for a specific instance slot.
    struct M2InstanceAnimState {
        uint32_t seqIndex         = 0u;
        uint32_t timeMs           = 0u;
        uint32_t prevSeqIndex     = 0u;
        uint32_t prevTimeMs       = 0u;
        float    blendWeight      = 0.0f;
        uint32_t baseSceneTimeMs  = 0u;    ///< scene clock anchor when steadyRate is active
        bool     useCustomTime    = false; ///< false -> drives from M2DrawContext::animTimeMs
        bool     loopSequence     = true;
        bool     steadyRate       = false; ///< advances timeMs at 1x scene clock delta from baseSceneTimeMs
        bool     hasBaseSceneTime = false; ///< true once baseSceneTimeMs has been anchored to a draw pass
        bool     forceEval        = false;
    };

    /// Computes the effective primary sequence timestamp for @p ov at @p sceneTimeMs.
    inline uint32_t EffectiveAnimTimeMs(const M2InstanceAnimState& ov, uint32_t sceneTimeMs) noexcept {
        if (!ov.useCustomTime) {
            return sceneTimeMs;
        }
        if (!ov.steadyRate || !ov.hasBaseSceneTime) {
            return ov.timeMs;
        }
        const int32_t delta = static_cast<int32_t>(sceneTimeMs - ov.baseSceneTimeMs);
        return (delta > 0) ? (ov.timeMs + static_cast<uint32_t>(delta)) : ov.timeMs;
    }

    /// Per-slot diffuse and emissive color tint override matching CM2Model diffuse and emissive color fields.
    struct M2InstanceModelTint {
        float diffuse[3]  = { 1.0f, 1.0f, 1.0f };
        float emissive[3] = { 0.0f, 0.0f, 0.0f };
    };

    /// Per-call diagnostics returned by DrawOpaque() and DrawTransparent().
    struct M2DrawStats {
        uint32_t visibleSlots       = 0u; ///< bits set in visibleBits matching active ready models
        uint32_t pendingInstances   = 0u; ///< bits set whose model is still loading asynchronously
        uint32_t culledInstances    = 0u; ///< rejected by SIMD frustum culling
        uint32_t drawnInstances     = 0u; ///< surviving instances uploaded to GPU
        uint32_t animatedInstances  = 0u; ///< surviving animated instances evaluated via M2AnimationSystem
        uint32_t uploadedBones      = 0u; ///< total BoneMat3x4 matrices uploaded to GPU this pass
        uint32_t indirectDraws      = 0u; ///< draw commands issued
        uint32_t modelsDrawn        = 0u; ///< unique models drawn
        uint32_t lodDraws[4]        = {}; ///< surviving instances by primary LOD level (0..3)
        uint32_t crossFadeInstances = 0u; ///< surviving instances currently in an IGN LOD cross-fade band
    };

    class M2Renderer {
    public:
        M2Renderer(rhi::Device& device,
                   rhi::Allocator& allocator,
                   core::Bindless& bindless,
                   M2AssetCache& cache,
                   core::Frames* defaultFrames = nullptr);
        ~M2Renderer();

        M2Renderer(const M2Renderer&) = delete;
        M2Renderer& operator=(const M2Renderer&) = delete;

        /// Applies delta instance upserts and deactivations into the dense slot table.
        void UpsertInstances(std::span<const wxl::host::capture::NativeM2InstanceRecord> records);

        /// Clears all active instance slots on scene reset.
        void ClearInstances() noexcept;

        /// Applies delta per-slot 256-bit submesh visibility mask updates.
        void UpsertSubmeshVisibility(std::span<const wxl::host::capture::NativeM2SubmeshVisRecord> records);

        /// Sets a custom 256-bit submesh visibility mask for @p slotId (1 = visible).
        void SetInstanceSubmeshMask(uint32_t slotId, const uint64_t (&mask)[4]);

        /// Sets the low 128 bits of the submesh visibility mask for @p slotId (bits 128..255 remain visible).
        void SetInstanceSubmeshMask(uint32_t slotId, uint64_t maskLo, uint64_t maskHi);

        /// Restores @p slotId to the all-visible submesh fast path.
        void ClearInstanceSubmeshMask(uint32_t slotId) noexcept;

        /// Applies delta per-slot live sequence and cross-fade animation state updates.
        void UpsertAnimStates(std::span<const wxl::host::capture::NativeM2AnimRecord> records);

        /// Sets an explicit animation sequence/time/cross-fade override for @p slotId.
        void SetInstanceAnimState(uint32_t slotId, const M2InstanceAnimState& state);

        /// Removes any explicit animation override for @p slotId.
        void ClearInstanceAnimState(uint32_t slotId) noexcept;

        /// Applies delta per-slot replaceable texture overrides (GX texture ID or BLP path).
        void UpsertTexOverrides(std::span<const wxl::host::capture::NativeM2TexOverrideView> entries);

        /// Binds a live host GX texture ID to @p texIndex on @p slotId.
        void SetInstanceGxTexOverride(uint32_t slotId, uint16_t texIndex, uint64_t gxTexId);

        /// Binds an async file-backed BLP texture path to @p texIndex on @p slotId.
        void SetInstanceBlpTexOverride(uint32_t slotId, uint16_t texIndex, std::string_view blpPath);

        /// Clears all replaceable texture overrides for @p slotId.
        void ClearInstanceTexOverrides(uint32_t slotId) noexcept;

        /// Applies delta per-slot split-body upper animation tracks and Follow-parent bindings.
        void UpsertSplitAnims(std::span<const wxl::host::capture::NativeM2SplitAnimRecord> records);

        /// Sets an explicit split-body or Follow-parent animation configuration for @p slotId.
        void SetInstanceSplitAnim(uint32_t slotId, const M2InstanceSplitAnim& state);

        /// Clears split-body and Follow-parent animation state for @p slotId.
        void ClearInstanceSplitAnim(uint32_t slotId) noexcept;

        /// Replaces the procedural bone transform overrides (FaceBones / look-at) for @p slotId.
        void UpsertBoneOverrides(uint32_t slotId, std::span<const wxl::host::capture::NativeM2BoneOverrideEntry> entries);

        /// Clears procedural bone transform overrides for @p slotId.
        void ClearInstanceBoneOverrides(uint32_t slotId) noexcept;

        /// Applies delta per-slot diffuse and emissive model color tint updates.
        void UpsertModelTints(std::span<const wxl::host::capture::NativeM2ModelTintRecord> records);

        /// Sets an explicit diffuse and emissive model color tint for @p slotId.
        void SetInstanceModelTint(uint32_t slotId, const M2InstanceModelTint& tint);

        /// Restores @p slotId to neutral model tint (diffuse 1,1,1; emissive 0,0,0).
        void ClearInstanceModelTint(uint32_t slotId) noexcept;

        /// Frustum-culls visible M2 instances via SIMD CullVisible and draws all Opaque + AlphaKey
        /// batches via vkCmdDrawIndexedIndirect into a Dynamic Rendering pass on @p cmd.
        M2DrawStats DrawOpaque(VkCommandBuffer cmd,
                               uint32_t frameSlot,
                               const M2DrawContext& ctx,
                               std::span<const uint64_t> visibleBits);

        /// Frustum-culls visible M2 instances, sorts blendMode 2..6 batches back-to-front by
        /// (priorityPlane ascending, cameraDistSq descending), and draws them with depth writes disabled.
        M2DrawStats DrawTransparent(VkCommandBuffer cmd,
                                    uint32_t frameSlot,
                                    const M2DrawContext& ctx,
                                    std::span<const uint64_t> visibleBits);

        /// Returns the number of currently active slots in the dense table.
        uint32_t ActiveSlotCount() const noexcept { return m_activeSlotCount; }

        /// Releases all Vulkan pipelines, shader modules, and per-frame GPU buffers.
        void Shutdown(core::Frames* frames = nullptr);

    private:
        static constexpr uint32_t kPipelineVariants    = 4u;  // 0: Opaque/Cull, 1: Opaque/2S, 2: AlphaKey/Cull, 3: AlphaKey/2S
        static constexpr uint32_t kTransparentVariants = 10u; // (blendMode 2..6) * 2 (cull / twoSided)
        static constexpr uint32_t kMaxSlots            = 262144u;

        struct InstanceSlot {
            uint64_t modelKey       = 0u;
            float    worldRow0[4]   = { 1.0f, 0.0f, 0.0f, 0.0f };
            float    worldRow1[4]   = { 0.0f, 1.0f, 0.0f, 0.0f };
            float    worldRow2[4]   = { 0.0f, 0.0f, 1.0f, 0.0f };
            float    worldMin[3]    = {};
            float    worldMax[3]    = {};
            float    worldCenter[3] = {};
            float    worldRadius    = 1.0f;
            uint8_t  lodLevel       = 0u;
            uint8_t  flags          = 0u;
            uint8_t  diffuseScale   = 255u;
            uint8_t  fadeAlpha      = 255u;
            bool     active         = false;
            bool     boundsValid    = false;
        };

        struct PipelineSet {
            VkFormat   colorFormat                                = VK_FORMAT_UNDEFINED;
            VkFormat   depthFormat                                = VK_FORMAT_UNDEFINED;
            VkPipeline pipelines[kPipelineVariants]               = {};
            VkPipeline transparentPipelines[kTransparentVariants] = {};
        };

        struct FrameBuffers {
            rhi::Buffer uniforms;
            uint64_t    uniformCapacity = 0u; // in 512 B blocks
            uint64_t    uniformCursor   = 0u;

            rhi::Buffer instances;
            uint32_t    instanceCapacity = 0u; // in 64 B M2GpuInstance elements
            uint32_t    instanceCursor   = 0u;

            rhi::Buffer indirect;
            uint32_t    indirectCapacity = 0u; // in 20 B VkDrawIndexedIndirectCommand elements
            uint32_t    indirectCursor   = 0u;

            rhi::Buffer bones;
            uint32_t    boneCapacity = 0u; // in 48 B BoneMat3x4 elements
            uint32_t    boneCursor   = 0u;

            rhi::Buffer texOverrides;
            uint32_t    texOverrideCapacity = 0u; // in 4 B uint32_t bindless slot words
            uint32_t    texOverrideCursor   = 0u;

            rhi::Buffer materials;
            uint32_t    materialCapacity = 0u; // in 96 B M2GpuMaterialState elements
            uint32_t    materialCursor   = 0u;

            uint64_t    frameSerial = UINT64_MAX;
        };

        struct TexOverrideBinding {
            uint16_t texIndex = 0u;
            uint8_t  kind     = wxl::host::capture::kNativeM2TexOverrideClear;
            uint64_t gxTexId  = 0u; ///< live GX texture ID when kind == GxTexId
            uint64_t blpKey   = 0u; ///< M2AssetCache texture key when kind == BlpPath
        };

        struct SlotTexOverrides {
            std::vector<TexOverrideBinding> bindings;
            uint16_t                        maxTexIndex = 0u;
        };

        struct PhysicsSlotState {
            animation::PhysicsInstanceState sim;
            uint32_t                        lastAnimTimeMs = 0u;
            bool                            hasLastTime    = false;
        };

        struct FollowMapKey {
            uint64_t childModelKey  = 0u;
            uint64_t parentModelKey = 0u;
            bool operator==(const FollowMapKey&) const noexcept = default;
        };

        struct FollowMapKeyHash {
            size_t operator()(const FollowMapKey& k) const noexcept {
                return static_cast<size_t>(k.childModelKey ^ (k.parentModelKey * 0x9E3779B97F4A7C15ull));
            }
        };

        struct FollowChildJob {
            uint32_t          slotId       = 0u;
            uint32_t          parentSlotId = 0u;
            const GpuM2Model* childModel   = nullptr;
            const GpuM2Model* parentModel  = nullptr;
            uint32_t          boneOffset   = 0u;
            uint32_t          boneCount    = 0u;
        };

        /// Per-instance 256-bit submesh visibility mask (1 = visible).
        struct SubmeshVisMask {
            uint64_t words[4] = { ~0ull, ~0ull, ~0ull, ~0ull };

            bool IsAllVisible() const noexcept {
                return words[0] == ~0ull && words[1] == ~0ull && words[2] == ~0ull && words[3] == ~0ull;
            }
            bool IsVisible(uint16_t submeshIdx) const noexcept {
                if (submeshIdx >= 256u) {
                    return true;
                }
                return (words[submeshIdx >> 6u] & (1ull << (submeshIdx & 63u))) != 0ull;
            }
        };

        struct GroupKey {
            uint64_t modelKey = 0u;
            uint64_t mask[4]  = { ~0ull, ~0ull, ~0ull, ~0ull };
            uint8_t  lodIndex = 0u;
            uint8_t  isFading = 0u;
            bool operator==(const GroupKey&) const noexcept = default;
        };

        struct GroupKeyHash {
            size_t operator()(const GroupKey& k) const noexcept {
                uint64_t h = k.modelKey ^
                             (static_cast<uint64_t>(k.lodIndex) * 0x9E3779B97F4A7C15ull) ^
                             (static_cast<uint64_t>(k.isFading) << 63u);
                if (k.mask[0] != ~0ull || k.mask[1] != ~0ull || k.mask[2] != ~0ull || k.mask[3] != ~0ull) {
                    h ^= (k.mask[0] * 0xBF58476D1CE4E5B9ull) ^ (k.mask[1] * 0x94D049BB133111EBull) ^
                         (k.mask[2] * 0xD6E8FEB86659FD93ull) ^ (k.mask[3] * 0xA5A3564E27F8862Dull);
                }
                return static_cast<size_t>(h);
            }
        };

        struct GroupEntry {
            uint32_t slotId    = 0u;
            uint8_t  lodFade   = 0u; ///< 0 = solid, 1..254 = IGN dissolve threshold
            uint8_t  lodInvert = 0u; ///< 0 = outgoing LOD, 1 = incoming LOD
        };

        struct ModelGroup {
            const GpuM2Model*       model         = nullptr;
            uint8_t                 lodIndex      = 0u;
            bool                    isFading      = false;
            bool                    hasCustomMask = false;
            SubmeshVisMask          visMask       = {};
            std::vector<GroupEntry> entries;
            uint32_t                firstInstance = 0u;
            uint32_t                instanceCount = 0u;
        };

        struct DrawItem {
            const GpuM2Model* model          = nullptr;
            uint32_t          firstInstance  = 0u;
            uint32_t          batchIndex     = 0u;
            uint32_t          materialSlot   = core::kNoSlot;
            uint64_t          indirectOffset = 0u;
        };

        struct TransparentDrawItem {
            const GpuM2Model* model         = nullptr;
            uint32_t          gpuInstance   = 0u;
            uint32_t          firstIndex    = 0u;
            uint32_t          indexCount    = 0u;
            uint32_t          batchIndex    = 0u;
            uint32_t          materialSlot  = core::kNoSlot;
            uint8_t           pipeIndex     = 0u;
            uint8_t           depthTest     = 1u;
            int8_t            priorityPlane = 0;
            float             camDistSq     = 0.0f;
        };

        struct PassDynamicData {
            animation::AnimBatchResult animRes;
            uint32_t                   bonePassBase   = 0u;
            uint32_t                   totalPassBones = 0u;
            uint32_t                   texOvWords     = 0u;
            uint32_t                   matCount       = 0u;
        };

        bool EnsureShaderModules();
        const PipelineSet* EnsurePipelines(VkFormat colorFormat, VkFormat depthFormat);
        bool EnsureFrameBuffers(FrameBuffers& fb,
                                uint64_t neededUniforms,
                                uint32_t neededInstances,
                                uint32_t neededIndirects,
                                uint32_t neededBones,
                                uint32_t neededTexOverrides,
                                uint32_t neededMaterials,
                                core::Frames* frames);
        void RetireBuffer(rhi::Buffer& buf, core::Frames* frames);
        void AnchorSteadyAnimClock(uint32_t sceneTimeMs) noexcept;
        bool CollectAndCullVisibleSlots(std::span<const uint64_t> visibleBits,
                                        const M2DrawContext& ctx,
                                        bool transparentPass,
                                        M2DrawStats& stats);
        bool UploadPassDynamicBuffers(FrameBuffers& fb,
                                      uint32_t usedGroups,
                                      const M2DrawContext& ctx,
                                      uint32_t neededInstances,
                                      uint32_t neededIndirects,
                                      M2DrawStats& stats,
                                      PassDynamicData& out);
        uint64_t WriteFrameUniforms(FrameBuffers& fb,
                                    const M2DrawContext& ctx,
                                    double& outCamX,
                                    double& outCamY,
                                    double& outCamZ);
        void PackGpuInstance(const InstanceSlot& slot,
                             uint32_t slotId,
                             uint8_t lodIndex,
                             uint8_t lodFade,
                             uint8_t lodInvert,
                             double camX,
                             double camY,
                             double camZ,
                             const PassDynamicData& dyn,
                             detail::M2GpuInstance& dst,
                             uint32_t* outLocalMat = nullptr,
                             bool* outHasHiddenOpaque = nullptr) const noexcept;
        void FlushPassBuffers(FrameBuffers& fb,
                              bool hasIndirects,
                              const PassDynamicData& dyn);
        void BeginDynamicPass(VkCommandBuffer cmd, const M2DrawContext& ctx, bool& outHasDepth);
        void ComputeSlotWorldBounds(InstanceSlot& slot, const GpuM2Model& model) noexcept;
        animation::AnimBatchResult EvaluatePassAnimations(uint32_t usedGroups, const M2DrawContext& ctx);
        uint32_t EvaluateFollowChildren(const M2DrawContext& ctx,
                                        uint32_t baseBoneOffset,
                                        const animation::WindParams& wind);
        animation::PhysicsInstanceState* PreparePhysicsState(uint32_t slotId,
                                                             uint32_t animTimeMs,
                                                             float& outDtSec);
        void EvictPhysicsSlot(uint32_t slotId) noexcept;
        void ClearPhysicsStates() noexcept;
        const std::vector<int32_t>& GetOrBuildFollowBoneMap(const GpuM2Model& childModel,
                                                            const GpuM2Model& parentModel);
        uint32_t BuildPassTexOverrides(uint32_t usedGroups,
                                       const M2DrawContext& ctx,
                                       uint32_t baseWordOffset);
        uint32_t EvaluatePassMaterials(uint32_t usedGroups,
                                       const M2DrawContext& ctx,
                                       uint32_t baseMaterialOffset);

        rhi::Device*    m_device        = nullptr;
        rhi::Allocator* m_allocator     = nullptr;
        core::Bindless* m_bindless      = nullptr;
        M2AssetCache*   m_cache         = nullptr;
        core::Frames*   m_defaultFrames = nullptr;

        VkShaderModule           m_vsModule = VK_NULL_HANDLE;
        VkShaderModule           m_psModule = VK_NULL_HANDLE;
        std::vector<PipelineSet> m_pipelineSets;

        FrameBuffers m_frameBuffers[core::kMaxFramesInFlight];

        std::vector<InstanceSlot> m_slots;
        uint32_t                  m_activeSlotCount = 0u;

        animation::M2AnimationSystem                                                 m_animSystem;
        ankerl::unordered_dense::map<uint32_t, M2InstanceAnimState>                  m_animOverrides;
        std::vector<uint32_t>                                                        m_unanchoredSteadySlots;
        ankerl::unordered_dense::map<uint32_t, M2InstanceSplitAnim>                  m_splitAnims;
        ankerl::unordered_dense::map<uint32_t, std::vector<animation::BoneOverride>> m_boneOverrides;
        ankerl::unordered_dense::map<uint32_t, SubmeshVisMask>                       m_submeshVisMasks;
        ankerl::unordered_dense::map<uint32_t, SlotTexOverrides>                     m_texOverrides;
        ankerl::unordered_dense::map<uint32_t, M2InstanceModelTint>                  m_modelTints;
        ankerl::unordered_dense::map<uint32_t, PhysicsSlotState>                     m_physicsStates;
        ankerl::unordered_dense::map<FollowMapKey, std::vector<int32_t>, FollowMapKeyHash> m_followBoneMaps;
        std::vector<std::vector<animation::Mat4>>                                    m_followParentMatPool;
        ankerl::unordered_dense::map<uint32_t, uint32_t>                             m_followParentMatIdx;
        uint32_t                                                                     m_usedFollowParentMats = 0u;
        std::vector<animation::Mat4>                                                 m_followChildMats;
        std::vector<animation::AnimJob>                                              m_animJobs;
        ankerl::unordered_dense::map<uint32_t, uint32_t>                             m_slotAnimJobIdx;
        std::vector<FollowChildJob>                                                  m_followJobs;
        ankerl::unordered_dense::map<uint32_t, uint32_t>                             m_slotFollowBoneOff;
        std::vector<animation::BoneMat3x4>                                           m_followBoneArena;
        std::vector<uint32_t>                                                        m_passTexOverrides;
        ankerl::unordered_dense::map<uint32_t, uint32_t>                             m_slotTexOverrideMeta;
        std::vector<float>                                                           m_passMaterialData;
        ankerl::unordered_dense::map<uint64_t, uint32_t>                             m_slotLodMatBase;
        ankerl::unordered_dense::map<uint64_t, uint32_t>                             m_slotLodMatLocal;
        ankerl::unordered_dense::set<uint64_t>                                       m_slotLodHasHiddenOpaque;

        world::BoundsSoA                                               m_cullBounds;
        std::vector<uint32_t>                                          m_cullSlotIds;
        world::CullResult                                              m_cullResult;
        ankerl::unordered_dense::map<GroupKey, uint32_t, GroupKeyHash> m_groupIndex;
        ankerl::unordered_dense::set<uint64_t>                         m_drawnModelKeys;
        std::vector<ModelGroup>                                        m_groups;
        std::vector<DrawItem>                                          m_variantDraws[kPipelineVariants];
        std::vector<TransparentDrawItem>                               m_transparentDraws;
    };

} // namespace wxl::vulkan::render::m2

#endif
