/// Host-side multithreaded async M2AssetCache and GpuOnly VMA mesh/texture cache.
/// Background worker threads read and parse .m2/.skin/.skel/.anim files and decode static BLP2 textures;
/// the render thread calls FlushPendingUploads() once per frame with a bounded byte/model budget
/// to upload meshes and textures into GpuOnly VMA memory and register textures in core::Bindless.

#ifndef WXL_VULKAN_RENDER_M2_M2ASSETCACHE_HPP
#define WXL_VULKAN_RENDER_M2_M2ASSETCACHE_HPP

#include <ankerl/unordered_dense.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "wxl/vulkan/animation/M2PhysicsSolver.hpp"
#include "wxl/vulkan/animation/M2TrackEval.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Blp2.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/core/Ring.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::m2 {

    using ReadFileFn = std::function<bool(const std::string& path, std::vector<uint8_t>& out)>;

    /// Request to load an M2 model, its skin profile(s)/LOD(s), optional external skeleton chain,
    /// and static BLP textures asynchronously on worker threads.
    struct M2ModelRequest {
        uint64_t                 modelKey = 0u; ///< 0 -> derived via vulkan::m2::HashM2Path(m2Path)
        std::string              m2Path;
        std::vector<std::string> skinPaths;     ///< [0] = base profile, [1..] = LODs; if empty, auto-derived as "<stem>00.skin"
        std::vector<std::string> skelPaths;     ///< Optional external .skel chain: [0] = primary, [1..] = parent(s)
        std::vector<std::string> texturePaths;  ///< Optional static texture overrides aligned with M2ModelData::textures
    };

    enum class M2AssetState : uint8_t {
        Unloaded = 0,
        Loading  = 1,
        Ready    = 2,
        Failed   = 3,
    };

    /// Compact 80-byte GPU batch descriptor uploaded into GpuM2Model::batchBuffer SSBO.
    struct alignas(16) M2GpuBatch {
        uint32_t indexStart             = 0u;      ///< Start index in GpuM2Model::indexBuffer
        uint32_t indexCount             = 0u;      ///< Triangle index count for this batch's submesh
        uint32_t submeshIndex           = 0u;      ///< Submesh index within skinLodIndex
        uint16_t geosetId               = 0u;      ///< Submesh geoset ID (for equipment/hair visibility)
        uint16_t skinLodIndex           = 0u;      ///< 0 = base profile, 1+ = distance LOD

        uint16_t materialFlags          = 0u;      ///< M2Material::flags (Unlit, Unfogged, TwoSided, DepthTest, DepthWrite)
        uint16_t blendMode              = 0u;      ///< M2Material::blendMode (0..7)
        uint16_t shaderId               = 0u;      ///< M2Batch::shaderId (or combiner combo ID)
        uint8_t  batchFlags             = 0u;      ///< M2Batch::flags
        int8_t   priorityPlane          = 0;       ///< M2Batch::priorityPlane
        uint16_t textureCount           = 0u;      ///< Active texture slots [0..4]
        uint16_t colorIndex             = 0xFFFFu; ///< Index into M2ModelData::colors (0xFFFF = none)
        uint16_t transparencyIndex      = 0xFFFFu; ///< Resolved through texTransparencyLookup (0xFFFF = none)
        uint16_t texTransformIndex      = 0xFFFFu; ///< Resolved through texTransformLookup (0xFFFF = none)

        int16_t  texCoordSlots[4]       = { 0, 0, 0, 0 };                      ///< Resolved UV slot (-1 = envmap)
        uint16_t textureModelIndices[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu }; ///< Index into M2ModelData::textures

        uint32_t textureBindlessSlots[4] = { core::kNoSlot, core::kNoSlot, core::kNoSlot, core::kNoSlot };
        uint32_t samplerBindlessSlots[4] = { core::kNoSlot, core::kNoSlot, core::kNoSlot, core::kNoSlot };
    };
    static_assert(sizeof(M2GpuBatch) == 80, "M2GpuBatch must be 80 bytes");
    static_assert(alignof(M2GpuBatch) == 16, "M2GpuBatch must be 16-byte aligned");

    /// Pre-filtered Opaque/AlphaKey draw batch cached on GpuM2SkinLod at upload time for zero-branch frame emission.
    struct GpuM2OpaqueDraw {
        uint32_t firstIndex        = 0u;
        uint32_t indexCount        = 0u;
        uint32_t batchIndex        = 0u;
        uint16_t submeshIndex      = 0u;      ///< Index within GpuM2SkinLod::submeshes for per-instance visibility filtering
        uint16_t geosetId          = 0u;      ///< M2Submesh::geosetId
        uint16_t materialSlotIndex = 0xFFFFu; ///< Index into GpuM2SkinLod::animatedMaterials (0xFFFF = static default)
        uint8_t  variant           = 0u;      ///< bit 0 = twoSided (matFlags & 0x04), bit 1 = AlphaKey (blendMode == 1)
    };

    /// Pre-filtered transparent draw batch (blendMode 2..6) cached on GpuM2SkinLod for back-to-front sorted passes.
    struct GpuM2TransparentDraw {
        uint32_t firstIndex        = 0u;
        uint32_t indexCount        = 0u;
        uint32_t batchIndex        = 0u;
        uint16_t submeshIndex      = 0u;      ///< Index within GpuM2SkinLod::submeshes for per-instance visibility filtering
        uint16_t geosetId          = 0u;      ///< M2Submesh::geosetId
        uint16_t materialFlags     = 0u;      ///< M2Material::flags (TwoSided, DepthTest, DepthWrite, Unlit, Unfogged)
        uint16_t materialSlotIndex = 0xFFFFu; ///< Index into GpuM2SkinLod::animatedMaterials (0xFFFF = static default)
        uint8_t  blendMode         = 2u;      ///< 2=AlphaBlend, 3=NoAlphaAdd, 4=Add, 5=Mod, 6=Mod2x
        int8_t   priorityPlane     = 0;       ///< M2Batch::priorityPlane (sorted ascending)
        float    sortCenter[3]     = {};      ///< Local submesh sort center for camera distance sorting
    };

    /// Resolved animated material track indices for one skin batch that references color, weight, or UV tracks.
    struct GpuM2AnimatedBatchRef {
        uint16_t colorIndex        = 0xFFFFu; ///< Index into M2ModelData::colors (0xFFFF = none)
        uint16_t transparencyIndex = 0xFFFFu; ///< Resolved index into M2ModelData::texWeights (0xFFFF = none)
        uint16_t texTransform0     = 0xFFFFu; ///< Resolved layer-0 index into M2ModelData::texTransforms (0xFFFF = none)
        uint16_t texTransform1     = 0xFFFFu; ///< Resolved layer-1 index into M2ModelData::texTransforms (0xFFFF = none)
        uint8_t  isOpaque          = 0u;      ///< 1 for Opaque/AlphaKey batches, 0 for transparent batches
    };

    /// Per-skin / LOD slice within GpuM2Model's concatenated index and batch buffers.
    struct GpuM2SkinLod {
        uint32_t                           indexOffset  = 0u;
        uint32_t                           indexCount   = 0u;
        uint32_t                           batchOffset  = 0u;
        uint32_t                           batchCount   = 0u;
        uint32_t                           submeshCount = 0u;
        std::vector<vulkan::m2::M2Submesh>     submeshes;
        std::vector<vulkan::m2::M2Batch>       batches;
        std::vector<GpuM2OpaqueDraw>       opaqueDraws;       ///< Pre-filtered Opaque/AlphaKey draws
        std::vector<GpuM2TransparentDraw>  transparentDraws;  ///< Pre-filtered blendMode 2..6 draws
        std::vector<GpuM2AnimatedBatchRef> animatedMaterials; ///< Batches requiring per-frame color/weight/UV evaluation
    };

    /// Resolved static texture binding for one M2ModelData::textures entry.
    struct GpuM2TextureRef {
        uint32_t type         = 0u;
        uint32_t flags        = 0u;
        uint64_t textureKey   = 0u;            ///< Normalized BLP path hash (0 if dynamic/missing)
        uint32_t bindlessSlot = core::kNoSlot; ///< Shared bindless image slot (kNoSlot if replaceable/unloaded)
        uint32_t samplerSlot  = core::kNoSlot; ///< Bindless sampler slot matching WrapX/WrapY
    };

    /// Resident GPU + CPU-metadata representation of a loaded M2 model.
    struct GpuM2Model {
        uint64_t    modelKey = 0u;
        std::string m2Path;

        rhi::Buffer vertexBuffer; ///< GpuOnly: VERTEX_BUFFER | STORAGE_BUFFER | SHADER_DEVICE_ADDRESS | TRANSFER_DST
        rhi::Buffer indexBuffer;  ///< GpuOnly: INDEX_BUFFER | TRANSFER_DST
        rhi::Buffer batchBuffer;  ///< GpuOnly: STORAGE_BUFFER | SHADER_DEVICE_ADDRESS | TRANSFER_DST

        uint32_t vertexCount = 0u;
        uint32_t indexCount  = 0u;
        uint32_t batchCount  = 0u;
        uint64_t gpuBytes    = 0u;

        float    boundingBoxMin[3]    = {};
        float    boundingBoxMax[3]    = {};
        float    boundingSphereRadius = 0.0f;
        uint32_t globalFlags          = 0u;

        std::vector<GpuM2SkinLod>    lods;
        std::vector<GpuM2TextureRef> textures;

        /// Parsed CPU-side metadata (vertices released after GPU upload to avoid duplicating VRAM in RAM).
        vulkan::m2::M2ModelData    cpuModel;
        vulkan::m2::M2SkeletonData skeleton;
        animation::PhysicsRig  physicsRig;
        bool                   hasSkeleton = false;
        bool                   isAnimated  = false; ///< True if >1 bone, external skeleton, or any bone track/billboard/physics
    };

    struct M2AssetCacheDesc {
        ReadFileFn readFile;
        uint32_t   workerThreads     = 2u;           ///< Clamped to [1, 4]
        uint32_t   maxModelsPerFlush = 8u;           ///< Bounded per-frame upload budget (models)
        uint64_t   maxBytesPerFlush  = 16ull << 20;  ///< Bounded per-frame upload budget (16 MiB)
        uint32_t   maxAnisotropy     = 8u;           ///< Clamped to device limits
    };

    struct M2CacheStats {
        uint32_t    modelsLoading        = 0u;
        uint32_t    modelsReady          = 0u;
        uint32_t    modelsFailed         = 0u;
        uint32_t    pendingUploadModels  = 0u;
        uint32_t    modelsWithLods       = 0u; ///< Ready models with at least one distance LOD skin (lods.size() > 1)
        uint32_t    totalLodSkins        = 0u; ///< Extra distance LOD skins resident across ready models
        uint32_t    modelsWithSkel       = 0u; ///< Ready models with an external .skel skeleton loaded
        uint32_t    externalAnimsLoaded  = 0u; ///< Cached external .anim files currently resident in memory
        uint32_t    externalAnimsLoading = 0u; ///< External .anim files currently streaming on worker threads
        uint32_t    uniqueTexturesLoaded = 0u;
        uint64_t    textureDedupHits     = 0u;
        uint64_t    textureFailures      = 0u;
        uint64_t    gpuMeshBytes         = 0u;
        uint64_t    gpuTextureBytes      = 0u;
        std::string firstTextureFailure;
    };

    struct FlushResult {
        uint32_t modelsUploaded   = 0u;
        uint32_t modelsFailed     = 0u;
        uint32_t texturesUploaded = 0u;
        uint64_t bytesUploaded    = 0u;
    };

    class M2AssetCache {
    public:
        M2AssetCache(rhi::Device& device,
                     rhi::Allocator& allocator,
                     core::Bindless& bindless,
                     M2AssetCacheDesc desc,
                     core::Frames* defaultFrames = nullptr);
        ~M2AssetCache();

        M2AssetCache(const M2AssetCache&) = delete;
        M2AssetCache& operator=(const M2AssetCache&) = delete;

        /// Non-blocking request to load an M2 model on background worker threads.
        /// Returns the normalized modelKey (auto-hashed if request.modelKey == 0).
        uint64_t RequestModel(const M2ModelRequest& request);

        /// Non-blocking lookup. Returns nullptr while Loading, Unloaded, or Failed.
        const GpuM2Model* Get(uint64_t modelKey) const noexcept;

        /// Current lifecycle state of @p modelKey.
        M2AssetState StateOf(uint64_t modelKey) const noexcept;

        /// Error message for a Failed model (empty otherwise).
        std::string LastError(uint64_t modelKey) const;

        /// Uploads bounded ready models & static BLP textures into GpuOnly VMA buffers/images.
        /// Must be called on the render thread outside any render pass, once per frame.
        FlushResult FlushPendingUploads(VkCommandBuffer cmd, core::Ring& staging, core::Frames* frames = nullptr);

        /// Moves worker-parsed external .anim payloads into render-thread storage without blocking.
        /// Returns the number of external animations that transitioned to Ready on this call.
        uint32_t DrainReadyAnims();

        /// Returns a stable ExternalAnimView for an external (non-inline) bone sequence if loaded,
        /// or enqueues an asynchronous worker load and returns nullptr while streaming.
        const animation::ExternalAnimView* GetOrRequestAnim(uint64_t modelKey,
                                                            uint32_t seqIndex,
                                                            uint64_t frameSerial = 0u,
                                                            bool* outJustLoaded = nullptr);

        /// Returns a stable ExternalAnimView for an external (non-inline) model-track (AFM2) section if loaded,
        /// or enqueues an asynchronous worker load and returns nullptr while streaming.
        const animation::ExternalAnimView* GetOrRequestModelAnim(uint64_t modelKey,
                                                                 uint32_t seqIndex,
                                                                 uint64_t frameSerial = 0u,
                                                                 bool* outJustLoaded = nullptr);

        /// Returns the bindless slot for a standalone replaceable BLP texture if resident,
        /// or enqueues an asynchronous worker load and returns core::kNoSlot while streaming.
        uint32_t GetOrRequestTexture(std::string_view blpPath, uint64_t* outTexKey = nullptr);

        /// Returns the bindless slot for a previously requested texture key, or core::kNoSlot if not ready.
        uint32_t GetTextureSlot(uint64_t texKey) const noexcept;

        /// Evicts a single model, deferring GPU destruction via @p frames (or immediately if null).
        bool Evict(uint64_t modelKey, core::Frames* frames = nullptr);

        /// Stops worker threads and releases all resident GPU resources.
        void Shutdown(core::Frames* frames = nullptr);

        /// Compact diagnostic summary of up to maxModels resident models and their resolved batch combiners.
        std::string DebugBatchSummary(uint32_t maxModels = 16u) const;

        /// Snapshot of current cache statistics.
        M2CacheStats Stats() const noexcept;

    private:
        struct PreparedTextureSlot {
            uint32_t          modelTextureIndex = 0u;
            uint64_t          textureKey        = 0u;
            std::string       normalizedPath;
            std::string       failureReason;
            core::PreparedBlp blp;
            bool              loaded            = false;
            bool              alreadyResident   = false;
        };

        struct StagedModel {
            uint64_t                         modelKey = 0u;
            std::string                      m2Path;
            bool                             ok = false;
            std::string                      error;
            vulkan::m2::M2ModelData              model;
            std::vector<vulkan::m2::M2SkinData>  skins;
            vulkan::m2::M2SkeletonData           skeleton;
            animation::PhysicsRig            physicsRig;
            bool                             hasSkeleton = false;
            bool                             isAnimated  = false;
            std::vector<uint32_t>            concatenatedIndices;
            std::vector<GpuM2SkinLod>        lods;
            std::vector<PreparedTextureSlot> staticTextures;
            uint64_t                         estimatedUploadBytes = 0u;
        };

        struct CachedTexture {
            rhi::Image  image;
            VkImageView view         = VK_NULL_HANDLE;
            uint32_t    bindlessSlot = core::kNoSlot;
            uint64_t    bytes        = 0u;
            uint32_t    refCount     = 0u;
        };

        struct AnimCacheKey {
            uint64_t modelKey = 0u;
            uint32_t seqIndex = 0u;
            bool operator==(const AnimCacheKey&) const noexcept = default;
        };

        struct AnimCacheKeyHash {
            size_t operator()(const AnimCacheKey& k) const noexcept {
                return static_cast<size_t>(k.modelKey ^ (static_cast<uint64_t>(k.seqIndex) * 0x9E3779B97F4A7C15ull));
            }
        };

        struct AnimLoadRequest {
            uint64_t                 modelKey = 0u;
            uint32_t                 seqIndex = 0u;
            std::vector<std::string> candidatePaths;
        };

        struct StagedAnim {
            uint64_t           modelKey = 0u;
            uint32_t           seqIndex = 0u;
            bool               ok       = false;
            vulkan::m2::M2AnimData data;
        };

        struct LoadedAnim {
            M2AssetState                state         = M2AssetState::Loading;
            vulkan::m2::M2AnimData          data;
            animation::ExternalAnimView boneView;
            animation::ExternalAnimView modelView;
            uint64_t                    readyFrame    = 0u;
            bool                        hasReadyFrame = false;
        };

        struct StandaloneTexRequest {
            uint64_t    texKey = 0u;
            std::string path;
            std::string normalizedPath;
        };

        struct StagedStandaloneTex {
            uint64_t          texKey = 0u;
            std::string       normalizedPath;
            std::string       failureReason;
            core::PreparedBlp blp;
            bool              loaded = false;
        };

        void StartWorkers();
        void WorkerLoop();
        StagedModel ExecuteLoad(M2ModelRequest request);
        bool LoadModelSkins(const M2ModelRequest& request,
                            StagedModel& out,
                            std::vector<uint8_t>& scratchBytes,
                            uint32_t& outTotalBatches);
        bool LoadModelSkeleton(const M2ModelRequest& request,
                               StagedModel& out,
                               std::vector<uint8_t>& scratchBytes);
        uint64_t PrepareModelStaticTextures(const M2ModelRequest& request,
                                            StagedModel& out,
                                            std::vector<uint8_t>& scratchBytes);
        void BuildGpuBatches(const StagedModel& staged,
                             const GpuM2Model& gpuModel,
                             std::vector<M2GpuBatch>& outBatches) const;
        bool FlushStagedModelUpload(StagedModel& staged,
                                    VkCommandBuffer cmd,
                                    core::Ring& staging,
                                    core::Frames* activeFrames,
                                    FlushResult& result,
                                    bool& anyBufferCopied);
        StagedAnim          ExecuteAnimLoad(AnimLoadRequest request);
        StagedStandaloneTex ExecuteStandaloneTexLoad(StandaloneTexRequest request);
        uint32_t            FlushStandaloneTextures(VkCommandBuffer cmd,
                                                    core::Ring& staging,
                                                    core::Frames* frames,
                                                    uint64_t& inOutBytesUploaded);

        uint32_t GetSamplerSlot(uint32_t textureFlags);
        bool UploadTexture(VkCommandBuffer cmd,
                           core::Ring& staging,
                           core::Frames* frames,
                           uint64_t texKey,
                           const core::PreparedBlp& blp,
                           uint32_t& outBindlessSlot,
                           uint64_t& outUploadedBytes);
        bool UploadBufferGpuOnly(VkCommandBuffer cmd,
                                 core::Ring& staging,
                                 const void* srcData,
                                 uint64_t sizeBytes,
                                 VkBufferUsageFlags usage,
                                 const char* name,
                                 rhi::Buffer& outBuffer);
        void DestroyModelResources(GpuM2Model& model, core::Frames* frames);
        void ReleaseTextureRef(uint64_t texKey, core::Frames* frames);

        rhi::Device*     m_device        = nullptr;
        rhi::Allocator*  m_allocator     = nullptr;
        core::Bindless*  m_bindless      = nullptr;
        core::Frames*    m_defaultFrames = nullptr;
        M2AssetCacheDesc m_desc;
        uint8_t          m_anisotropy    = 1u;

        // Render-thread owned GPU and streamed CPU animation tables.
        ankerl::unordered_dense::map<uint64_t, std::unique_ptr<GpuM2Model>>                        m_models;
        ankerl::unordered_dense::map<uint64_t, CachedTexture>                                      m_textures;
        ankerl::unordered_dense::map<uint64_t, std::string>                                        m_errors;
        ankerl::unordered_dense::map<AnimCacheKey, std::unique_ptr<LoadedAnim>, AnimCacheKeyHash>  m_loadedAnims;
        ankerl::unordered_dense::map<uint64_t, M2AssetState>                                       m_standaloneTexStates;
        uint32_t                                                                                   m_samplerSlots[4] = {
            core::kNoSlot, core::kNoSlot, core::kNoSlot, core::kNoSlot
        };

        uint32_t    m_modelsWithLods       = 0u;
        uint32_t    m_totalLodSkins        = 0u;
        uint32_t    m_modelsWithSkel       = 0u;
        uint32_t    m_externalAnimsLoaded  = 0u;
        uint32_t    m_externalAnimsLoading = 0u;
        uint64_t    m_textureDedupHits     = 0u;
        uint64_t    m_textureFailures      = 0u;
        uint64_t    m_gpuMeshBytes         = 0u;
        uint64_t    m_gpuTextureBytes      = 0u;
        std::string m_firstTextureFailure;

        // Worker pool & shared synchronization.
        mutable std::mutex                                     m_mutex;
        std::condition_variable                                m_cv;
        bool                                                   m_stopping       = false;
        uint32_t                                               m_activeWorkers  = 0u;
        std::vector<std::thread>                               m_workers;
        std::deque<M2ModelRequest>                             m_requestQueue;
        std::deque<StagedModel>                                m_readyQueue;
        std::deque<AnimLoadRequest>                            m_animRequestQueue;
        std::deque<StagedAnim>                                 m_readyAnimQueue;
        std::deque<StandaloneTexRequest>                       m_texRequestQueue;
        std::deque<StagedStandaloneTex>                        m_readyTexQueue;
        ankerl::unordered_dense::map<uint64_t, M2AssetState>   m_states;
        ankerl::unordered_dense::set<uint64_t>                 m_residentTextureKeys;
    };

} // namespace wxl::vulkan::render::m2

#endif
