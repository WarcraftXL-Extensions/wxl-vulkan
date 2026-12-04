// Native Vulkan 1.3 ADT Terrain Renderer:
// streams parsed wxl::vulkan::world::AdtTileData tiles into coalesced VMA vertex/index/metadata buffers +
// 256-layer 64x64 RGBA8 alpha-splat arrays, culls chunks via SIMD BoundsSoA frustum culling,
// emits 1 vkCmdDrawIndexedIndirect per tile (multiDrawIndirect) into MRT Dynamic Rendering:
//   - SV_Target0: hdrColor (RGBA16F) with 4-layer splat + optional height-blend + sun/ambient/fog + optional LightGrid
//   - SV_Target1: normalRoughness (A2B10G10R10_UNORM) smooth world normal + roughness for XeGTAO/SSR
//   - DepthStencil: hardware depth + Vulkan 1.3 dynamic stencil stamp (1 = Terrain)
// Also provides the GPU-driven GrassInstance / GrassPool foundation for CDetailDoodad migration.

#ifndef WXL_VULKAN_RENDER_TERRAIN_TERRAINRENDERER_HPP
#define WXL_VULKAN_RENDER_TERRAIN_TERRAINRENDERER_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/LightGrid.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"
#include "wxl/vulkan/world/AdtTile.hpp"
#include "wxl/vulkan/world/Culling.hpp"

struct WXL_HostSchedulerApi;

namespace wxl::vulkan::render::terrain {

    using TileHandle = uint32_t;
    inline constexpr TileHandle kInvalidTile = UINT32_MAX;

    using GrassTileHandle = uint32_t;
    inline constexpr GrassTileHandle kInvalidGrassTile = UINT32_MAX;

    /// Semantic 8-bit stencil category stamped by terrain (matches PostProcess.hlsl StencilCategoryPalette).
    inline constexpr uint32_t kTerrainStencilCategory = 1u;

    namespace ChunkMetaFlags {
        inline constexpr uint32_t HeightBlend = 1u << 0u;
    }

    /// Per-chunk GPU metadata record stored in a BDA-accessible SSBO (256 records per tile, 112 bytes each).
    struct alignas(16) ChunkDrawMeta {
        uint32_t firstIndex = 0u;
        uint32_t indexCount = 0u;
        int32_t  vertexOffset = 0;
        uint32_t flags = 0u;
        uint32_t textureSlots[4] = { core::kNoSlot, core::kNoSlot, core::kNoSlot, core::kNoSlot };
        uint32_t alphaSlot = core::kNoSlot; ///< Bindless Texture2DArray slot (256 layers x 64x64 RGBA8)
        uint32_t alphaLayer = 0u;           ///< Chunk slice index [0..255]
        uint32_t layerCount = 1u;           ///< Active layers [1..4]
        uint32_t pad0 = 0u;
        float    layerTint[4][4] = {        ///< Per-layer linear albedo/tint RGB + roughness in .a
            { 0.24f, 0.44f, 0.14f, 0.86f }, // Layer 0: grass
            { 0.42f, 0.30f, 0.18f, 0.90f }, // Layer 1: dirt
            { 0.38f, 0.36f, 0.35f, 0.78f }, // Layer 2: rock
            { 0.80f, 0.84f, 0.90f, 0.65f }, // Layer 3: snow
        };
    };
    static_assert(sizeof(ChunkDrawMeta) == 112, "ChunkDrawMeta must be 112 bytes to match Terrain.hlsl");
    static_assert(alignof(ChunkDrawMeta) == 16, "ChunkDrawMeta must be 16-byte aligned");

    /// GPU-driven grass / detail clutter instance record (32 bytes, ready for CDetailDoodad migration).
    struct alignas(16) GrassInstance {
        float pos[3] = { 0.0f, 0.0f, 0.0f };
        float scale = 1.0f;
        float normal[3] = { 0.0f, 0.0f, 1.0f };
        uint32_t variantAndTint = 0u;
    };
    static_assert(sizeof(GrassInstance) == 32, "GrassInstance must be 32 bytes");
    static_assert(alignof(GrassInstance) == 16, "GrassInstance must be 16-byte aligned");

    /// Per-tile GPU buffer allocation owned by GrassPool.
    struct GrassTileBuffer {
        rhi::Buffer instances;    ///< Storage/vertex buffer holding GrassInstance[capacity]
        rhi::Buffer drawIndirect; ///< VkDrawIndirectCommand buffer (16 bytes)
        uint32_t capacity = 0u;
        uint32_t count = 0u;
        bool alive = false;
    };

    /// GPU-driven grass/clutter instance pool with deferred safe VMA destruction.
    class GrassPool {
        public:
        GrassPool(rhi::Allocator& allocator, core::Frames* frames = nullptr);
        ~GrassPool();

        GrassPool(const GrassPool&) = delete;
        GrassPool& operator=(const GrassPool&) = delete;

        /// Allocates a per-tile GPU instance buffer + indirect draw args buffer.
        Result<GrassTileHandle> AllocateTile(uint32_t maxInstances, const char* label = "terrain-grass");

        /// Uploads @p instances (clamped to capacity) and updates the indirect draw count.
        Result<uint32_t> UploadInstances(GrassTileHandle handle,
                                         std::span<const GrassInstance> instances,
                                         uint32_t verticesPerBlade = 6u);

        /// Retires a tile's grass buffers safely (deferred via core::Frames when attached).
        void FreeTile(GrassTileHandle handle);

        const GrassTileBuffer* Get(GrassTileHandle handle) const;

        /// Retires every live allocation.
        void Clear();

        uint32_t ActiveCount() const noexcept;

        private:
        void RetireSlot(GrassTileBuffer& slot);

        rhi::Allocator* m_allocator = nullptr;
        core::Frames* m_frames = nullptr;
        std::vector<GrassTileBuffer> m_tiles;
    };

    /// Optional per-MTEX-entry material override supplied when uploading an ADT tile.
    struct TileLayerMaterial {
        uint32_t textureSlot = core::kNoSlot; ///< Bindless Texture2D slot (kNoSlot uses procedural albedo color)
        float color[3] = { 1.0f, 1.0f, 1.0f };
        float roughness = 0.85f;
    };

    /// Upload configuration for TerrainRenderer::UploadTile.
    struct TileUploadDesc {
        std::span<const TileLayerMaterial> materials;
        bool enableHeightBlend = false;
        uint32_t grassInstanceCapacity = 0u;
    };

    /// Resident GPU resources for one streamed 16x16 ADT tile.
    struct TerrainTileGpu {
        int32_t tileX = 0;
        int32_t tileY = 0;
        bool alive = false;
        bool uploadPending = false;

        rhi::Buffer vertexBuffer;    ///< Coalesced 256 * 145 TerrainVertex (GpuOnly)
        rhi::Buffer indexBuffer;     ///< Coalesced hole-aware uint32 indices (GpuOnly)
        rhi::Buffer chunkMetaBuffer; ///< Coalesced 256 ChunkDrawMeta SSBO (GpuOnly, BDA accessible)
        rhi::Buffer indirectBuffer;  ///< Per-frame-slot VkDrawIndexedIndirectCommand[3 * 256] (CpuToGpu)

        rhi::Image alphaArrayImage;           ///< 256-layer 64x64 RGBA8_UNORM (RGB=layers 1..3, A=MCSH shadow)
        VkImageView alphaArrayView = VK_NULL_HANDLE;
        uint32_t alphaBindlessSlot = core::kNoSlot;

        std::array<ChunkDrawMeta, world::kChunksPerTile> chunkMeta = {};
        world::BoundsSoA bounds; ///< 64-byte aligned chunk AABBs for SIMD frustum culling

        GrassTileHandle grassHandle = kInvalidGrassTile;
        uint32_t totalIndices = 0u;
    };

    /// Per-frame camera, lighting, fog, and render target parameters for TerrainRenderer::AddPass.
    struct TerrainPassDesc {
        frame::TargetHandle hdrColor = frame::kInvalidTarget;
        frame::TargetHandle normalRoughness = frame::kInvalidTarget;
        frame::TargetHandle depthStencil = frame::kInvalidTarget;

        float viewProj[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float view[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float cameraPos[3] = { 0.0f, 0.0f, 0.0f };
        float nearZ = 0.2f;
        float farZ = 1000.0f;

        float sunDir[3] = { 0.35f, 0.45f, 0.82f };
        float sunColor[3] = { 1.0f, 0.95f, 0.85f };
        float sunIntensity = 2.4f;
        float skyAmbient[3] = { 0.32f, 0.48f, 0.72f };
        float groundAmbient[3] = { 0.18f, 0.15f, 0.12f };
        float ambientIntensity = 0.45f;

        float fogColor[3] = { 0.55f, 0.68f, 0.82f };
        float fogStart = 250.0f;
        float fogEnd = 900.0f;
        float fogDensity = 0.0f;

        float heightBlendSharpness = 0.2f;

        bool clearColor = true;
        float clearHdrColor[4] = { 0.12f, 0.22f, 0.42f, 1.0f };
        bool clearDepthStencil = true;
        float clearDepth = 1.0f;
        uint32_t clearStencil = 0u;
        uint32_t stencilCategory = kTerrainStencilCategory;

        VkCullModeFlags cullMode = VK_CULL_MODE_NONE;
        bool depthTestEnable = true;
        bool depthWriteEnable = true;

        /// Optional Clustered Forward+ LightGrid for GPU point-light evaluation on terrain.
        const frame::LightGrid* lightGrid = nullptr;
        /// Optional host scheduler table for parallel culling.
        const WXL_HostSchedulerApi* scheduler = nullptr;
    };

    /// CPU/GPU culling and draw statistics recorded by the most recent Terrain pass execution.
    struct TerrainFrameStats {
        uint32_t loadedTiles = 0u;
        uint32_t testedChunks = 0u;
        uint32_t visibleChunks = 0u;
        uint32_t indirectDrawCalls = 0u;
        uint32_t drawnTriangles = 0u;
    };

    /// Native Vulkan 1.3 MRT terrain renderer with GPU tile streaming and SIMD frustum culling.
    class TerrainRenderer {
        public:
        static Result<std::unique_ptr<TerrainRenderer>> Create(rhi::Device& device,
                                                               rhi::Allocator& allocator,
                                                               core::Bindless& bindless,
                                                               core::Frames* frames = nullptr);
        ~TerrainRenderer();

        TerrainRenderer(const TerrainRenderer&) = delete;
        TerrainRenderer& operator=(const TerrainRenderer&) = delete;

        /// Uploads an AdtTileData tile into coalesced GPU buffers + 256-layer alpha Texture2DArray.
        /// Staging transfers execute automatically at the start of the next Terrain FrameGraph pass.
        Result<TileHandle> UploadTile(const world::AdtTileData& tile, const TileUploadDesc& desc = {});

        /// Retires a resident tile safely via core::Frames::Defer (or immediately if no Frames attached).
        void RemoveTile(TileHandle handle);

        /// Retires all resident tiles safely.
        void ClearTiles();

        /// Returns read-only GPU residency state for @p handle (null if invalid or removed).
        const TerrainTileGpu* GetTile(TileHandle handle) const;

        /// Appends the MRT Vulkan 1.3 dynamic-rendering terrain pass to @p graph.
        Result<uint32_t> AddPass(frame::FrameGraph& graph, const TerrainPassDesc& desc);

        GrassPool& Grass() noexcept {
            return *m_grassPool;
        }

        const GrassPool& Grass() const noexcept {
            return *m_grassPool;
        }

        uint32_t LoadedTileCount() const noexcept;

        const TerrainFrameStats& LastStats() const noexcept {
            return m_lastStats;
        }

        private:
        TerrainRenderer() = default;

        struct PipelineKey {
            VkFormat hdrFormat = VK_FORMAT_UNDEFINED;
            VkFormat normalFormat = VK_FORMAT_UNDEFINED;
            VkFormat depthFormat = VK_FORMAT_UNDEFINED;

            bool operator==(const PipelineKey&) const = default;
        };

        struct PipelineKeyHash {
            size_t operator()(const PipelineKey& k) const noexcept {
                size_t h = static_cast<size_t>(k.hdrFormat);
                h = h * 1099511628211ull ^ static_cast<size_t>(k.normalFormat);
                h = h * 1099511628211ull ^ static_cast<size_t>(k.depthFormat);
                return h;
            }
        };

        struct PendingUpload {
            TileHandle tileHandle = kInvalidTile;
            rhi::Buffer vertexStaging;
            rhi::Buffer indexStaging;
            rhi::Buffer metaStaging;
            rhi::Buffer alphaStaging;
            uint64_t vertexBytes = 0u;
            uint64_t indexBytes = 0u;
            uint64_t metaBytes = 0u;
        };

        Result<VkShaderModule> CreateShaderModule(const uint32_t* words, size_t bytes, const char* label);
        Result<VkPipeline> CreateTerrainPipeline(const PipelineKey& key);
        VkPipeline PipelineFor(VkFormat hdrFormat, VkFormat normalFormat, VkFormat depthFormat);
        void FlushPendingUploads(VkCommandBuffer cmd);
        void RetireTile(TerrainTileGpu& tile);
        void DiscardPendingUploadsFor(TileHandle handle);

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        core::Bindless* m_bindless = nullptr;
        core::Frames* m_frames = nullptr;

        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkShaderModule m_vsModule = VK_NULL_HANDLE;
        VkShaderModule m_psModule = VK_NULL_HANDLE;
        std::unordered_map<PipelineKey, VkPipeline, PipelineKeyHash> m_pipelines;

        uint32_t m_repeatSampler = core::kNoSlot;
        uint32_t m_clampSampler = core::kNoSlot;

        rhi::Buffer m_frameUniformsBuffer; ///< kMaxFramesInFlight slots of 512-byte aligned TerrainFrameUniforms
        std::vector<TerrainTileGpu> m_tiles;
        std::vector<PendingUpload> m_pendingUploads;
        std::unique_ptr<GrassPool> m_grassPool;

        world::CullResult m_cullScratch;
        TerrainFrameStats m_lastStats;
    };

} // namespace wxl::vulkan::render::terrain

#endif
