// WoW 3.3.5a (WotLK) & split-ADT terrain tile parser and mesh builder:
// pure CPU (no Vulkan dependency), parses reversed-FourCC IFF chunks (MVER, MHDR, MTEX, MCNK x 256
// with MCVT, MCNR, MCLY, MCAL [8-bit uncompressed, 4-bit packed, and RLE], and MCSH), computes
// world-space chunk AABBs for wxl::vulkan::world::BoundsSoA SIMD culling, builds compact 40-byte
// GPU vertices + hole-aware triangle indices, and provides a deterministic synthetic hill tile
// generator for CPU and GPU unit tests.

#ifndef WXL_VULKAN_WORLD_ADTTILE_HPP
#define WXL_VULKAN_WORLD_ADTTILE_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "wxl/vulkan/world/Components.hpp"

namespace wxl::vulkan::world {

    /// Exact WoW ADT geometric constants (yards, WoW Z-up world coordinates).
    inline constexpr uint32_t kAdtChunksPerSide     = 16u;
    inline constexpr uint32_t kChunksPerTile        = kAdtChunksPerSide * kAdtChunksPerSide; ///< 256 chunks per tile
    inline constexpr float    kTileSize             = 533.33333f;                            ///< 1600 / 3 yd
    inline constexpr float    kChunkSize            = 33.33333f;                             ///< 100 / 3 yd
    inline constexpr float    kUnitSize             = kChunkSize / 8.0f;                     ///< 4.1666665 yd
    inline constexpr float    kMapOriginOffset      = 32.0f * kTileSize;                     ///< 17066.666 yd

    inline constexpr uint32_t kOuterGridSize        = 9u;
    inline constexpr uint32_t kInnerGridSize        = 8u;
    inline constexpr uint32_t kVerticesPerChunk     = 145u; ///< 9x9 outer + 8x8 inner interleaved MCVT vertices
    inline constexpr uint32_t kQuadsPerSide         = 8u;
    inline constexpr uint32_t kQuadsPerChunk        = 64u;
    inline constexpr uint32_t kTrianglesPerQuad     = 4u;
    inline constexpr uint32_t kMaxTrianglesPerChunk = kQuadsPerChunk * kTrianglesPerQuad;    ///< 256 tris
    inline constexpr uint32_t kMaxIndicesPerChunk   = kMaxTrianglesPerChunk * 3u;            ///< 768 indices

    inline constexpr uint32_t kMaxLayersPerChunk    = 4u;
    inline constexpr uint32_t kAlphaMapResolution   = 64u;
    inline constexpr uint32_t kAlphaMapBytes        = kAlphaMapResolution * kAlphaMapResolution; ///< 4096 bytes
    inline constexpr uint32_t kShadowMapBytes       = 512u;                                      ///< 64x64 1-bit MCSH

    /// MCLY layer flags (WotLK 3.3.5a).
    namespace AdtLayerFlags {
        inline constexpr uint32_t UseAlphaMap        = 0x100u;
        inline constexpr uint32_t AlphaMapCompressed = 0x200u;
    }

    /// MCNK header flags (WotLK 3.3.5a).
    namespace AdtChunkFlags {
        inline constexpr uint32_t HasMcsh         = 0x0001u;
        inline constexpr uint32_t Impass          = 0x0002u;
        inline constexpr uint32_t HasMccv         = 0x0040u;
        inline constexpr uint32_t DoNotFixAlpha   = 0x8000u;
        inline constexpr uint32_t HighResHoles    = 0x10000u;
    }

    /// Packs a 4-character WoW IFF tag (e.g. 'M','V','E','R') into the little-endian uint32 stored on disk
    /// (where bytes appear reversed as 'R','E','V','M').
    constexpr uint32_t MakeAdtFourCC(char a, char b, char c, char d) noexcept {
        return (static_cast<uint32_t>(static_cast<uint8_t>(a)) << 24u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 16u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 8u) |
               static_cast<uint32_t>(static_cast<uint8_t>(d));
    }

    inline constexpr uint32_t kMagicMVER = MakeAdtFourCC('M', 'V', 'E', 'R');
    inline constexpr uint32_t kMagicMHDR = MakeAdtFourCC('M', 'H', 'D', 'R');
    inline constexpr uint32_t kMagicMCIN = MakeAdtFourCC('M', 'C', 'I', 'N');
    inline constexpr uint32_t kMagicMTEX = MakeAdtFourCC('M', 'T', 'E', 'X');
    inline constexpr uint32_t kMagicMCNK = MakeAdtFourCC('M', 'C', 'N', 'K');
    inline constexpr uint32_t kMagicMCVT = MakeAdtFourCC('M', 'C', 'V', 'T');
    inline constexpr uint32_t kMagicMCNR = MakeAdtFourCC('M', 'C', 'N', 'R');
    inline constexpr uint32_t kMagicMCLY = MakeAdtFourCC('M', 'C', 'L', 'Y');
    inline constexpr uint32_t kMagicMCAL = MakeAdtFourCC('M', 'C', 'A', 'L');
    inline constexpr uint32_t kMagicMCSH = MakeAdtFourCC('M', 'C', 'S', 'H');

    /// Single texture layer descriptor from MCLY (16 bytes).
    struct AdtLayer {
        uint32_t textureId = 0u;   ///< Index into AdtTileData::textureNames
        uint32_t flags = 0u;       ///< AdtLayerFlags bitmask
        uint32_t alphaOffset = 0u; ///< Byte offset within MCAL payload
        uint32_t effectId = 0u;    ///< GroundEffectTexture.dbc ID
    };
    static_assert(sizeof(AdtLayer) == 16, "AdtLayer must match 16-byte MCLY record");

    /// Decoded terrain data for one of the 256 MCNK chunks in an ADT tile.
    struct AdtChunkData {
        uint8_t cx = 0u;
        uint8_t cy = 0u;
        uint32_t flags = 0u;
        uint32_t areaId = 0u;
        float basePos[3] = { 0.0f, 0.0f, 0.0f }; ///< MCNK world origin (X, Y, Z; Z-up)
        float heights[kVerticesPerChunk] = {};   ///< MCVT relative heights in interleaved 9+8 row order
        int8_t normals[kVerticesPerChunk * 3u] = {}; ///< MCNR signed normals [-127, 127]
        uint16_t holes = 0u;                     ///< 4x4 low-res hole bitmask: bit (qy/2)*4 + (qx/2)
        uint32_t layerCount = 0u;                ///< 1..4 active layers (0 if untextured)
        std::array<AdtLayer, kMaxLayersPerChunk> layers = {};
        uint8_t alphaMaps[3][kAlphaMapBytes] = {}; ///< Decoded 64x64 8-bit alpha weights for layers 1..3
        uint8_t shadowMap[kShadowMapBytes] = {};   ///< Raw 64x64 1-bit MCSH baked shadow map
        bool hasShadowMap = false;
        float minBounds[3] = { 0.0f, 0.0f, 0.0f }; ///< World-space AABB min (ready for BoundsSoA)
        float maxBounds[3] = { 0.0f, 0.0f, 0.0f }; ///< World-space AABB max (ready for BoundsSoA)
    };

    /// Complete parsed ADT tile (16x16 chunks + MTEX texture list).
    struct AdtTileData {
        int32_t tileX = 0;
        int32_t tileY = 0;
        uint32_t version = 18u;
        uint32_t mhdrFlags = 0u;
        std::vector<std::string> textureNames;
        std::array<AdtChunkData, kChunksPerTile> chunks = {};
        uint32_t validChunkMask[8] = {};

        bool IsChunkValid(uint32_t chunkIndex) const noexcept {
            if (chunkIndex >= kChunksPerTile) {
                return false;
            }
            return (validChunkMask[chunkIndex >> 5u] & (1u << (chunkIndex & 31u))) != 0u;
        }

        void SetChunkValid(uint32_t chunkIndex) noexcept {
            if (chunkIndex < kChunksPerTile) {
                validChunkMask[chunkIndex >> 5u] |= (1u << (chunkIndex & 31u));
            }
        }

        uint32_t ValidChunkCount() const noexcept;
    };

    /// Compact 40-byte GPU terrain vertex produced by BuildChunkMesh.
    struct TerrainVertex {
        float pos[3]     = { 0.0f, 0.0f, 0.0f }; ///< World-space position (X, Y, Z; Z-up)
        float normal[3]  = { 0.0f, 0.0f, 1.0f }; ///< Unit world-space normal
        float uv[2]      = { 0.0f, 0.0f };       ///< Tiling detail texture UV [0..8]
        float alphaUv[2] = { 0.0f, 0.0f };       ///< Chunk alpha-splat UV [0..1]
    };
    static_assert(sizeof(TerrainVertex) == 40, "TerrainVertex must be 40 bytes");

    /// Parameters for MakeSyntheticAdtTile procedural test terrain generation.
    struct SyntheticAdtDesc {
        float baseHeight = 0.0f;
        float hillAmplitude = 20.0f;
        float hillFrequency = 0.03f;
        bool populateCenterHole = true;
        uint8_t holeChunkX = 8u;
        uint8_t holeChunkY = 8u;
        uint16_t holeMask = 0xFFFFu; ///< Full center-chunk hole by default for unmistakable hole verification
    };

    /// Recomputes world-space AABB (minBounds / maxBounds) for @p chunk from basePos and heights[145].
    void RecomputeChunkBounds(AdtChunkData& chunk) noexcept;

    /// Decodes a single WoW 3.3.5a MCAL layer alpha map into 64x64 8-bit @p outAlpha (4096 bytes).
    /// Supports all 3 WotLK encodings: RLE compressed (flags & 0x200), 8-bit 4096-byte uncompressed,
    /// and 4-bit 2048-byte packed (expanded to [0, 255] via nibble * 17).
    bool DecodeAdtAlphaMap(std::span<const uint8_t> mcalSlice,
                           uint32_t layerFlags,
                           uint8_t outAlpha[kAlphaMapBytes],
                           bool forceBigAlpha = false) noexcept;

    /// Parses a WoW 3.3.5a (WotLK) or Cataclysm+ root .adt binary buffer into @p out.
    /// Returns true on success; on failure writes a diagnostic to @p error (when non-null).
    bool ParseAdt(std::span<const uint8_t> bytes,
                  int32_t tileX,
                  int32_t tileY,
                  AdtTileData& out,
                  std::string* error = nullptr);

    /// Overlays a split-ADT *_tex0.adt buffer (MTEX + headerless MCNK containing MCLY/MCAL/MCSH)
    /// onto an already-parsed root AdtTileData.
    bool ParseAdtTex0(std::span<const uint8_t> bytes,
                      AdtTileData& inOut,
                      std::string* error = nullptr);

    /// Generates a deterministic rolling-hills 16x16 ADT tile with 4 texture layers, smooth alpha
    /// splat weights, analytic normals, and an optional test hole mask (no external MPQ required).
    /// Returned heap-allocated because AdtTileData is ~3.5 MiB (256 chunks x 3x64x64 alpha maps).
    std::unique_ptr<AdtTileData> MakeSyntheticAdtTile(int32_t tileX,
                                                      int32_t tileY,
                                                      const SyntheticAdtDesc& desc = {});

    /// Populates @p out in place with a deterministic rolling-hills 16x16 synthetic ADT tile.
    void FillSyntheticAdtTile(int32_t tileX,
                              int32_t tileY,
                              AdtTileData& out,
                              const SyntheticAdtDesc& desc = {});

    /// Builds 145 compact GPU vertices and hole-aware triangle indices (local indices in [0, 144])
    /// for @p chunk. Clears @p outVertices and @p outIndices before writing.
    void BuildChunkMesh(const AdtChunkData& chunk,
                        std::vector<TerrainVertex>& outVertices,
                        std::vector<uint32_t>& outIndices);

    /// Populates a 64-byte aligned BoundsSoA with all 256 chunks of @p tile ready for wxl::vulkan::world::CullVisible.
    /// Valid chunks with non-empty geometry receive VisibilityBits::Visible | VisibilityBits::Static;
    /// invalid or fully-holed chunks receive VisibilityBits::Culled.
    void BuildTileBoundsSoA(const AdtTileData& tile, BoundsSoA& outBounds);

} // namespace wxl::vulkan::world

#endif
