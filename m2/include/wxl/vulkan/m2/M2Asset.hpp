// Native x64 WoW M2 / MD21 / SKIN / SKEL / .anim binary parser.
// Pure CPU (no Vulkan dependency), supports both stock WotLK 3.3.5a (MD20 v264) and retail
// chunked models (MD21 v272-v274, wide 32-bit skin indices, external .skel + parent merge,
// chunked AFM2/AFSB/AFSA .anim). All track keyframes are stored in flat contiguous pools
// (zero per-keyframe heap allocations) with strict overflow-safe bounds checking.

#ifndef WXL_VULKAN_M2_M2ASSET_HPP
#define WXL_VULKAN_M2_M2ASSET_HPP

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::m2 {

    /// Packs a 4-character M2/SKEL/ANIM chunk tag (e.g. 'M','D','2','1') into little-endian uint32.
    constexpr uint32_t MakeM2Tag(char a, char b, char c, char d) noexcept {
        return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u) |
               (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
    }

    inline constexpr uint32_t kTagMD20 = MakeM2Tag('M', 'D', '2', '0');
    inline constexpr uint32_t kTagMD21 = MakeM2Tag('M', 'D', '2', '1');
    inline constexpr uint32_t kTagSKIN = MakeM2Tag('S', 'K', 'I', 'N');
    inline constexpr uint32_t kTagSFID = MakeM2Tag('S', 'F', 'I', 'D');
    inline constexpr uint32_t kTagTXID = MakeM2Tag('T', 'X', 'I', 'D');
    inline constexpr uint32_t kTagSKID = MakeM2Tag('S', 'K', 'I', 'D');
    inline constexpr uint32_t kTagAFID = MakeM2Tag('A', 'F', 'I', 'D');
    inline constexpr uint32_t kTagBFID = MakeM2Tag('B', 'F', 'I', 'D');
    inline constexpr uint32_t kTagPFID = MakeM2Tag('P', 'F', 'I', 'D');
    inline constexpr uint32_t kTagLDV1 = MakeM2Tag('L', 'D', 'V', '1');
    inline constexpr uint32_t kTagPFDC = MakeM2Tag('P', 'F', 'D', 'C');

    inline constexpr uint32_t kTagSKL1 = MakeM2Tag('S', 'K', 'L', '1');
    inline constexpr uint32_t kTagSKB1 = MakeM2Tag('S', 'K', 'B', '1');
    inline constexpr uint32_t kTagSKS1 = MakeM2Tag('S', 'K', 'S', '1');
    inline constexpr uint32_t kTagSKA1 = MakeM2Tag('S', 'K', 'A', '1');
    inline constexpr uint32_t kTagSKPD = MakeM2Tag('S', 'K', 'P', 'D');

    inline constexpr uint32_t kTagAFM2 = MakeM2Tag('A', 'F', 'M', '2');
    inline constexpr uint32_t kTagAFSB = MakeM2Tag('A', 'F', 'S', 'B');
    inline constexpr uint32_t kTagAFSA = MakeM2Tag('A', 'F', 'S', 'A');

    namespace M2GlobalFlags {
        inline constexpr uint32_t TiltX                   = 0x000001u;
        inline constexpr uint32_t TiltY                   = 0x000002u;
        inline constexpr uint32_t UseTextureCombinerCombo = 0x000008u;
        inline constexpr uint32_t LoadPhysData            = 0x000020u;
        inline constexpr uint32_t ChunkedAnimFiles        = 0x200000u;
    }

    namespace M2SequenceFlags {
        inline constexpr uint32_t InlineData = 0x000020u; ///< Track keyframes are stored inside .m2/.skel rather than external .anim
        inline constexpr uint32_t IsAlias    = 0x000040u; ///< Sequence aliases aliasNext
    }

    namespace M2BoneFlags {
        inline constexpr uint32_t Transformed = 0x000200u;
    }

    namespace M2TextureFlags {
        inline constexpr uint32_t WrapX = 0x01u;
        inline constexpr uint32_t WrapY = 0x02u;
    }

    /// Exact 48-byte GPU vertex layout matching on-disk M2Vertex.
    struct M2Vertex {
        float   pos[3]         = { 0.0f, 0.0f, 0.0f };
        uint8_t boneWeights[4] = { 0u, 0u, 0u, 0u };
        uint8_t boneIndices[4] = { 0u, 0u, 0u, 0u };
        float   normal[3]      = { 0.0f, 0.0f, 1.0f };
        float   uv0[2]         = { 0.0f, 0.0f };
        float   uv1[2]         = { 0.0f, 0.0f };
    };
    static_assert(sizeof(M2Vertex) == 48, "M2Vertex must match exact 48-byte GPU/on-disk layout");

    struct M2Material {
        uint16_t flags     = 0u;
        uint16_t blendMode = 0u;
    };
    static_assert(sizeof(M2Material) == 4, "M2Material must be 4 bytes");

    struct M2Texture {
        uint32_t    type       = 0u; ///< 0 = static filename/TXID, >0 = replaceable/character/dynamic
        uint32_t    flags      = 0u; ///< M2TextureFlags (WrapX, WrapY)
        std::string filename;        ///< Hardcoded BLP path (trimmed of trailing NULs)
        uint32_t    fileDataId = 0u; ///< Populated from TXID chunk if present
    };

    struct M2AnimFileEntry {
        uint16_t animId     = 0u;
        uint16_t subAnimId  = 0u;
        uint32_t fileDataId = 0u;
    };

    struct M2LodConfig {
        bool     present            = false;
        uint16_t flags              = 0u;
        uint16_t lodCount           = 1u;
        float    factor             = 0.0f;
        uint8_t  particleBoneLod[4] = {};
        uint32_t tail               = 0u;
    };

    struct M2Vec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };
    static_assert(sizeof(M2Vec3) == 12);

    struct M2CompQuat {
        int16_t x = 0;
        int16_t y = 0;
        int16_t z = 0;
        int16_t w = 32767;
    };
    static_assert(sizeof(M2CompQuat) == 8);

    struct M2Quat {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float w = 1.0f;
    };
    static_assert(sizeof(M2Quat) == 16);

    /// Per-sequence slice for one M2Track stored in M2TrackPool.
    /// When isExternal == 0, timeOffset/valueOffset index into M2TrackPool's flat vectors.
    /// When isExternal != 0, rawTimeFileOffset/rawValueFileOffset are byte offsets in the external .anim section.
    struct M2TrackSeqRange {
        uint32_t timeOffset         = 0u;
        uint32_t timeCount          = 0u;
        uint32_t valueOffset        = 0u;
        uint32_t valueCount         = 0u;
        uint32_t rawTimeFileOffset  = 0u;
        uint32_t rawValueFileOffset = 0u;
        uint8_t  isExternal         = 0u;
    };

    struct M2TrackHeader {
        uint16_t interpolationType = 0u;  ///< 0=None, 1=Linear, 2=Hermite, 3=Bezier
        int16_t  globalSequence    = -1;  ///< -1 (0xFFFF) = per-sequence, >= 0 = global sequence index
        uint32_t seqRangeOffset    = 0u;  ///< Start index in M2TrackPool::seqRanges
        uint32_t seqRangeCount     = 0u;  ///< Number of entries in M2TrackPool::seqRanges
    };

    /// Contiguous flat pool holding all track sequence ranges, timestamps, and typed keyframe values.
    struct M2TrackPool {
        std::vector<M2TrackSeqRange> seqRanges;
        std::vector<uint32_t>        timestamps;
        std::vector<M2Vec3>          vec3Values;
        std::vector<M2CompQuat>      compQuatValues;
        std::vector<M2Quat>          quatValues;
        std::vector<uint16_t>        fixed16Values;
        std::vector<uint8_t>         u8Values;

        void Clear();
    };

    struct M2Sequence {
        uint16_t id             = 0u;
        uint16_t variationIndex = 0u;
        uint32_t duration       = 0u;
        float    moveSpeed      = 0.0f;
        uint32_t flags          = 0u;
        uint32_t frequency      = 0u;
        uint32_t replayMin      = 0u;
        uint32_t replayMax      = 0u;
        uint32_t blendTime      = 0u;
        float    boundsMin[3]   = {};
        float    boundsMax[3]   = {};
        float    boundsRadius   = 0.0f;
        uint16_t variationNext  = 0xFFFFu;
        uint16_t aliasNext      = 0u;
        uint8_t  fromParentSkel = 0u; ///< 1 when inherited from a parent .skel via MergeParentSkel
    };

    struct M2Bone {
        int32_t       keyBoneId   = -1;
        uint32_t      flags       = 0u;
        int16_t       parentBone  = -1;
        uint16_t      submeshId   = 0u;
        uint32_t      boneNameCRC = 0u;
        M2TrackHeader translation; ///< M2Vec3
        M2TrackHeader rotation;    ///< M2CompQuat
        M2TrackHeader scale;       ///< M2Vec3
        float         pivot[3]    = {};
    };

    struct M2Attachment {
        uint32_t      id          = 0u;
        uint16_t      bone        = 0u;
        uint16_t      unknown     = 0u;
        float         position[3] = {};
        M2TrackHeader animateAttached; ///< uint8_t
    };

    struct M2Color {
        M2TrackHeader color; ///< M2Vec3
        M2TrackHeader alpha; ///< uint16_t (fixed16)
    };

    struct M2TextureWeight {
        M2TrackHeader weight; ///< uint16_t (fixed16)
    };

    struct M2TextureTransform {
        M2TrackHeader translation; ///< M2Vec3
        M2TrackHeader rotation;    ///< M2Quat (16-byte C4Quaternion)
        M2TrackHeader scale;       ///< M2Vec3
    };

    /// Parsed .m2 model data (supports both MD20 v264 and chunked MD21 v272-v274).
    struct M2ModelData {
        uint32_t    version         = 0u;
        bool        isChunkedMd21   = false;
        std::string name;
        uint32_t    globalFlags     = 0u;
        uint32_t    numSkinProfiles = 0u;

        float boundingBoxMin[3]     = {};
        float boundingBoxMax[3]     = {};
        float boundingSphereRadius  = 0.0f;
        float collisionBoxMin[3]    = {};
        float collisionBoxMax[3]    = {};
        float collisionSphereRadius = 0.0f;

        std::vector<M2Vertex>   vertices;
        std::vector<M2Material> materials;
        std::vector<M2Texture>  textures;

        std::vector<uint16_t> boneLookup;
        std::vector<uint16_t> texLookup;
        std::vector<int16_t>  texUnitLookup;
        std::vector<uint16_t> texTransparencyLookup;
        std::vector<uint16_t> texTransformLookup;
        std::vector<uint16_t> texCombinerCombos;
        std::vector<int16_t>  texReplacableLookup;
        std::vector<int16_t>  keyBoneLookup;
        std::vector<int16_t>  sequenceLookup;
        std::vector<int16_t>  attachmentLookup;

        std::vector<uint32_t>           globalSequences;
        std::vector<M2Sequence>         sequences;
        std::vector<M2Bone>             bones;
        std::vector<M2Attachment>       attachments;
        std::vector<M2Color>            colors;
        std::vector<M2TextureWeight>    texWeights;
        std::vector<M2TextureTransform> texTransforms;
        M2TrackPool                     tracks;

        // Auxiliary chunks present in MD21 retail models
        std::vector<uint32_t>        skinFileIds;      ///< First numSkinProfiles entries of SFID
        std::vector<uint32_t>        lodSkinFileIds;   ///< Remaining entries of SFID (distance LODs)
        std::vector<uint32_t>        textureFileIds;   ///< TXID entries
        uint32_t                     skeletonFileId = 0u; ///< SKID
        std::vector<M2AnimFileEntry> animFileIds;      ///< AFID
        std::vector<uint32_t>        boneFileIds;      ///< BFID
        uint32_t                     physicsFileId  = 0u; ///< PFID
        M2LodConfig                  lodConfig;        ///< LDV1
        std::vector<uint8_t>         pfdcBytes;        ///< Raw PFDC physics chunk preserved unparsed
    };

    /// Parsed submesh record from a .skin file with wide 32-bit start offsets resolved.
    struct M2Submesh {
        uint16_t geosetId        = 0u;
        uint16_t level           = 0u;
        uint32_t indexStart      = 0u; ///< 32-bit offset into M2SkinData::indices
        uint32_t indexCount      = 0u;
        uint32_t vertexStart     = 0u; ///< 32-bit resolved start within the skin's vertex table
        uint32_t vertexCount     = 0u;
        uint16_t boneCount       = 0u;
        uint16_t boneComboIndex  = 0u;
        uint16_t boneInfluences  = 0u;
        uint16_t centerBoneIndex = 0u;
        float    centerBounds[3] = {};
        float    sortCenter[3]   = {};
        float    sortRadius      = 0.0f;
    };

    /// Parsed draw batch (texture unit) record from a .skin file.
    struct M2Batch {
        uint8_t  flags                  = 0u;
        int8_t   priorityPlane          = 0;
        uint16_t shaderId               = 0u;
        uint16_t submeshIndex           = 0u;
        uint16_t geosetIndex            = 0u;
        uint16_t colorIndex             = 0xFFFFu;
        uint16_t materialIndex          = 0u;
        uint16_t materialLayer          = 0u;
        uint16_t textureCount           = 0u;
        uint16_t textureComboIndex      = 0u;
        uint16_t texCoordComboIndex     = 0u;
        uint16_t transparencyComboIndex = 0u;
        uint16_t texTransformComboIndex = 0u;
    };

    /// Parsed .skin file with flat 32-bit indices addressing M2ModelData::vertices directly.
    struct M2SkinData {
        std::vector<uint32_t>  indices;
        std::vector<M2Submesh> submeshes;
        std::vector<M2Batch>   batches;
        uint32_t               boneCountMax     = 0u;
        uint32_t               vertexOffset     = 0u;
        bool                   usedWideIndices  = false;
        bool                   usedWideVertices = false;
    };

    /// Parsed external .skel file (SKL1 / SKB1 / SKS1 / SKA1 / SKPD / AFID / BFID).
    struct M2SkeletonData {
        uint32_t                     flags            = 0u;
        std::string                  name;
        uint32_t                     parentSkeletonId = 0u;
        uint32_t                     ownSequenceCount = 0u;
        std::vector<uint32_t>        globalSequences;
        std::vector<M2Sequence>      sequences;
        std::vector<int16_t>         sequenceLookup;
        std::vector<M2Bone>          bones;
        std::vector<int16_t>         keyBoneLookup;
        std::vector<M2Attachment>    attachments;
        std::vector<int16_t>         attachmentLookup;
        std::vector<M2AnimFileEntry> animFileIds;
        std::vector<M2AnimFileEntry> parentAnimFileIds;
        std::vector<uint32_t>        boneFileIds;
        M2TrackPool                  tracks;
    };

    /// Parsed .anim file (stock raw payload or retail chunked AFM2 / AFSB / AFSA).
    struct M2AnimData {
        bool                 isChunked              = false;
        bool                 hasDistinctBones       = false;
        bool                 hasDistinctAttachments = false;
        std::vector<uint8_t> modelData;      ///< AFM2 payload (or entire raw .anim buffer)
        std::vector<uint8_t> boneData;       ///< AFSB payload when hasDistinctBones == true
        std::vector<uint8_t> attachmentData; ///< AFSA payload when hasDistinctAttachments == true

        std::span<const uint8_t> ModelSection() const noexcept {
            return modelData;
        }
        std::span<const uint8_t> BoneSection() const noexcept {
            return hasDistinctBones ? std::span<const uint8_t>(boneData) : std::span<const uint8_t>(modelData);
        }
        std::span<const uint8_t> AttachmentSection() const noexcept {
            return hasDistinctAttachments ? std::span<const uint8_t>(attachmentData) : std::span<const uint8_t>(modelData);
        }
    };

    /// Normalizes a WoW asset path to lowercase with backslash separators.
    std::string NormalizeM2Path(std::string_view path);

    /// Deterministic 64-bit FNV-1a hash of a normalized WoW asset path.
    uint64_t HashM2Path(std::string_view path) noexcept;

    /// Parses a WoW .m2 file (WotLK MD20 v264 or retail chunked MD21 v272-v274).
    bool ParseM2(std::span<const uint8_t> bytes, M2ModelData& out, std::string& error);

    /// Parses a WoW .skin file into flat 32-bit indices addressing M2ModelData::vertices directly.
    /// Pass @p isLodSkin = true for distance LOD skins (_lodNN.skin) where header+0x2C holds vertexOffset.
    bool ParseM2Skin(std::span<const uint8_t> bytes,
                     uint32_t modelVertexCount,
                     M2SkinData& out,
                     std::string& error,
                     bool isLodSkin = false);

    /// Parses a retail external .skel file (SKL1, SKS1, SKB1, SKA1, SKPD, AFID, BFID).
    bool ParseM2Skel(std::span<const uint8_t> bytes, M2SkeletonData& out, std::string& error);

    /// Merges a parent skeleton's sequences, tracks, lookups, and AFID entries into @p child.
    bool MergeParentSkel(M2SkeletonData& child, const M2SkeletonData& parent, std::string* error = nullptr);

    /// Parses a stock raw or retail chunked (AFM2/AFSB/AFSA) .anim file.
    bool ParseM2Anim(std::span<const uint8_t> bytes, M2AnimData& out, std::string& error);

} // namespace wxl::vulkan::m2

#endif
