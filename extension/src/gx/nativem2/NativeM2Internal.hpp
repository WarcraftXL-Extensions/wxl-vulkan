/// Verified WoW 3.3.5a (12340) M2 memory offsets and shared types for the native M2 bridge.

#pragma once

#include "wxl/host/capture/NativeM2.hpp"

#include <wxl/offsets/CM2Model.hpp>
#include <wxl/offsets/CM2Scene.hpp>
#include <wxl/offsets/CM2SceneRender.hpp>
#include <wxl/offsets/CM2Shared.hpp>
#include <wxl/offsets/CTexture.hpp>
#include <wxl/offsets/M2Data.hpp>
#include <wxl/offsets/M2Element.hpp>
#include <wxl/offsets/M2ModelBone.hpp>
#include <wxl/offsets/M2Sequence.hpp>
#include <wxl/offsets/M2SkinProfile.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace wxl::vulkan::extension::gx::nativem2::detail
{
    namespace off = wxl::offsets;

    // Verified WoW 3.3.5a (12340) hook addresses and globals.
    inline constexpr uintptr_t kDrawBatchAddr       = off::CM2SceneRender::DrawBatch;       // 0x008203B0
    inline constexpr uintptr_t kDrawBatchDoodadAddr = off::CM2SceneRender::DrawBatchDoodad; // 0x00820AE0
    inline constexpr uintptr_t kSharedDtorAddr      = off::CM2Shared::CancelAllDeferredSequences::CM2Shared::dtor; // 0x0083D5B0
    inline constexpr uintptr_t kGxDevicePtrAddr     = 0x00C5DF88u; // g_theGxDevicePtr (CGxDevice*)

    // CM2SceneRender field offsets.
    inline constexpr size_t kRenderDataOff           = off::CM2SceneRender::fields::m_data;              // 0x48
    inline constexpr size_t kRenderCurElementOff     = off::CM2SceneRender::fields::m_curElement;        // 0x50
    inline constexpr size_t kRenderPrevElementOff    = off::CM2SceneRender::fields::m_prevElement;       // 0x54
    inline constexpr size_t kRenderCurTypeOff        = off::CM2SceneRender::fields::m_curType;           // 0x58
    inline constexpr size_t kRenderPrevTypeOff       = off::CM2SceneRender::fields::m_prevType;          // 0x5C
    inline constexpr size_t kRenderCurModelOff       = off::CM2SceneRender::fields::m_curModel;          // 0x60
    inline constexpr size_t kRenderPrevModelOff      = off::CM2SceneRender::fields::m_prevModel;         // 0x64
    inline constexpr size_t kRenderCurSharedOff      = off::CM2SceneRender::fields::m_curShared;         // 0x68
    inline constexpr size_t kRenderPrevSharedOff     = off::CM2SceneRender::fields::m_prevShared;        // 0x6C
    inline constexpr size_t kRenderCurLightingOff    = off::CM2SceneRender::fields::m_curLighting;       // 0x70
    inline constexpr size_t kRenderPrevLightingOff   = off::CM2SceneRender::fields::m_prevLighting;      // 0x74
    inline constexpr size_t kRenderPrevLocalLightOff = off::CM2SceneRender::fields::m_prevLocalLighting; // 0x7C
    inline constexpr size_t kRenderPrevFogModeOff    = off::CM2SceneRender::fields::m_prevFogMode;       // 0x84
    inline constexpr size_t kRenderCurBatchOff       = off::CM2SceneRender::fields::m_curBatch;          // 0x88
    inline constexpr size_t kRenderPrevBatchOff      = off::CM2SceneRender::fields::m_prevBatch;         // 0x8C
    inline constexpr size_t kRenderCurSkinSecOff     = off::CM2SceneRender::fields::m_curSkinSection;    // 0x90
    inline constexpr size_t kRenderPrevSkinSecOff    = off::CM2SceneRender::fields::m_prevSkinSection;   // 0x94
    inline constexpr size_t kRenderCurMaterialOff    = off::CM2SceneRender::fields::m_curMaterial;       // 0x98
    inline constexpr size_t kRenderPrevMaterialOff   = off::CM2SceneRender::fields::m_prevMaterial;      // 0x9C

    // CM2Lighting field offsets.
    inline constexpr size_t kLightFlagsOff      = 0x14; // u32 (bit 1 = SetupSunlight done, bit 3 = indoor)
    inline constexpr size_t kLightAmbientOff    = 0x54; // C3Vector m_sunAmbient (sRGB)
    inline constexpr size_t kLightDiffuseOff    = 0x60; // C3Vector m_sunDiffuse (sRGB)
    inline constexpr size_t kLightSunDirOff     = 0x78; // C3Vector m_sunDir (view space, FROM light TO surface)
    inline constexpr size_t kLightFogStartOff   = 0xA8; // float m_fogStart
    inline constexpr size_t kLightFogEndOff     = 0xAC; // float m_fogEnd
    inline constexpr size_t kLightFogScaleOff   = 0xB0; // float m_fogScale
    inline constexpr size_t kLightFogDensityOff = 0xB4; // float m_fogDensity
    inline constexpr size_t kLightFogColorOff   = 0xB8; // C3Vector m_fogColor (sRGB)

    // M2Element field offsets (sizeof == 0x44).
    inline constexpr size_t kElementSize           = off::M2Element::fields::kSize;         // 0x44
    inline constexpr size_t kElementModelOff       = 0x04;
    inline constexpr size_t kElementAlphaOff       = off::M2Element::fields::m_alpha;       // 0x0C
    inline constexpr size_t kElementIndexOff       = off::M2Element::fields::m_index;       // 0x18
    inline constexpr size_t kElementCountOff       = off::M2Element::fields::m_count;       // 0x1C
    inline constexpr size_t kElementDoodadKeyOff   = 0x20;
    inline constexpr size_t kElementBatchOff       = 0x28;
    inline constexpr size_t kElementSkinSectionOff = off::M2Element::fields::m_skinSection; // 0x2C

    // CM2Shared & CTexture field offsets.
    inline constexpr size_t kSharedFileNameOff     = off::CM2Shared::fields::m_fileName;           // 0x3C
    inline constexpr size_t kSharedFileNameHashOff = off::CM2Shared::fields::m_fileNameHash;       // 0x14C
    inline constexpr size_t kSharedDataOff         = off::CM2Shared::fields::m_data;               // 0x150
    inline constexpr size_t kSharedSkinDataOff     = off::CM2Shared::fields::m_skinData;           // 0x170
    inline constexpr size_t kSharedTexturesOff     = off::CM2Shared::fields::m_textures;           // 0x174
    inline constexpr size_t kSharedBillboardCntOff = off::CM2Shared::fields::m_billboardBoneCount; // 0x198
    inline constexpr size_t kTextureGxTexOff       = off::CTexture::fields::m_gxTex;               // 0x44
    inline constexpr size_t kTextureFilenameOff    = off::CTexture::fields::m_filename;            // 0x6C

    // CM2Model & CM2Scene field offsets.
    inline constexpr size_t kModelFFlagsOff          = off::CM2Model::fields::m_fFlags;          // 0x010
    inline constexpr size_t kModelSceneOff           = off::CM2Model::fields::m_scene;           // 0x028
    inline constexpr size_t kModelSharedOff          = 0x02C;
    inline constexpr size_t kModelAttachParentOff    = off::CM2Model::fields::m_attachParent;    // 0x048
    inline constexpr size_t kModelAttachmentIdOff    = off::CM2Model::fields::m_attachmentId;    // 0x050
    inline constexpr size_t kModelAttachmentIdxOff   = off::CM2Model::fields::m_attachmentIndex; // 0x054
    inline constexpr size_t kModelBonesOff           = off::CM2Model::fields::m_bones;           // 0x094
    inline constexpr size_t kModelBoneMatricesOff    = off::CM2Model::fields::m_boneMatrices;    // 0x098
    inline constexpr size_t kModelSkinSectionsOff    = off::CM2Model::fields::m_skinSections;    // 0x09C
    inline constexpr size_t kModelTexturesOff        = off::CM2Model::fields::m_textures;        // 0x0A4
    inline constexpr size_t kModelWorldTransformOff  = 0x0B4;
    inline constexpr size_t kModelMatrixF4Off        = off::CM2Model::fields::m_matrixF4;        // 0x0F4
    inline constexpr size_t kModelFadeAlphaOff       = 0x178;
    inline constexpr size_t kModelEffectiveAlphaOff  = 0x198;
    inline constexpr size_t kModelDiffuseColorOff    = 0x1A0;
    inline constexpr size_t kModelEmissiveColorOff   = 0x1AC;
    inline constexpr size_t kModelCurrentLightingOff = off::CM2Model::fields::m_currentLighting; // 0x2A8
    inline constexpr size_t kSceneTimeOff            = off::CM2Scene::fields::m_time;            // 0x00C
    inline constexpr size_t kSceneViewInvOff         = off::CM2Scene::fields::m_viewInv;         // 0x0C4

    // M2ModelBone field offsets (sizeof == 0xAC).
    inline constexpr size_t kM2ModelBoneSize         = off::M2ModelBone::fields::kSize;                 // 0xAC
    inline constexpr size_t kM2BoneSeqTimeOff        = 0x40;                                            // m_sequence.m_currentTime
    inline constexpr size_t kM2BoneSeqAnimIdxOff     = off::M2ModelBone::fields::m_sequence_m_animIndex;// 0x44
    inline constexpr size_t kM2BoneSecSeqTimeOff     = 0x64;                                            // m_secondarySequence.m_currentTime
    inline constexpr size_t kM2BoneSecSeqAnimIdxOff  = 0x68;                                            // m_secondarySequence.m_animIndex
    inline constexpr size_t kM2BoneProcXformOff      = off::M2ModelBone::fields::m_proceduralTransform; // 0x88
    inline constexpr size_t kM2BoneModelFlagsOff     = off::M2ModelBone::fields::m_flags;               // 0x8C
    inline constexpr size_t kM2BoneBlendEndOff       = 0x9C;                                            // m_blendEndTime
    inline constexpr size_t kM2BoneInvBlendDurOff    = 0xA0;                                            // m_invBlendDuration
    inline constexpr size_t kM2BoneBlendFactorOff    = off::M2ModelBone::fields::m_blendFactor;         // 0xA8

    // M2Data in-memory offsets.
    inline constexpr size_t   kM2MagicOff             = 0x000;
    inline constexpr size_t   kM2VersionOff           = 0x004;
    inline constexpr uint32_t kM2MagicMD20            = 0x3032444Du; // 'MD20'
    inline constexpr size_t   kM2SequencesOff         = off::M2Data::fields::m_sequences;  // 0x01C
    inline constexpr size_t   kM2BonesOff             = 0x02C;
    inline constexpr size_t   kM2ColorsOff            = 0x048;
    inline constexpr size_t   kM2TexturesOff          = 0x050;
    inline constexpr size_t   kM2TextureWeightsOff    = 0x058;
    inline constexpr size_t   kM2TextureTransformsOff = 0x060;
    inline constexpr size_t   kM2MaterialsOff         = 0x070;
    inline constexpr size_t   kM2TexLookupOff         = 0x080;
    inline constexpr size_t   kM2TexTranspLookupOff   = 0x090;
    inline constexpr size_t   kM2TexXformLookupOff    = 0x098;
    inline constexpr size_t   kM2SkinSectionsOff      = off::M2SkinProfile::fields::m_skinSections; // 0x01C
    inline constexpr size_t   kM2SkinBatchesOff       = off::M2SkinProfile::fields::m_batches;      // 0x024
    inline constexpr size_t   kM2BatchSize            = 0x18;
    inline constexpr size_t   kM2BatchFlagsOff        = 0x00;
    inline constexpr uint8_t  kM2BatchFlagProjected   = 0x20u;
    inline constexpr size_t   kM2BatchSubmeshIdxOff   = 0x04;
    inline constexpr size_t   kM2BatchColorIdxOff     = 0x08;
    inline constexpr size_t   kM2BatchTexCountOff     = 0x0E;
    inline constexpr size_t   kM2BatchTexComboOff     = 0x10;
    inline constexpr size_t   kM2BatchTranspComboOff  = 0x14;
    inline constexpr size_t   kM2BatchTexXformOff     = 0x16;

    // M2 record sizes & member offsets.
    inline constexpr size_t   kM2SequenceSize        = off::M2Sequence::fields::kSize;       // 0x40
    inline constexpr size_t   kM2SequenceFlagsOff    = off::M2Sequence::fields::m_flags;     // 0x0C
    inline constexpr size_t   kM2SequenceAliasOff    = off::M2Sequence::fields::m_aliasNext; // 0x3E
    inline constexpr uint32_t kM2SeqFlagInline       = 0x20u;
    inline constexpr uint32_t kM2SeqFlagIsAlias      = 0x40u;
    inline constexpr size_t   kM2CompBoneSize        = 0x58;
    inline constexpr size_t   kM2CompBoneFlagsOff    = 0x04;
    inline constexpr uint32_t kM2BoneBillboardMask   = 0x78u;
    inline constexpr size_t   kM2BoneTransTrackOff   = 0x10;
    inline constexpr size_t   kM2BoneRotTrackOff     = 0x24;
    inline constexpr size_t   kM2BoneScaleTrackOff   = 0x38;
    inline constexpr size_t   kM2TrackGlobalSeqOff   = 0x02;
    inline constexpr size_t   kM2TrackSeqTimesOff    = 0x04;
    inline constexpr size_t   kM2TrackSeqValuesOff   = 0x0C;
    inline constexpr size_t   kM2ColorSize           = 0x28;
    inline constexpr size_t   kM2TexTransformSize    = 0x3C;
    inline constexpr size_t   kM2TextureSize         = 0x10;
    inline constexpr size_t   kM2TextureWeightSize   = 0x14;
    inline constexpr size_t   kM2MaterialSize        = 0x04;
    inline constexpr size_t   kM2BatchShaderOff      = 0x02;
    inline constexpr size_t   kM2BatchGeosetIdxOff   = 0x06;
    inline constexpr size_t   kM2BatchMaterialIdxOff = 0x0A;
    inline constexpr uint32_t kMaxNativeM2Bones      = 256u;

    // wxl-modern-m2 LOD / fade tag sentinels.
    inline constexpr uint32_t kModernM2FadeMark  = 0xA5000000u;
    inline constexpr uint32_t kModernM2FadeMask  = 0xFF000000u;
    inline constexpr uint32_t kMaxDoodadSlots     = wxl::host::capture::kNativeM2MaxDrawWords * 64u;
    inline constexpr uint32_t kMaxBatchInstances  = 4096u;
    inline constexpr uint32_t kMaxLightingBuckets = 32u;

    enum class RejectReason : uint8_t
    {
        None = 0,
        Invalid,
        Bones,
        ExtAnim,
        Colors,
        TexXform,
        TexWeight,
        ReplTex,
    };

    struct M2MemArray
    {
        uint32_t count;
        uint32_t ptr;
    };
    static_assert(sizeof(M2MemArray) == 8);

    struct SharedEntry
    {
        const void*  dataPtr              = nullptr;
        uint32_t     fileNameHash         = 0u;
        uint64_t     modelKey             = 0u;
        uint64_t     dynamicStaticTexMask = 0ull; ///< Bitmask of type==0 textures requiring live GX texture overrides
        uint16_t     boneCount            = 0u;
        uint16_t     textureCount         = 0u;
        bool         multiSequence        = false;
        bool         hasReplTextures      = false;
        bool         eligible             = false;
        RejectReason rejectReason         = RejectReason::None;
    };

    struct PendingModel
    {
        uint64_t                 modelKey = 0u;
        std::string              m2Path;
        std::vector<std::string> texturePaths;
    };

    struct LightingBucket
    {
        bool                            used                = false;
        bool                            hasLighting         = false;
        bool                            isIndoor            = false;
        wxl::host::capture::NativeM2DrawHeader lighting            = {};
        bool                            hasFramePeakDiffuse = false;
        float                           framePeakDiffuse[3] = {};
        std::vector<uint64_t>           visibleBits;
        bool                            hasVisibleBits      = false;
    };

    struct PrevLightingPeak
    {
        bool  valid      = false;
        bool  isIndoor   = false;
        float ambient[3] = {};
        float diffuse[3] = {};
    };

    struct LightingPassState
    {
        LightingBucket   buckets[kMaxLightingBuckets]   = {};
        uint32_t         bucketCount                    = 0u;
        PrevLightingPeak prevPeaks[kMaxLightingBuckets] = {};
        uint32_t         prevPeakCount                  = 0u;
    };

    template <class T>
    inline T ReadAt(const void* base, size_t offset)
    {
        T v{};
        std::memcpy(&v, static_cast<const uint8_t*>(base) + offset, sizeof(T));
        return v;
    }

    inline uint64_t HashM2Path(std::string_view path) noexcept
    {
        uint64_t h = 0xCBF29CE484222325ull;
        for (char c : path)
        {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            else if (c == '/') c = '\\';
            h = (h ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
        }
        return h ? h : 1ull;
    }

    /// Normalizes a CTexture filename by stripping leading slashes and appending ".blp" when missing.
    std::string NormalizeTexturePath(std::string_view raw);

    /// Evaluates whether a CM2Shared qualifies as a rigid/animated native M2 doodad and extracts its texture paths.
    bool EvaluateSharedEligibility(const void* shared, SharedEntry& out, PendingModel& outModel);

    /// Returns true if @p batch uses a material blend mode and shader supported in the active native pass.
    bool IsBatchMaterialNativeEligible(const void* data, const void* batch, bool isTransparentPass) noexcept;

    /// Computes the quantized combined fade alpha byte (0..255) from element, model effective, and camera fade alphas.
    uint8_t ComputeQuantizedFadeAlpha(float elemAlpha,
                                      bool isModernLodFade,
                                      float effAlpha,
                                      float fadeAlpha) noexcept;

    /// Resets per-pass lighting buckets while preserving previous-frame peak diffuse references.
    void BeginLightingPass(LightingPassState& lp);

    /// Captures live CM2Lighting into one of up to kMaxLightingBuckets buckets (matching indoor flag + ambient <= 0.045).
    /// When @p explicitLighting is non-null, reads directly from it instead of self->m_curLighting.
    bool CaptureBatchLighting(const void* self,
                              LightingPassState& lp,
                              uint32_t& outBucketIdx,
                              uint8_t& outDiffuseScale,
                              const void* explicitLighting = nullptr);

    /// Snapshots per-bucket peak diffuse before flush so shadowed-first batches stay blink-free next frame.
    void RecordPrevLightingPeaks(LightingPassState& lp);

    /// Clears all active bucket visibility bits (and optionally releases vectors + peak history).
    void ClearLightingPass(LightingPassState& lp, bool releaseMemory);

} // namespace wxl::vulkan::extension::gx::nativem2::detail
