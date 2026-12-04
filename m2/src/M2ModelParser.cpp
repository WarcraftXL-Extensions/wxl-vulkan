// Native x64 WoW M2 / MD21 model parser and path hashing.

#include "M2Binary.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace wxl::vulkan::m2 {

    using namespace detail;

    void M2TrackPool::Clear() {
        seqRanges.clear();
        timestamps.clear();
        vec3Values.clear();
        compQuatValues.clear();
        quatValues.clear();
        fixed16Values.clear();
        u8Values.clear();
    }

    std::string NormalizeM2Path(std::string_view path) {
        std::string out(path);
        for (char& c : out) {
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            } else if (c == '/') {
                c = '\\';
            }
        }
        return out;
    }

    uint64_t HashM2Path(std::string_view path) noexcept {
        uint64_t h = 0xCBF29CE484222325ull;
        for (char c : path) {
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            } else if (c == '/') {
                c = '\\';
            }
            h = (h ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
        }
        return h;
    }

    bool ParseM2(std::span<const uint8_t> bytes, M2ModelData& out, std::string& error) {
        out = {};
        error.clear();

        if (bytes.size() < 8u) {
            error = "M2 buffer too small (< 8 bytes)";
            return false;
        }

        std::span<const uint8_t> md20;
        std::vector<uint32_t>    rawSfid;

        const uint32_t topMagic = RdU32(bytes, 0u);
        if (topMagic == kTagMD20) {
            out.isChunkedMd21 = false;
            md20              = bytes;
        } else if (topMagic == kTagMD21) {
            out.isChunkedMd21 = true;
            std::vector<ChunkSlice> chunks;
            if (!ScanChunks(bytes, chunks, error)) {
                return false;
            }
            for (const ChunkSlice& c : chunks) {
                switch (c.tag) {
                    case kTagMD21:
                        if (md20.empty()) {
                            md20 = c.data;
                        }
                        break;
                    case kTagSFID:
                        if (!ParseU32Chunk(c.data, rawSfid, error, "SFID")) {
                            return false;
                        }
                        break;
                    case kTagTXID:
                        if (!ParseU32Chunk(c.data, out.textureFileIds, error, "TXID")) {
                            return false;
                        }
                        break;
                    case kTagSKID:
                        if (c.data.size() < 4u) {
                            error = "SKID chunk shorter than 4 bytes";
                            return false;
                        }
                        out.skeletonFileId = RdU32(c.data, 0u);
                        break;
                    case kTagAFID:
                        if (!ParseAfidChunk(c.data, out.animFileIds, error)) {
                            return false;
                        }
                        break;
                    case kTagBFID:
                        if (!ParseU32Chunk(c.data, out.boneFileIds, error, "BFID")) {
                            return false;
                        }
                        break;
                    case kTagPFID:
                        if (c.data.size() < 4u) {
                            error = "PFID chunk shorter than 4 bytes";
                            return false;
                        }
                        out.physicsFileId = RdU32(c.data, 0u);
                        break;
                    case kTagLDV1:
                        if (c.data.size() != 16u) {
                            error = std::format("LDV1 chunk size {} != 16", c.data.size());
                            return false;
                        }
                        out.lodConfig.present  = true;
                        out.lodConfig.flags    = RdU16(c.data, 0u);
                        out.lodConfig.lodCount = RdU16(c.data, 2u);
                        out.lodConfig.factor   = RdF32(c.data, 4u);
                        std::memcpy(out.lodConfig.particleBoneLod, c.data.data() + 8u, 4u);
                        out.lodConfig.tail     = RdU32(c.data, 12u);
                        break;
                    case kTagPFDC:
                        out.pfdcBytes.assign(c.data.begin(), c.data.end());
                        break;
                    default:
                        break;
                }
            }
            if (md20.empty()) {
                error = "MD21 container missing MD21 payload chunk";
                return false;
            }
        } else {
            error = std::format("invalid M2 magic 0x{:08X} (expected MD20 or MD21)", topMagic);
            return false;
        }

        if (md20.size() < kMd20MinHeaderSize) {
            error = std::format("MD20 payload too small ({} < {})", md20.size(), kMd20MinHeaderSize);
            return false;
        }
        if (RdU32(md20, 0x00u) != kTagMD20) {
            error = std::format("MD21 payload does not begin with MD20 magic (got 0x{:08X})", RdU32(md20, 0x00u));
            return false;
        }

        out.version = RdU32(md20, 0x04u);
        if (out.version < kMinMd20Version || out.version > kMaxMd20Version) {
            error = std::format("unsupported M2 version {}", out.version);
            return false;
        }

        if (!ReadString(md20, RdArray(md20, 0x08u), out.name, error, "model.name")) {
            return false;
        }

        out.globalFlags     = RdU32(md20, 0x10u);
        out.numSkinProfiles = RdU32(md20, 0x44u);

        for (int k = 0; k < 3; ++k) {
            out.boundingBoxMin[k]  = RdF32(md20, 0x0A0u + static_cast<size_t>(k) * 4u);
            out.boundingBoxMax[k]  = RdF32(md20, 0x0ACu + static_cast<size_t>(k) * 4u);
            out.collisionBoxMin[k] = RdF32(md20, 0x0BCu + static_cast<size_t>(k) * 4u);
            out.collisionBoxMax[k] = RdF32(md20, 0x0C8u + static_cast<size_t>(k) * 4u);
        }
        out.boundingSphereRadius  = RdF32(md20, 0x0B8u);
        out.collisionSphereRadius = RdF32(md20, 0x0D4u);

        if (!rawSfid.empty()) {
            const size_t baseCount = (std::min)(static_cast<size_t>(out.numSkinProfiles), rawSfid.size());
            out.skinFileIds.assign(rawSfid.begin(), rawSfid.begin() + static_cast<std::ptrdiff_t>(baseCount));
            if (rawSfid.size() > baseCount) {
                out.lodSkinFileIds.assign(rawSfid.begin() + static_cast<std::ptrdiff_t>(baseCount), rawSfid.end());
            }
        }

        if (!ReadPodVector(md20, RdArray(md20, 0x14u), out.globalSequences, error, "globalSequences") ||
            !ParseSequences(md20, RdArray(md20, 0x1Cu), out.sequences, error) ||
            !ReadPodVector(md20, RdArray(md20, 0x24u), out.sequenceLookup, error, "sequenceLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x34u), out.keyBoneLookup, error, "keyBoneLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x3Cu), out.vertices, error, "vertices") ||
            !ReadPodVector(md20, RdArray(md20, 0x68u), out.texReplacableLookup, error, "texReplacableLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x70u), out.materials, error, "materials") ||
            !ReadPodVector(md20, RdArray(md20, 0x78u), out.boneLookup, error, "boneLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x80u), out.texLookup, error, "texLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x88u), out.texUnitLookup, error, "texUnitLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x90u), out.texTransparencyLookup, error, "texTransparencyLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0x98u), out.texTransformLookup, error, "texTransformLookup") ||
            !ReadPodVector(md20, RdArray(md20, 0xF8u), out.attachmentLookup, error, "attachmentLookup")) {
            return false;
        }

        if ((out.globalFlags & M2GlobalFlags::UseTextureCombinerCombo) != 0u && md20.size() >= kMd20FullHeaderSize) {
            if (!ReadPodVector(md20, RdArray(md20, 0x130u), out.texCombinerCombos, error, "texCombinerCombos")) {
                return false;
            }
        }

        const M2ArrayRef texArr = RdArray(md20, 0x50u);
        if (!CheckArrayBounds(md20, texArr.offset, texArr.count, kTextureRecordSize)) {
            error = std::format("textures array out of bounds (offset={}, count={}, size={})",
                                texArr.offset, texArr.count, md20.size());
            return false;
        }
        out.textures.resize(texArr.count);
        for (uint32_t i = 0u; i < texArr.count; ++i) {
            const size_t at = static_cast<size_t>(texArr.offset) + static_cast<size_t>(i) * kTextureRecordSize;
            M2Texture& t    = out.textures[i];
            t.type          = RdU32(md20, at + 0x00u);
            t.flags         = RdU32(md20, at + 0x04u);
            if (!ReadString(md20, RdArray(md20, at + 0x08u), t.filename, error, "texture.filename")) {
                return false;
            }
            if (i < out.textureFileIds.size()) {
                t.fileDataId = out.textureFileIds[i];
            }
        }

        const std::span<const M2Sequence> seqSpan(out.sequences);

        if (!ParseBones(md20, RdArray(md20, 0x2Cu), seqSpan, out.tracks, out.bones, error) ||
            !ParseAttachments(md20, RdArray(md20, 0xF0u), seqSpan, out.tracks, out.attachments, error)) {
            return false;
        }

        const M2ArrayRef colorArr = RdArray(md20, 0x48u);
        if (!CheckArrayBounds(md20, colorArr.offset, colorArr.count, kColorRecordSize)) {
            error = std::format("colors array out of bounds (offset={}, count={}, size={})",
                                colorArr.offset, colorArr.count, md20.size());
            return false;
        }
        out.colors.resize(colorArr.count);
        for (uint32_t i = 0u; i < colorArr.count; ++i) {
            const size_t at = static_cast<size_t>(colorArr.offset) + static_cast<size_t>(i) * kColorRecordSize;
            if (!ParseTrack(md20, at + 0x00u, seqSpan, out.tracks, out.tracks.vec3Values, out.colors[i].color, error, "color.rgb") ||
                !ParseTrack(md20, at + 0x14u, seqSpan, out.tracks, out.tracks.fixed16Values, out.colors[i].alpha, error, "color.alpha")) {
                return false;
            }
        }

        const M2ArrayRef twArr = RdArray(md20, 0x58u);
        if (!CheckArrayBounds(md20, twArr.offset, twArr.count, kTexWeightSize)) {
            error = std::format("texWeights array out of bounds (offset={}, count={}, size={})",
                                twArr.offset, twArr.count, md20.size());
            return false;
        }
        out.texWeights.resize(twArr.count);
        for (uint32_t i = 0u; i < twArr.count; ++i) {
            const size_t at = static_cast<size_t>(twArr.offset) + static_cast<size_t>(i) * kTexWeightSize;
            if (!ParseTrack(md20, at + 0x00u, seqSpan, out.tracks, out.tracks.fixed16Values, out.texWeights[i].weight, error, "texWeight")) {
                return false;
            }
        }

        const M2ArrayRef ttArr = RdArray(md20, 0x60u);
        if (!CheckArrayBounds(md20, ttArr.offset, ttArr.count, kTexTransformSize)) {
            error = std::format("texTransforms array out of bounds (offset={}, count={}, size={})",
                                ttArr.offset, ttArr.count, md20.size());
            return false;
        }
        out.texTransforms.resize(ttArr.count);
        for (uint32_t i = 0u; i < ttArr.count; ++i) {
            const size_t at = static_cast<size_t>(ttArr.offset) + static_cast<size_t>(i) * kTexTransformSize;
            if (!ParseTrack(md20, at + 0x00u, seqSpan, out.tracks, out.tracks.vec3Values, out.texTransforms[i].translation, error, "texTransform.t") ||
                !ParseTrack(md20, at + 0x14u, seqSpan, out.tracks, out.tracks.quatValues, out.texTransforms[i].rotation, error, "texTransform.r") ||
                !ParseTrack(md20, at + 0x28u, seqSpan, out.tracks, out.tracks.vec3Values, out.texTransforms[i].scale, error, "texTransform.s")) {
                return false;
            }
        }

        return true;
    }

} // namespace wxl::vulkan::m2
