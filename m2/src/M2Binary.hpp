// Internal binary readers and shared M2 track/chunk parsing helpers.

#pragma once

#include "wxl/vulkan/m2/M2Asset.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <vector>

namespace wxl::vulkan::m2::detail {

    inline constexpr size_t   kMd20MinHeaderSize  = 0x130u; // 304 bytes (without texCombinerCombos)
    inline constexpr size_t   kMd20FullHeaderSize = 0x138u; // 312 bytes (with texCombinerCombos)
    inline constexpr size_t   kSkinHeaderSize     = 0x30u;  // 48 bytes
    inline constexpr size_t   kSkinSectionSize    = 0x30u;  // 48 bytes
    inline constexpr size_t   kSkinBatchSize      = 0x18u;  // 24 bytes
    inline constexpr size_t   kSequenceRecordSize = 0x40u;  // 64 bytes
    inline constexpr size_t   kBoneRecordSize     = 0x58u;  // 88 bytes
    inline constexpr size_t   kAttachmentSize     = 0x28u;  // 40 bytes
    inline constexpr size_t   kColorRecordSize    = 0x28u;  // 40 bytes
    inline constexpr size_t   kTextureRecordSize  = 0x10u;  // 16 bytes
    inline constexpr size_t   kTexWeightSize      = 0x14u;  // 20 bytes
    inline constexpr size_t   kTexTransformSize   = 0x3Cu;  // 60 bytes
    inline constexpr size_t   kMaterialRecordSize = 0x04u;  // 4 bytes
    inline constexpr size_t   kTrackHeaderSize    = 0x14u;  // 20 bytes
    inline constexpr uint32_t kMinMd20Version     = 256u;
    inline constexpr uint32_t kMaxMd20Version     = 400u;

    struct M2ArrayRef {
        uint32_t count  = 0u;
        uint32_t offset = 0u;
    };

    struct ChunkSlice {
        uint32_t                 tag = 0u;
        std::span<const uint8_t> data;
    };

    inline uint16_t RdU16(std::span<const uint8_t> b, size_t at) noexcept {
        uint16_t v = 0u;
        std::memcpy(&v, b.data() + at, 2u);
        return v;
    }

    inline int16_t RdI16(std::span<const uint8_t> b, size_t at) noexcept {
        int16_t v = 0;
        std::memcpy(&v, b.data() + at, 2u);
        return v;
    }

    inline uint32_t RdU32(std::span<const uint8_t> b, size_t at) noexcept {
        uint32_t v = 0u;
        std::memcpy(&v, b.data() + at, 4u);
        return v;
    }

    inline int32_t RdI32(std::span<const uint8_t> b, size_t at) noexcept {
        int32_t v = 0;
        std::memcpy(&v, b.data() + at, 4u);
        return v;
    }

    inline float RdF32(std::span<const uint8_t> b, size_t at) noexcept {
        float v = 0.0f;
        std::memcpy(&v, b.data() + at, 4u);
        return v;
    }

    inline M2ArrayRef RdArray(std::span<const uint8_t> b, size_t at) noexcept {
        return { RdU32(b, at), RdU32(b, at + 4u) };
    }

    /// Overflow-safe bounds check for count records of stride bytes starting at offset.
    inline bool CheckArrayBounds(std::span<const uint8_t> b, uint32_t offset, uint32_t count, size_t stride) noexcept {
        if (count == 0u) {
            return true;
        }
        if (offset > b.size()) {
            return false;
        }
        return static_cast<size_t>(count) <= (b.size() - static_cast<size_t>(offset)) / stride;
    }

    inline bool ReadString(std::span<const uint8_t> b, M2ArrayRef ref, std::string& out, std::string& error, const char* what) {
        if (!CheckArrayBounds(b, ref.offset, ref.count, 1u)) {
            error = std::format("{} string out of bounds (offset={}, count={}, size={})",
                                what, ref.offset, ref.count, b.size());
            return false;
        }
        if (ref.count == 0u) {
            out.clear();
            return true;
        }
        const char* start = reinterpret_cast<const char*>(b.data() + ref.offset);
        size_t len = ref.count;
        while (len > 0u && start[len - 1u] == '\0') {
            --len;
        }
        out.assign(start, len);
        return true;
    }

    template <typename T>
    inline bool ReadPodVector(std::span<const uint8_t> b, M2ArrayRef ref, std::vector<T>& out, std::string& error, const char* what) {
        if (!CheckArrayBounds(b, ref.offset, ref.count, sizeof(T))) {
            error = std::format("{} array out of bounds (offset={}, count={}, stride={}, size={})",
                                what, ref.offset, ref.count, sizeof(T), b.size());
            return false;
        }
        out.resize(ref.count);
        if (ref.count > 0u) {
            std::memcpy(out.data(), b.data() + ref.offset, static_cast<size_t>(ref.count) * sizeof(T));
        }
        return true;
    }

    inline bool ParseSequences(std::span<const uint8_t> b, M2ArrayRef ref, std::vector<M2Sequence>& out, std::string& error) {
        if (!CheckArrayBounds(b, ref.offset, ref.count, kSequenceRecordSize)) {
            error = std::format("sequences array out of bounds (offset={}, count={}, size={})",
                                ref.offset, ref.count, b.size());
            return false;
        }
        out.resize(ref.count);
        for (uint32_t i = 0u; i < ref.count; ++i) {
            const size_t at = static_cast<size_t>(ref.offset) + static_cast<size_t>(i) * kSequenceRecordSize;
            M2Sequence& s   = out[i];
            s.id             = RdU16(b, at + 0x00u);
            s.variationIndex = RdU16(b, at + 0x02u);
            s.duration       = RdU32(b, at + 0x04u);
            s.moveSpeed      = RdF32(b, at + 0x08u);
            s.flags          = RdU32(b, at + 0x0Cu);
            s.frequency      = RdU32(b, at + 0x10u);
            s.replayMin      = RdU32(b, at + 0x14u);
            s.replayMax      = RdU32(b, at + 0x18u);
            s.blendTime      = RdU32(b, at + 0x1Cu);
            for (int k = 0; k < 3; ++k) {
                s.boundsMin[k] = RdF32(b, at + 0x20u + static_cast<size_t>(k) * 4u);
                s.boundsMax[k] = RdF32(b, at + 0x2Cu + static_cast<size_t>(k) * 4u);
            }
            s.boundsRadius   = RdF32(b, at + 0x38u);
            s.variationNext  = RdU16(b, at + 0x3Cu);
            s.aliasNext      = RdU16(b, at + 0x3Eu);
            s.fromParentSkel = 0u;
        }
        return true;
    }

    template <typename ValueT>
    inline bool ParseTrack(std::span<const uint8_t> b,
                           size_t trackOffset,
                           std::span<const M2Sequence> sequences,
                           M2TrackPool& pool,
                           std::vector<ValueT>& valuePool,
                           M2TrackHeader& out,
                           std::string& error,
                           const char* what) {
        if (trackOffset + kTrackHeaderSize > b.size()) {
            error = std::format("{} track header out of bounds", what);
            return false;
        }

        out.interpolationType  = RdU16(b, trackOffset + 0x00u);
        out.globalSequence     = RdI16(b, trackOffset + 0x02u);
        const M2ArrayRef tsArr  = RdArray(b, trackOffset + 0x04u);
        const M2ArrayRef valArr = RdArray(b, trackOffset + 0x0Cu);

        if (!CheckArrayBounds(b, tsArr.offset, tsArr.count, 8u)) {
            error = std::format("{} track timestamps table out of bounds (offset={}, count={}, size={})",
                                what, tsArr.offset, tsArr.count, b.size());
            return false;
        }
        if (!CheckArrayBounds(b, valArr.offset, valArr.count, 8u)) {
            error = std::format("{} track values table out of bounds (offset={}, count={}, size={})",
                                what, valArr.offset, valArr.count, b.size());
            return false;
        }

        const uint32_t seqCount = (std::max)(tsArr.count, valArr.count);
        out.seqRangeOffset      = static_cast<uint32_t>(pool.seqRanges.size());
        out.seqRangeCount       = seqCount;
        if (seqCount == 0u) {
            return true;
        }

        const bool isGlobalLoop = (out.globalSequence >= 0);
        const bool hasSequences = !sequences.empty();

        pool.seqRanges.resize(pool.seqRanges.size() + seqCount);
        for (uint32_t s = 0u; s < seqCount; ++s) {
            M2ArrayRef tsRef{};
            M2ArrayRef valRef{};
            if (s < tsArr.count) {
                tsRef = RdArray(b, static_cast<size_t>(tsArr.offset) + static_cast<size_t>(s) * 8u);
            }
            if (s < valArr.count) {
                valRef = RdArray(b, static_cast<size_t>(valArr.offset) + static_cast<size_t>(s) * 8u);
            }

            M2TrackSeqRange& range   = pool.seqRanges[out.seqRangeOffset + s];
            range.timeCount          = tsRef.count;
            range.valueCount         = valRef.count;
            range.rawTimeFileOffset  = tsRef.offset;
            range.rawValueFileOffset = valRef.offset;

            if (tsRef.count == 0u && valRef.count == 0u) {
                range.isExternal = 0u;
                continue;
            }

            if (!isGlobalLoop && hasSequences && s < sequences.size() &&
                (sequences[s].flags & M2SequenceFlags::IsAlias) != 0u) {
                range.timeCount          = 0u;
                range.valueCount         = 0u;
                range.rawTimeFileOffset  = 0u;
                range.rawValueFileOffset = 0u;
                range.isExternal         = 0u;
                continue;
            }

            bool mustBeInline  = isGlobalLoop;
            bool knownExternal = false;
            if (!isGlobalLoop && hasSequences) {
                if (s < sequences.size()) {
                    const bool inlineFlag = (sequences[s].flags & M2SequenceFlags::InlineData) != 0u;
                    mustBeInline  = inlineFlag;
                    knownExternal = !inlineFlag;
                } else {
                    knownExternal = true;
                }
            }

            if (knownExternal) {
                range.isExternal = 1u;
                continue;
            }

            const size_t valueStrideFactor = (out.interpolationType >= 2u) ? 3u : 1u;
            const bool   tsFits            = CheckArrayBounds(b, tsRef.offset, tsRef.count, sizeof(uint32_t));
            const bool   valFits           = CheckArrayBounds(b, valRef.offset, valRef.count, sizeof(ValueT) * valueStrideFactor);
            if (!tsFits || !valFits) {
                if (mustBeInline) {
                    error = std::format("{} inline keyframe data out of bounds (seq={}, ts=[{},{}], val=[{},{}], size={})",
                                        what, s, tsRef.offset, tsRef.count, valRef.offset, valRef.count, b.size());
                    return false;
                }
                range.isExternal = 1u;
                continue;
            }

            range.isExternal = 0u;
            if (tsRef.count > 0u) {
                range.timeOffset = static_cast<uint32_t>(pool.timestamps.size());
                pool.timestamps.resize(pool.timestamps.size() + tsRef.count);
                std::memcpy(pool.timestamps.data() + range.timeOffset,
                            b.data() + tsRef.offset,
                            static_cast<size_t>(tsRef.count) * sizeof(uint32_t));
            }
            if (valRef.count > 0u) {
                const size_t totalElems = static_cast<size_t>(valRef.count) * valueStrideFactor;
                range.valueOffset       = static_cast<uint32_t>(valuePool.size());
                valuePool.resize(valuePool.size() + totalElems);
                std::memcpy(valuePool.data() + range.valueOffset,
                            b.data() + valRef.offset,
                            totalElems * sizeof(ValueT));
            }
        }
        return true;
    }

    inline bool ParseBones(std::span<const uint8_t> b,
                           M2ArrayRef ref,
                           std::span<const M2Sequence> sequences,
                           M2TrackPool& pool,
                           std::vector<M2Bone>& out,
                           std::string& error) {
        if (!CheckArrayBounds(b, ref.offset, ref.count, kBoneRecordSize)) {
            error = std::format("bones array out of bounds (offset={}, count={}, size={})",
                                ref.offset, ref.count, b.size());
            return false;
        }
        out.resize(ref.count);
        for (uint32_t i = 0u; i < ref.count; ++i) {
            const size_t at  = static_cast<size_t>(ref.offset) + static_cast<size_t>(i) * kBoneRecordSize;
            M2Bone& bone     = out[i];
            bone.keyBoneId   = RdI32(b, at + 0x00u);
            bone.flags       = RdU32(b, at + 0x04u);
            bone.parentBone  = RdI16(b, at + 0x08u);
            bone.submeshId   = RdU16(b, at + 0x0Au);
            bone.boneNameCRC = RdU32(b, at + 0x0Cu);
            if (!ParseTrack(b, at + 0x10u, sequences, pool, pool.vec3Values, bone.translation, error, "bone.translation") ||
                !ParseTrack(b, at + 0x24u, sequences, pool, pool.compQuatValues, bone.rotation, error, "bone.rotation") ||
                !ParseTrack(b, at + 0x38u, sequences, pool, pool.vec3Values, bone.scale, error, "bone.scale")) {
                return false;
            }
            bone.pivot[0] = RdF32(b, at + 0x4Cu);
            bone.pivot[1] = RdF32(b, at + 0x50u);
            bone.pivot[2] = RdF32(b, at + 0x54u);
        }
        return true;
    }

    inline bool ParseAttachments(std::span<const uint8_t> b,
                                 M2ArrayRef ref,
                                 std::span<const M2Sequence> sequences,
                                 M2TrackPool& pool,
                                 std::vector<M2Attachment>& out,
                                 std::string& error) {
        if (!CheckArrayBounds(b, ref.offset, ref.count, kAttachmentSize)) {
            error = std::format("attachments array out of bounds (offset={}, count={}, size={})",
                                ref.offset, ref.count, b.size());
            return false;
        }
        out.resize(ref.count);
        for (uint32_t i = 0u; i < ref.count; ++i) {
            const size_t at   = static_cast<size_t>(ref.offset) + static_cast<size_t>(i) * kAttachmentSize;
            M2Attachment& att = out[i];
            att.id            = RdU32(b, at + 0x00u);
            att.bone          = RdU16(b, at + 0x04u);
            att.unknown       = RdU16(b, at + 0x06u);
            att.position[0]   = RdF32(b, at + 0x08u);
            att.position[1]   = RdF32(b, at + 0x0Cu);
            att.position[2]   = RdF32(b, at + 0x10u);
            if (!ParseTrack(b, at + 0x14u, sequences, pool, pool.u8Values, att.animateAttached, error, "attachment.animate")) {
                return false;
            }
        }
        return true;
    }

    inline bool ParseAfidChunk(std::span<const uint8_t> data, std::vector<M2AnimFileEntry>& out, std::string& error) {
        if (data.size() % 8u != 0u) {
            error = std::format("AFID chunk size {} is not a multiple of 8", data.size());
            return false;
        }
        const size_t count = data.size() / 8u;
        out.resize(count);
        for (size_t i = 0u; i < count; ++i) {
            const size_t at   = i * 8u;
            out[i].animId     = RdU16(data, at + 0u);
            out[i].subAnimId  = RdU16(data, at + 2u);
            out[i].fileDataId = RdU32(data, at + 4u);
        }
        return true;
    }

    inline bool ParseU32Chunk(std::span<const uint8_t> data, std::vector<uint32_t>& out, std::string& error, const char* tag) {
        if (data.size() % 4u != 0u) {
            error = std::format("{} chunk size {} is not a multiple of 4", tag, data.size());
            return false;
        }
        const size_t count = data.size() / 4u;
        out.resize(count);
        if (count > 0u) {
            std::memcpy(out.data(), data.data(), count * 4u);
        }
        return true;
    }

    /// Walks an 8-byte chunk stream (tag + u32 size + payload) with strict bounds checks.
    inline bool ScanChunks(std::span<const uint8_t> bytes, std::vector<ChunkSlice>& out, std::string& error) {
        out.clear();
        size_t cursor = 0u;
        while (cursor < bytes.size()) {
            if (bytes.size() - cursor < 8u) {
                error = std::format("truncated chunk header at offset {} (remaining={})", cursor, bytes.size() - cursor);
                return false;
            }
            const uint32_t tag  = RdU32(bytes, cursor);
            const uint32_t size = RdU32(bytes, cursor + 4u);
            cursor += 8u;
            if (size > bytes.size() - cursor) {
                error = std::format("chunk payload out of bounds at offset {} (chunkSize={}, remaining={})",
                                    cursor, size, bytes.size() - cursor);
                return false;
            }
            out.push_back({ tag, bytes.subspan(cursor, size) });
            cursor += size;
        }
        return true;
    }

} // namespace wxl::vulkan::m2::detail
