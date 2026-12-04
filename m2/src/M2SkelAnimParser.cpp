// Native x64 WoW .skel parser, parent skeleton merger, and .anim parser.

#include "M2Binary.hpp"

#include <format>
#include <vector>

namespace wxl::vulkan::m2 {

    using namespace detail;

    namespace {

        uint32_t ResolveAliasSource(const std::vector<M2Sequence>& seqs, uint32_t index) noexcept {
            const uint32_t count = static_cast<uint32_t>(seqs.size());
            uint32_t at = index;
            for (uint32_t steps = 0u; steps <= count; ++steps) {
                if (at >= count) {
                    return count;
                }
                if ((seqs[at].flags & M2SequenceFlags::IsAlias) == 0u) {
                    return at;
                }
                at = seqs[at].aliasNext;
            }
            return count;
        }

    } // namespace

    bool ParseM2Skel(std::span<const uint8_t> bytes, M2SkeletonData& out, std::string& error) {
        out = {};
        error.clear();

        if (bytes.size() < 8u) {
            error = "SKEL buffer too small (< 8 bytes)";
            return false;
        }

        std::vector<ChunkSlice> chunks;
        if (!ScanChunks(bytes, chunks, error)) {
            return false;
        }

        std::span<const uint8_t> skl1, sks1, skb1, ska1, skpd, afid, bfid;
        bool hasAnySkelChunk = false;

        for (const ChunkSlice& c : chunks) {
            switch (c.tag) {
                case kTagSKL1: skl1 = c.data; hasAnySkelChunk = true; break;
                case kTagSKS1: sks1 = c.data; hasAnySkelChunk = true; break;
                case kTagSKB1: skb1 = c.data; hasAnySkelChunk = true; break;
                case kTagSKA1: ska1 = c.data; hasAnySkelChunk = true; break;
                case kTagSKPD: skpd = c.data; hasAnySkelChunk = true; break;
                case kTagAFID: afid = c.data; hasAnySkelChunk = true; break;
                case kTagBFID: bfid = c.data; hasAnySkelChunk = true; break;
                default: break;
            }
        }

        if (!hasAnySkelChunk) {
            error = "SKEL file contains no recognized skeleton chunks (SKL1/SKS1/SKB1/SKA1/SKPD)";
            return false;
        }

        if (!skl1.empty()) {
            if (skl1.size() < 12u) {
                error = "SKL1 chunk shorter than 12 bytes";
                return false;
            }
            out.flags = RdU32(skl1, 0x00u);
            if (!ReadString(skl1, RdArray(skl1, 0x04u), out.name, error, "SKL1.name")) {
                return false;
            }
        }

        if (!skpd.empty()) {
            if (skpd.size() < 12u) {
                error = "SKPD chunk shorter than 12 bytes";
                return false;
            }
            out.parentSkeletonId = RdU32(skpd, 0x08u);
        }

        // SKS1 must be parsed before SKB1/SKA1 so bone/attachment tracks know each sequence's inline flag (0x20).
        if (!sks1.empty()) {
            if (sks1.size() < 24u) {
                error = "SKS1 chunk shorter than 24 bytes";
                return false;
            }
            if (!ReadPodVector(sks1, RdArray(sks1, 0x00u), out.globalSequences, error, "SKS1.globalLoops") ||
                !ParseSequences(sks1, RdArray(sks1, 0x08u), out.sequences, error) ||
                !ReadPodVector(sks1, RdArray(sks1, 0x10u), out.sequenceLookup, error, "SKS1.sequenceLookup")) {
                return false;
            }
            out.ownSequenceCount = static_cast<uint32_t>(out.sequences.size());
        }

        if (!skb1.empty()) {
            if (skb1.size() < 16u) {
                error = "SKB1 chunk shorter than 16 bytes";
                return false;
            }
            if (!ParseBones(skb1, RdArray(skb1, 0x00u), out.sequences, out.tracks, out.bones, error) ||
                !ReadPodVector(skb1, RdArray(skb1, 0x08u), out.keyBoneLookup, error, "SKB1.keyBoneLookup")) {
                return false;
            }
        }

        if (!ska1.empty()) {
            if (ska1.size() < 16u) {
                error = "SKA1 chunk shorter than 16 bytes";
                return false;
            }
            if (!ParseAttachments(ska1, RdArray(ska1, 0x00u), out.sequences, out.tracks, out.attachments, error) ||
                !ReadPodVector(ska1, RdArray(ska1, 0x08u), out.attachmentLookup, error, "SKA1.attachmentLookup")) {
                return false;
            }
        }

        if (!afid.empty() && !ParseAfidChunk(afid, out.animFileIds, error)) {
            return false;
        }
        if (!bfid.empty() && !ParseU32Chunk(bfid, out.boneFileIds, error, "BFID")) {
            return false;
        }

        return true;
    }

    bool MergeParentSkel(M2SkeletonData& child, const M2SkeletonData& parent, std::string* error) {
        auto fail = [&](std::string msg) {
            if (error) {
                *error = std::move(msg);
            }
            return false;
        };

        if (child.bones.empty() && !parent.bones.empty()) {
            child.globalSequences = parent.globalSequences;
            child.sequences       = parent.sequences;
            for (M2Sequence& s : child.sequences) {
                s.fromParentSkel = 1u;
            }
            child.ownSequenceCount = 0u;
            child.sequenceLookup   = parent.sequenceLookup;
            child.bones            = parent.bones;
            child.keyBoneLookup    = parent.keyBoneLookup;
            if (child.attachments.empty()) {
                child.attachments      = parent.attachments;
                child.attachmentLookup = parent.attachmentLookup;
            }
            child.tracks = parent.tracks;
            child.parentAnimFileIds.insert(child.parentAnimFileIds.end(),
                                           parent.animFileIds.begin(), parent.animFileIds.end());
            child.parentAnimFileIds.insert(child.parentAnimFileIds.end(),
                                           parent.parentAnimFileIds.begin(), parent.parentAnimFileIds.end());
            return true;
        }

        const uint32_t boneCount = static_cast<uint32_t>(child.bones.size());
        if (boneCount == 0u || boneCount != parent.bones.size()) {
            return fail(std::format("MergeParentSkel: bone count mismatch (child={}, parent={})",
                                    child.bones.size(), parent.bones.size()));
        }

        std::vector<uint32_t> boneMatch(boneCount, boneCount);
        std::vector<uint8_t>  parentUsed(boneCount, 0u);
        for (uint32_t b = 0u; b < boneCount; ++b) {
            const uint32_t crc = child.bones[b].boneNameCRC;
            uint32_t found     = boneCount;
            if (crc != 0u) {
                for (uint32_t i = 0u; i < boneCount; ++i) {
                    if (!parentUsed[i] && parent.bones[i].boneNameCRC == crc) {
                        if (found == boneCount || i == b) {
                            found = i;
                        }
                    }
                }
            } else if (!parentUsed[b] && parent.bones[b].boneNameCRC == 0u) {
                found = b;
            }
            if (found == boneCount) {
                return fail(std::format("MergeParentSkel: child bone {} (crc=0x{:08X}) has no unique match in parent", b, crc));
            }
            boneMatch[b]      = found;
            parentUsed[found] = 1u;
        }

        for (uint32_t b = 0u; b < boneCount; ++b) {
            const int16_t childParent    = child.bones[b].parentBone;
            const int16_t parentParent   = parent.bones[boneMatch[b]].parentBone;
            const bool    childHasParent = childParent >= 0 && static_cast<uint32_t>(childParent) < boneCount;
            const bool    parentHasPar   = parentParent >= 0 && static_cast<uint32_t>(parentParent) < boneCount;
            if (childHasParent != parentHasPar ||
                (childHasParent && boneMatch[static_cast<uint32_t>(childParent)] != static_cast<uint32_t>(parentParent))) {
                return fail(std::format("MergeParentSkel: bone {} hierarchy mismatch", b));
            }
        }

        uint32_t parentLoopOffset = 0u;
        bool     parentIsPrefix   = child.globalSequences.size() >= parent.globalSequences.size();
        for (size_t i = 0u; parentIsPrefix && i < parent.globalSequences.size(); ++i) {
            if (child.globalSequences[i] != parent.globalSequences[i]) {
                parentIsPrefix = false;
            }
        }
        if (!parentIsPrefix && !parent.globalSequences.empty()) {
            parentLoopOffset = static_cast<uint32_t>(child.globalSequences.size());
            child.globalSequences.insert(child.globalSequences.end(),
                                         parent.globalSequences.begin(), parent.globalSequences.end());
        }

        const uint32_t own    = static_cast<uint32_t>(child.sequences.size());
        const uint32_t theirs = static_cast<uint32_t>(parent.sequences.size());
        if (theirs == 0u) {
            return true;
        }
        if (theirs > 0xFFFEu || own > 0xFFFEu) {
            return fail("MergeParentSkel: sequence count exceeds 16-bit index limit");
        }

        std::vector<uint16_t> parentToMerged(theirs, 0xFFFFu);
        for (uint32_t j = 0u; j < own; ++j) {
            for (uint32_t i = 0u; i < theirs; ++i) {
                if (parentToMerged[i] == 0xFFFFu &&
                    parent.sequences[i].id == child.sequences[j].id &&
                    parent.sequences[i].variationIndex == child.sequences[j].variationIndex) {
                    parentToMerged[i] = static_cast<uint16_t>(j);
                    break;
                }
            }
        }

        std::vector<uint16_t> parentSources;
        parentSources.reserve(theirs);
        for (uint32_t i = 0u; i < theirs; ++i) {
            if (parentToMerged[i] == 0xFFFFu) {
                const uint32_t idx = own + static_cast<uint32_t>(parentSources.size());
                if (idx >= 0xFFFFu) {
                    return fail("MergeParentSkel: merged sequence count exceeds 16-bit limit");
                }
                parentToMerged[i] = static_cast<uint16_t>(idx);
                parentSources.push_back(static_cast<uint16_t>(i));
            }
        }

        const uint32_t        addedParents = static_cast<uint32_t>(parentSources.size());
        const uint32_t        totalSeqs    = own + addedParents;
        std::vector<uint16_t> aliasOwnData(addedParents, 0xFFFFu);

        std::vector<M2Sequence> mergedSeqs = child.sequences;
        mergedSeqs.reserve(totalSeqs);

        std::vector<uint32_t> plays(totalSeqs, 0u);
        for (uint32_t j = 0u; j < own; ++j) {
            const uint32_t src = ResolveAliasSource(child.sequences, j);
            plays[j]           = (src < own) ? src : j;
        }

        for (uint32_t k = 0u; k < addedParents; ++k) {
            const uint32_t pi  = parentSources[k];
            M2Sequence     rec = parent.sequences[pi];
            rec.fromParentSkel = 1u;
            plays[own + k]     = own + k;

            if ((rec.flags & M2SequenceFlags::IsAlias) != 0u) {
                const uint32_t pSrc = ResolveAliasSource(parent.sequences, pi);
                if (pSrc < theirs) {
                    const uint32_t now = parentToMerged[pSrc];
                    plays[own + k]     = (now < own) ? plays[now] : now;
                    if (now < own) {
                        const uint32_t ownSrc  = plays[now];
                        M2Sequence     aliased = child.sequences[ownSrc];
                        aliased.id             = rec.id;
                        aliased.variationIndex = rec.variationIndex;
                        aliased.flags |= M2SequenceFlags::IsAlias;
                        aliased.variationNext  = rec.variationNext;
                        aliased.fromParentSkel = 0u;
                        rec                    = aliased;
                        aliasOwnData[k]        = static_cast<uint16_t>(ownSrc);
                    }
                }
            }

            if (rec.variationNext != 0xFFFFu && rec.variationNext < theirs) {
                rec.variationNext = parentToMerged[rec.variationNext];
            } else if (rec.variationNext != 0xFFFFu) {
                rec.variationNext = 0xFFFFu;
            }
            mergedSeqs.push_back(rec);
        }

        std::vector<uint32_t> ringTail(totalSeqs, 0u);
        for (uint32_t m = 0u; m < totalSeqs; ++m) {
            if (plays[m] == m) {
                mergedSeqs[m].aliasNext = static_cast<uint16_t>(m);
                ringTail[m]             = m;
            }
        }
        for (uint32_t m = 0u; m < totalSeqs; ++m) {
            if (plays[m] != m) {
                const uint32_t head = plays[m];
                if (head < totalSeqs && plays[head] == head) {
                    mergedSeqs[ringTail[head]].aliasNext = static_cast<uint16_t>(m);
                    mergedSeqs[m].aliasNext              = static_cast<uint16_t>(head);
                    ringTail[head]                       = m;
                }
            }
        }

        const uint32_t tsBase = static_cast<uint32_t>(child.tracks.timestamps.size());
        const uint32_t v3Base = static_cast<uint32_t>(child.tracks.vec3Values.size());
        const uint32_t cqBase = static_cast<uint32_t>(child.tracks.compQuatValues.size());
        const uint32_t u8Base = static_cast<uint32_t>(child.tracks.u8Values.size());

        child.tracks.timestamps.insert(child.tracks.timestamps.end(),
                                       parent.tracks.timestamps.begin(), parent.tracks.timestamps.end());
        child.tracks.vec3Values.insert(child.tracks.vec3Values.end(),
                                       parent.tracks.vec3Values.begin(), parent.tracks.vec3Values.end());
        child.tracks.compQuatValues.insert(child.tracks.compQuatValues.end(),
                                           parent.tracks.compQuatValues.begin(), parent.tracks.compQuatValues.end());
        child.tracks.u8Values.insert(child.tracks.u8Values.end(),
                                     parent.tracks.u8Values.begin(), parent.tracks.u8Values.end());

        auto shiftParentRange = [&](M2TrackSeqRange r, uint32_t valBase) -> M2TrackSeqRange {
            if (!r.isExternal) {
                if (r.timeCount > 0u) {
                    r.timeOffset += tsBase;
                }
                if (r.valueCount > 0u) {
                    r.valueOffset += valBase;
                }
            }
            return r;
        };

        auto mergeTrack = [&](M2TrackHeader& dst, const M2TrackHeader& src, uint32_t valBase) {
            if (dst.globalSequence >= 0) {
                return;
            }
            if (src.globalSequence >= 0 && dst.seqRangeCount == 0u) {
                dst.interpolationType = src.interpolationType;
                dst.globalSequence    = static_cast<int16_t>(src.globalSequence + static_cast<int16_t>(parentLoopOffset));
                dst.seqRangeOffset    = static_cast<uint32_t>(child.tracks.seqRanges.size());
                dst.seqRangeCount     = src.seqRangeCount;
                for (uint32_t i = 0u; i < src.seqRangeCount; ++i) {
                    child.tracks.seqRanges.push_back(shiftParentRange(parent.tracks.seqRanges[src.seqRangeOffset + i], valBase));
                }
                return;
            }
            if (dst.seqRangeCount == 0u && src.seqRangeCount == 0u) {
                return;
            }

            const uint32_t oldDstOff   = dst.seqRangeOffset;
            const uint32_t oldDstCount = dst.seqRangeCount;
            const uint32_t newOff      = static_cast<uint32_t>(child.tracks.seqRanges.size());
            child.tracks.seqRanges.resize(newOff + totalSeqs);

            for (uint32_t j = 0u; j < own; ++j) {
                if (j < oldDstCount) {
                    child.tracks.seqRanges[newOff + j] = child.tracks.seqRanges[oldDstOff + j];
                }
            }
            for (uint32_t k = 0u; k < addedParents; ++k) {
                if (aliasOwnData[k] != 0xFFFFu) {
                    if (aliasOwnData[k] < oldDstCount) {
                        child.tracks.seqRanges[newOff + own + k] = child.tracks.seqRanges[oldDstOff + aliasOwnData[k]];
                    }
                } else {
                    const uint32_t pi = parentSources[k];
                    if (pi < src.seqRangeCount) {
                        child.tracks.seqRanges[newOff + own + k] =
                            shiftParentRange(parent.tracks.seqRanges[src.seqRangeOffset + pi], valBase);
                    }
                }
            }
            if (oldDstCount == 0u) {
                dst.interpolationType = src.interpolationType;
            }
            dst.seqRangeOffset = newOff;
            dst.seqRangeCount  = totalSeqs;
        };

        for (uint32_t b = 0u; b < boneCount; ++b) {
            M2Bone&       cb = child.bones[b];
            const M2Bone& pb = parent.bones[boneMatch[b]];
            mergeTrack(cb.translation, pb.translation, v3Base);
            mergeTrack(cb.rotation, pb.rotation, cqBase);
            mergeTrack(cb.scale, pb.scale, v3Base);
            cb.flags |= (pb.flags & M2BoneFlags::Transformed);
        }

        if (child.attachments.size() == parent.attachments.size()) {
            bool sameAttachments = true;
            for (size_t i = 0u; i < child.attachments.size(); ++i) {
                if (child.attachments[i].id != parent.attachments[i].id ||
                    child.attachments[i].bone != parent.attachments[i].bone) {
                    sameAttachments = false;
                    break;
                }
            }
            if (sameAttachments) {
                for (size_t i = 0u; i < child.attachments.size(); ++i) {
                    mergeTrack(child.attachments[i].animateAttached, parent.attachments[i].animateAttached, u8Base);
                }
            }
        }

        child.ownSequenceCount = own;
        child.sequences        = std::move(mergedSeqs);
        if (!parent.sequenceLookup.empty()) {
            child.sequenceLookup = parent.sequenceLookup;
            for (int16_t& idx : child.sequenceLookup) {
                if (idx >= 0 && static_cast<uint32_t>(idx) < theirs) {
                    idx = static_cast<int16_t>(parentToMerged[static_cast<uint32_t>(idx)]);
                }
            }
        }

        child.parentAnimFileIds.insert(child.parentAnimFileIds.end(),
                                       parent.animFileIds.begin(), parent.animFileIds.end());
        child.parentAnimFileIds.insert(child.parentAnimFileIds.end(),
                                       parent.parentAnimFileIds.begin(), parent.parentAnimFileIds.end());
        return true;
    }

    bool ParseM2Anim(std::span<const uint8_t> bytes, M2AnimData& out, std::string& error) {
        out = {};
        error.clear();

        if (bytes.empty()) {
            error = "ANIM buffer is empty";
            return false;
        }

        const uint32_t firstTag = (bytes.size() >= 8u) ? RdU32(bytes, 0u) : 0u;
        if (firstTag == kTagAFM2 || firstTag == kTagAFSB || firstTag == kTagAFSA) {
            std::vector<ChunkSlice> chunks;
            if (!ScanChunks(bytes, chunks, error)) {
                return false;
            }
            out.isChunked = true;
            for (const ChunkSlice& c : chunks) {
                switch (c.tag) {
                    case kTagAFM2:
                        out.modelData.assign(c.data.begin(), c.data.end());
                        break;
                    case kTagAFSB:
                        out.boneData.assign(c.data.begin(), c.data.end());
                        out.hasDistinctBones = true;
                        break;
                    case kTagAFSA:
                        out.attachmentData.assign(c.data.begin(), c.data.end());
                        out.hasDistinctAttachments = true;
                        break;
                    default:
                        break;
                }
            }
            return true;
        }

        out.isChunked = false;
        out.modelData.assign(bytes.begin(), bytes.end());
        return true;
    }

} // namespace wxl::vulkan::m2
