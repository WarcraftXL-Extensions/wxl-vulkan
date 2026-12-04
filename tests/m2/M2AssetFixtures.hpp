// Synthetic M2 / SKIN / SKEL / .anim fixtures for M2AssetTest.cpp: a little-endian binary writer and the builders of a
// WotLK MD20 v264 model, its SKIN profile and a retail .skel.

#pragma once

#include "wxl/vulkan/m2/M2Asset.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace wxl::vulkan::m2::test {

    // Simple little-endian binary writer for synthetic M2/SKIN/SKEL/ANIM test fixtures.
    struct BinWriter {
        std::vector<uint8_t> buf;

        void Align(size_t a) {
            while (buf.size() % a != 0u) {
                buf.push_back(0u);
            }
        }

        size_t Reserve(size_t n) {
            const size_t at = buf.size();
            buf.resize(at + n, 0u);
            return at;
        }

        template <typename T>
        void PutAt(size_t at, const T& v) {
            std::memcpy(buf.data() + at, &v, sizeof(T));
        }

        template <typename T>
        size_t Append(const T& v) {
            const size_t at = Reserve(sizeof(T));
            PutAt(at, v);
            return at;
        }

        size_t AppendBytes(const void* data, size_t n) {
            const size_t at = Reserve(n);
            if (n > 0u) {
                std::memcpy(buf.data() + at, data, n);
            }
            return at;
        }

        void PatchArray(size_t headerAt, uint32_t count, uint32_t offset) {
            PutAt<uint32_t>(headerAt, count);
            PutAt<uint32_t>(headerAt + 4u, offset);
        }

        void AppendChunk(uint32_t tag, std::span<const uint8_t> payload) {
            Append<uint32_t>(tag);
            Append<uint32_t>(static_cast<uint32_t>(payload.size()));
            AppendBytes(payload.data(), payload.size());
        }
    };

    inline void WriteSequenceRecord(BinWriter& w, size_t at, uint16_t id, uint16_t varIdx, uint32_t duration,
                                    uint32_t flags, uint16_t varNext = 0xFFFFu, uint16_t aliasNext = 0u) {
        w.PutAt<uint16_t>(at + 0x00u, id);
        w.PutAt<uint16_t>(at + 0x02u, varIdx);
        w.PutAt<uint32_t>(at + 0x04u, duration);
        w.PutAt<float>(at + 0x08u, 2.5f);
        w.PutAt<uint32_t>(at + 0x0Cu, flags);
        w.PutAt<uint32_t>(at + 0x10u, 32767u);
        w.PutAt<uint32_t>(at + 0x1Cu, 150u);
        w.PutAt<uint16_t>(at + 0x3Cu, varNext);
        w.PutAt<uint16_t>(at + 0x3Eu, aliasNext);
    }

    // Builds a synthetic MD20 v264 model with vertices, bones, sequences (inline, external, alias with stale OOB),
    // materials, textures, lookup tables, combiner combos, attachment, color, texWeight, texTransform.
    inline std::vector<uint8_t> BuildSyntheticMd20V264() {
        BinWriter w;
        w.Reserve(0x138u); // Full MD20 header with texCombinerCombos

        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x10u, M2GlobalFlags::UseTextureCombinerCombo);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        // Bounding box & sphere
        const float bMin[3] = { -1.0f, -2.0f, 0.0f };
        const float bMax[3] = {  1.0f,  2.0f, 3.0f };
        for (int k = 0; k < 3; ++k) {
            w.PutAt<float>(0x0A0u + static_cast<size_t>(k) * 4u, bMin[k]);
            w.PutAt<float>(0x0ACu + static_cast<size_t>(k) * 4u, bMax[k]);
        }
        w.PutAt<float>(0x0B8u, 3.75f);

        // Name
        const char name[] = "TestWotlkModel";
        const size_t nameOff = w.AppendBytes(name, sizeof(name));
        w.PatchArray(0x08u, static_cast<uint32_t>(sizeof(name)), static_cast<uint32_t>(nameOff));

        // Global loops
        w.Align(4u);
        const size_t loopOff = w.Append<uint32_t>(1200u);
        w.PatchArray(0x14u, 1u, static_cast<uint32_t>(loopOff));

        // 3 sequences: 0 = Stand (inline), 1 = Walk (external .anim), 2 = Alias of Stand (with deliberately OOB stale offset!)
        w.Align(4u);
        const size_t seqOff = w.Reserve(3u * 0x40u);
        WriteSequenceRecord(w, seqOff + 0x00u, 0u, 0u, 2000u, M2SequenceFlags::InlineData, 0xFFFFu, 2u);
        WriteSequenceRecord(w, seqOff + 0x40u, 4u, 0u, 1000u, 0u, 0xFFFFu, 1u);
        WriteSequenceRecord(w, seqOff + 0x80u, 60u, 0u, 2000u, M2SequenceFlags::InlineData | M2SequenceFlags::IsAlias, 0xFFFFu, 0u);
        w.PatchArray(0x1Cu, 3u, static_cast<uint32_t>(seqOff));

        const size_t seqLookupOff = w.Append<int16_t>(0);
        w.Append<int16_t>(1);
        w.PatchArray(0x24u, 2u, static_cast<uint32_t>(seqLookupOff));

        // 4 vertices
        w.Align(16u);
        const size_t vertOff = w.Reserve(4u * sizeof(M2Vertex));
        for (uint32_t i = 0u; i < 4u; ++i) {
            M2Vertex v{};
            v.pos[0]         = static_cast<float>(i);
            v.pos[1]         = static_cast<float>(i) * 0.5f;
            v.pos[2]         = 1.0f;
            v.boneWeights[0] = 255u;
            v.boneIndices[0] = static_cast<uint8_t>(i & 1u);
            v.normal[2]      = 1.0f;
            v.uv0[0]         = (i & 1u) ? 1.0f : 0.0f;
            v.uv0[1]         = (i & 2u) ? 1.0f : 0.0f;
            v.uv1[0]         = 0.5f;
            v.uv1[1]         = 0.5f;
            w.PutAt<M2Vertex>(vertOff + static_cast<size_t>(i) * sizeof(M2Vertex), v);
        }
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vertOff));

        // 2 materials
        w.Align(4u);
        const size_t matOff = w.Reserve(2u * 4u);
        w.PutAt<M2Material>(matOff + 0u, M2Material{ 0x04u, 0u }); // TwoSided, Opaque
        w.PutAt<M2Material>(matOff + 4u, M2Material{ 0x01u, 1u }); // Unlit, AlphaKey
        w.PatchArray(0x70u, 2u, static_cast<uint32_t>(matOff));

        // 2 textures (0 = static BLP, 1 = replaceable)
        const char texName[] = "Textures\\TestRock.blp";
        const size_t texStrOff = w.AppendBytes(texName, sizeof(texName));
        w.Align(4u);
        const size_t texOff = w.Reserve(2u * 0x10u);
        w.PutAt<uint32_t>(texOff + 0x00u, 0u);
        w.PutAt<uint32_t>(texOff + 0x04u, M2TextureFlags::WrapX | M2TextureFlags::WrapY);
        w.PatchArray(texOff + 0x08u, static_cast<uint32_t>(sizeof(texName)), static_cast<uint32_t>(texStrOff));
        w.PutAt<uint32_t>(texOff + 0x10u, 1u); // Body/Skin replaceable
        w.PutAt<uint32_t>(texOff + 0x14u, 0u);
        w.PatchArray(texOff + 0x18u, 0u, 0u);
        w.PatchArray(0x50u, 2u, static_cast<uint32_t>(texOff));

        // Lookups
        const size_t boneLookupOff = w.Append<uint16_t>(0u);
        w.Append<uint16_t>(1u);
        w.PatchArray(0x78u, 2u, static_cast<uint32_t>(boneLookupOff));

        const size_t texLookupOff = w.Append<uint16_t>(0u);
        w.Append<uint16_t>(1u);
        w.PatchArray(0x80u, 2u, static_cast<uint32_t>(texLookupOff));

        const size_t texUnitOff = w.Append<int16_t>(0);
        w.Append<int16_t>(-1); // envmap
        w.PatchArray(0x88u, 2u, static_cast<uint32_t>(texUnitOff));

        const size_t texTranspOff = w.Append<uint16_t>(0u);
        w.PatchArray(0x90u, 1u, static_cast<uint32_t>(texTranspOff));

        const size_t texTransfOff = w.Append<uint16_t>(0u);
        w.PatchArray(0x98u, 1u, static_cast<uint32_t>(texTransfOff));

        const size_t combinerOff = w.Append<uint16_t>(0x0003u);
        w.PatchArray(0x130u, 1u, static_cast<uint32_t>(combinerOff));

        const size_t keyBoneOff = w.Append<int16_t>(0);
        w.PatchArray(0x34u, 1u, static_cast<uint32_t>(keyBoneOff));

        // Inline keyframe data for bone 0 translation (seq 0 inline, seq 1 external, seq 2 alias with garbage offset!)
        w.Align(4u);
        const size_t ts0Off = w.Append<uint32_t>(0u);
        w.Append<uint32_t>(1000u);
        const size_t v30Off = w.Append<M2Vec3>({ 1.0f, 2.0f, 3.0f });
        w.Append<M2Vec3>({ 4.0f, 5.0f, 6.0f });

        const size_t tsTableOff = w.Reserve(3u * 8u);
        w.PatchArray(tsTableOff + 0u, 2u, static_cast<uint32_t>(ts0Off));
        w.PatchArray(tsTableOff + 8u, 3u, 0x00001234u);  // external .anim byte offset
        w.PatchArray(tsTableOff + 16u, 99u, 0x7FFFFFF0u); // stale OOB alias entry, must be skipped!

        const size_t valTableOff = w.Reserve(3u * 8u);
        w.PatchArray(valTableOff + 0u, 2u, static_cast<uint32_t>(v30Off));
        w.PatchArray(valTableOff + 8u, 3u, 0x00002345u);
        w.PatchArray(valTableOff + 16u, 99u, 0x7FFFFFF0u);

        // 2 bones
        w.Align(4u);
        const size_t boneOff = w.Reserve(2u * 0x58u);
        // Bone 0
        w.PutAt<int32_t>(boneOff + 0x00u, 0);
        w.PutAt<uint32_t>(boneOff + 0x04u, M2BoneFlags::Transformed);
        w.PutAt<int16_t>(boneOff + 0x08u, -1);
        w.PutAt<uint32_t>(boneOff + 0x0Cu, 0x11111111u);
        w.PutAt<uint16_t>(boneOff + 0x10u, 1u);      // Linear
        w.PutAt<int16_t>(boneOff + 0x12u, -1);       // per-sequence
        w.PatchArray(boneOff + 0x14u, 3u, static_cast<uint32_t>(tsTableOff));
        w.PatchArray(boneOff + 0x1Cu, 3u, static_cast<uint32_t>(valTableOff));
        w.PutAt<int16_t>(boneOff + 0x26u, -1);       // rotation globalSequence = -1
        w.PutAt<int16_t>(boneOff + 0x3Au, -1);       // scale globalSequence = -1
        w.PutAt<float>(boneOff + 0x4Cu, 0.25f);
        w.PutAt<float>(boneOff + 0x50u, 0.50f);
        w.PutAt<float>(boneOff + 0x54u, 0.75f);
        // Bone 1 (child of 0)
        const size_t b1 = boneOff + 0x58u;
        w.PutAt<int32_t>(b1 + 0x00u, -1);
        w.PutAt<uint32_t>(b1 + 0x04u, 0u);
        w.PutAt<int16_t>(b1 + 0x08u, 0);
        w.PutAt<uint32_t>(b1 + 0x0Cu, 0x22222222u);
        w.PutAt<int16_t>(b1 + 0x12u, -1);
        w.PutAt<int16_t>(b1 + 0x26u, -1);
        w.PutAt<int16_t>(b1 + 0x3Au, -1);
        w.PatchArray(0x2Cu, 2u, static_cast<uint32_t>(boneOff));

        // 1 texWeight (global loop 0)
        w.Align(4u);
        const size_t gwTsOff  = w.Append<uint32_t>(0u);
        const size_t gwValOff = w.Append<uint16_t>(32767u);
        w.Align(4u);
        const size_t gwTsTab  = w.Reserve(8u);
        w.PatchArray(gwTsTab, 1u, static_cast<uint32_t>(gwTsOff));
        const size_t gwValTab = w.Reserve(8u);
        w.PatchArray(gwValTab, 1u, static_cast<uint32_t>(gwValOff));
        const size_t twOff = w.Reserve(0x14u);
        w.PutAt<uint16_t>(twOff + 0x00u, 1u);
        w.PutAt<int16_t>(twOff + 0x02u, 0); // global loop 0
        w.PatchArray(twOff + 0x04u, 1u, static_cast<uint32_t>(gwTsTab));
        w.PatchArray(twOff + 0x0Cu, 1u, static_cast<uint32_t>(gwValTab));
        w.PatchArray(0x58u, 1u, static_cast<uint32_t>(twOff));

        // 1 texTransform with C4Quaternion rotation on global loop 0
        w.Align(4u);
        const size_t qValOff = w.Append<M2Quat>({ 0.0f, 0.0f, 0.70710678f, 0.70710678f });
        const size_t qValTab = w.Reserve(8u);
        w.PatchArray(qValTab, 1u, static_cast<uint32_t>(qValOff));
        const size_t ttOff = w.Reserve(0x3Cu);
        w.PutAt<int16_t>(ttOff + 0x02u, -1);
        w.PutAt<uint16_t>(ttOff + 0x14u, 1u);
        w.PutAt<int16_t>(ttOff + 0x16u, 0); // global loop 0
        w.PatchArray(ttOff + 0x18u, 1u, static_cast<uint32_t>(gwTsTab));
        w.PatchArray(ttOff + 0x20u, 1u, static_cast<uint32_t>(qValTab));
        w.PutAt<int16_t>(ttOff + 0x2Au, -1);
        w.PatchArray(0x60u, 1u, static_cast<uint32_t>(ttOff));

        return w.buf;
    }

    inline std::vector<uint8_t> BuildSyntheticSkin(const std::vector<uint16_t>& vertLookup,
                                                   const std::vector<uint16_t>& triIndices,
                                                   const std::vector<M2Submesh>& submeshes,
                                                   const std::vector<M2Batch>& batches,
                                                   uint32_t field2C = 64u) {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        w.PutAt<uint32_t>(0x2Cu, field2C);

        const size_t vOff = w.AppendBytes(vertLookup.data(), vertLookup.size() * 2u);
        w.PatchArray(0x04u, static_cast<uint32_t>(vertLookup.size()), static_cast<uint32_t>(vOff));

        const size_t iOff = w.AppendBytes(triIndices.data(), triIndices.size() * 2u);
        w.PatchArray(0x0Cu, static_cast<uint32_t>(triIndices.size()), static_cast<uint32_t>(iOff));

        const size_t bOff = w.Reserve(vertLookup.size() * 4u);
        w.PatchArray(0x14u, static_cast<uint32_t>(vertLookup.size()), static_cast<uint32_t>(bOff));

        w.Align(4u);
        const size_t smOff = w.Reserve(submeshes.size() * 0x30u);
        for (size_t i = 0u; i < submeshes.size(); ++i) {
            const size_t at = smOff + i * 0x30u;
            const M2Submesh& sm = submeshes[i];
            w.PutAt<uint16_t>(at + 0x00u, sm.geosetId);
            w.PutAt<uint16_t>(at + 0x02u, sm.level);
            w.PutAt<uint16_t>(at + 0x04u, static_cast<uint16_t>(sm.vertexStart & 0xFFFFu));
            w.PutAt<uint16_t>(at + 0x06u, static_cast<uint16_t>(sm.vertexCount));
            w.PutAt<uint16_t>(at + 0x08u, static_cast<uint16_t>(sm.indexStart & 0xFFFFu));
            w.PutAt<uint16_t>(at + 0x0Au, static_cast<uint16_t>(sm.indexCount));
            w.PutAt<uint16_t>(at + 0x0Cu, sm.boneCount);
            w.PutAt<uint16_t>(at + 0x0Eu, sm.boneComboIndex);
            w.PutAt<uint16_t>(at + 0x10u, sm.boneInfluences);
            w.PutAt<uint16_t>(at + 0x12u, sm.centerBoneIndex);
            for (int k = 0; k < 3; ++k) {
                w.PutAt<float>(at + 0x14u + static_cast<size_t>(k) * 4u, sm.centerBounds[k]);
                w.PutAt<float>(at + 0x20u + static_cast<size_t>(k) * 4u, sm.sortCenter[k]);
            }
            w.PutAt<float>(at + 0x2Cu, sm.sortRadius);
        }
        w.PatchArray(0x1Cu, static_cast<uint32_t>(submeshes.size()), static_cast<uint32_t>(smOff));

        const size_t btOff = w.Reserve(batches.size() * 0x18u);
        for (size_t i = 0u; i < batches.size(); ++i) {
            const size_t at = btOff + i * 0x18u;
            const M2Batch& b = batches[i];
            w.PutAt<uint8_t>(at + 0x00u, b.flags);
            w.PutAt<int8_t>(at + 0x01u, b.priorityPlane);
            w.PutAt<uint16_t>(at + 0x02u, b.shaderId);
            w.PutAt<uint16_t>(at + 0x04u, b.submeshIndex);
            w.PutAt<uint16_t>(at + 0x06u, b.geosetIndex);
            w.PutAt<uint16_t>(at + 0x08u, b.colorIndex);
            w.PutAt<uint16_t>(at + 0x0Au, b.materialIndex);
            w.PutAt<uint16_t>(at + 0x0Cu, b.materialLayer);
            w.PutAt<uint16_t>(at + 0x0Eu, b.textureCount);
            w.PutAt<uint16_t>(at + 0x10u, b.textureComboIndex);
            w.PutAt<uint16_t>(at + 0x12u, b.texCoordComboIndex);
            w.PutAt<uint16_t>(at + 0x14u, b.transparencyComboIndex);
            w.PutAt<uint16_t>(at + 0x16u, b.texTransformComboIndex);
        }
        w.PatchArray(0x24u, static_cast<uint32_t>(batches.size()), static_cast<uint32_t>(btOff));
        return w.buf;
    }

    // Builds a synthetic .skel with SKL1, SKB1 (BEFORE SKS1, matching real retail chunk order!), SKS1, SKPD, AFID.
    inline std::vector<uint8_t> BuildSyntheticSkel(const char* skelName,
                                                   uint32_t parentSkelId,
                                                   const std::vector<uint32_t>& boneCrcs,
                                                   const std::vector<int16_t>& boneParents,
                                                   const std::vector<M2Sequence>& seqs,
                                                   const std::vector<int16_t>& seqLookup,
                                                   float bone0Seq0Tx,
                                                   float bone0Seq1Tx,
                                                   const std::vector<M2AnimFileEntry>& afids) {
        BinWriter file;

        // SKL1
        {
            BinWriter c;
            c.Reserve(16u);
            c.PutAt<uint32_t>(0u, 0x100u);
            const size_t nOff = c.AppendBytes(skelName, std::strlen(skelName) + 1u);
            c.PatchArray(4u, static_cast<uint32_t>(std::strlen(skelName) + 1u), static_cast<uint32_t>(nOff));
            file.AppendChunk(kTagSKL1, c.buf);
        }

        // SKB1 (placed intentionally BEFORE SKS1 to verify two-pass chunk order independence!)
        {
            BinWriter c;
            c.Reserve(16u);
            const size_t tsOff = c.Append<uint32_t>(0u);
            const size_t v0Off = c.Append<M2Vec3>({ bone0Seq0Tx, 0.0f, 0.0f });
            const size_t v1Off = c.Append<M2Vec3>({ bone0Seq1Tx, 0.0f, 0.0f });

            const size_t tsTab  = c.Reserve(seqs.size() * 8u);
            const size_t valTab = c.Reserve(seqs.size() * 8u);
            for (size_t s = 0u; s < seqs.size(); ++s) {
                if ((seqs[s].flags & M2SequenceFlags::IsAlias) != 0u) {
                    c.PatchArray(tsTab + s * 8u, 0u, 0u);
                    c.PatchArray(valTab + s * 8u, 0u, 0u);
                } else if ((seqs[s].flags & M2SequenceFlags::InlineData) != 0u) {
                    c.PatchArray(tsTab + s * 8u, 1u, static_cast<uint32_t>(tsOff));
                    c.PatchArray(valTab + s * 8u, 1u, static_cast<uint32_t>(s == 0u ? v0Off : v1Off));
                } else {
                    c.PatchArray(tsTab + s * 8u, 2u, 0x0040u);
                    c.PatchArray(valTab + s * 8u, 2u, 0x0080u);
                }
            }

            c.Align(4u);
            const size_t bOff = c.Reserve(boneCrcs.size() * 0x58u);
            for (size_t b = 0u; b < boneCrcs.size(); ++b) {
                const size_t at = bOff + b * 0x58u;
                c.PutAt<int32_t>(at + 0x00u, static_cast<int32_t>(b));
                c.PutAt<uint32_t>(at + 0x04u, b == 0u ? M2BoneFlags::Transformed : 0u);
                c.PutAt<int16_t>(at + 0x08u, boneParents[b]);
                c.PutAt<uint32_t>(at + 0x0Cu, boneCrcs[b]);
                c.PutAt<uint16_t>(at + 0x10u, 1u);
                c.PutAt<int16_t>(at + 0x12u, -1);
                if (b == 0u) {
                    c.PatchArray(at + 0x14u, static_cast<uint32_t>(seqs.size()), static_cast<uint32_t>(tsTab));
                    c.PatchArray(at + 0x1Cu, static_cast<uint32_t>(seqs.size()), static_cast<uint32_t>(valTab));
                }
                c.PutAt<int16_t>(at + 0x26u, -1);
                c.PutAt<int16_t>(at + 0x3Au, -1);
            }
            c.PatchArray(0u, static_cast<uint32_t>(boneCrcs.size()), static_cast<uint32_t>(bOff));

            const size_t kbOff = c.Append<int16_t>(0);
            c.PatchArray(8u, 1u, static_cast<uint32_t>(kbOff));
            file.AppendChunk(kTagSKB1, c.buf);
        }

        // SKS1
        {
            BinWriter c;
            c.Reserve(32u);
            const size_t lpOff = c.Append<uint32_t>(500u);
            c.PatchArray(0u, 1u, static_cast<uint32_t>(lpOff));

            const size_t sOff = c.Reserve(seqs.size() * 0x40u);
            for (size_t i = 0u; i < seqs.size(); ++i) {
                WriteSequenceRecord(c, sOff + i * 0x40u, seqs[i].id, seqs[i].variationIndex,
                                    seqs[i].duration, seqs[i].flags, seqs[i].variationNext, seqs[i].aliasNext);
            }
            c.PatchArray(8u, static_cast<uint32_t>(seqs.size()), static_cast<uint32_t>(sOff));

            const size_t slOff = c.AppendBytes(seqLookup.data(), seqLookup.size() * 2u);
            c.PatchArray(16u, static_cast<uint32_t>(seqLookup.size()), static_cast<uint32_t>(slOff));
            file.AppendChunk(kTagSKS1, c.buf);
        }

        // SKPD
        if (parentSkelId != 0u) {
            BinWriter c;
            c.Reserve(16u);
            c.PutAt<uint32_t>(8u, parentSkelId);
            file.AppendChunk(kTagSKPD, c.buf);
        }

        // AFID
        if (!afids.empty()) {
            BinWriter c;
            for (const M2AnimFileEntry& a : afids) {
                c.Append<uint16_t>(a.animId);
                c.Append<uint16_t>(a.subAnimId);
                c.Append<uint32_t>(a.fileDataId);
            }
            file.AppendChunk(kTagAFID, c.buf);
        }

        return file.buf;
    }

} // namespace wxl::vulkan::m2::test
