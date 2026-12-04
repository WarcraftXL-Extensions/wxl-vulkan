// Unit and real-data tests for wxl::vulkan::m2 M2 / MD21 / SKIN / SKEL / .anim parser.

#include "wxl/host/assets/FileSystem.hpp"
#include "wxl/vulkan/m2/M2Asset.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace wxl::host::assets;
using namespace wxl::vulkan::m2;

namespace {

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

    void WriteSequenceRecord(BinWriter& w, size_t at, uint16_t id, uint16_t varIdx, uint32_t duration,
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
    std::vector<uint8_t> BuildSyntheticMd20V264() {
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

    std::vector<uint8_t> BuildSyntheticSkin(const std::vector<uint16_t>& vertLookup,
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
    std::vector<uint8_t> BuildSyntheticSkel(const char* skelName,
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

    bool ReadDiskFile(const std::filesystem::path& p, std::vector<uint8_t>& out) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            return false;
        }
        const auto sz = f.tellg();
        if (sz <= 0) {
            out.clear();
            return sz == 0;
        }
        out.resize(static_cast<size_t>(sz));
        f.seekg(0, std::ios::beg);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
    }

} // namespace

TEST_CASE("M2Asset parses synthetic WotLK MD20 v264 + SKIN") {
    const auto md20Bytes = BuildSyntheticMd20V264();
    M2ModelData model;
    std::string err;
    REQUIRE_MESSAGE(ParseM2(md20Bytes, model, err), err);

    CHECK(model.version == 264u);
    CHECK(!model.isChunkedMd21);
    CHECK(model.name == "TestWotlkModel");
    CHECK(model.globalFlags == M2GlobalFlags::UseTextureCombinerCombo);
    CHECK(model.numSkinProfiles == 1u);
    CHECK(model.boundingBoxMin[0] == doctest::Approx(-1.0f));
    CHECK(model.boundingBoxMax[2] == doctest::Approx(3.0f));
    CHECK(model.boundingSphereRadius == doctest::Approx(3.75f));

    REQUIRE(model.vertices.size() == 4u);
    CHECK(model.vertices[3].pos[0] == doctest::Approx(3.0f));
    CHECK(model.vertices[3].boneWeights[0] == 255u);
    CHECK(model.vertices[3].uv0[0] == doctest::Approx(1.0f));

    REQUIRE(model.materials.size() == 2u);
    CHECK(model.materials[0].flags == 0x04u);
    CHECK(model.materials[1].blendMode == 1u);

    REQUIRE(model.textures.size() == 2u);
    CHECK(model.textures[0].type == 0u);
    CHECK(model.textures[0].filename == "Textures\\TestRock.blp");
    CHECK(model.textures[1].type == 1u);

    REQUIRE(model.texCombinerCombos.size() == 1u);
    CHECK(model.texCombinerCombos[0] == 0x0003u);
    REQUIRE(model.texUnitLookup.size() == 2u);
    CHECK(model.texUnitLookup[1] == -1);

    REQUIRE(model.globalSequences.size() == 1u);
    CHECK(model.globalSequences[0] == 1200u);
    REQUIRE(model.sequences.size() == 3u);
    REQUIRE(model.bones.size() == 2u);
    CHECK(model.bones[0].parentBone == -1);
    CHECK(model.bones[1].parentBone == 0);
    CHECK(model.bones[0].pivot[1] == doctest::Approx(0.50f));

    // Verify bone 0 translation track: seq 0 inline, seq 1 external, seq 2 alias skipped cleanly!
    const M2TrackHeader& tr = model.bones[0].translation;
    REQUIRE(tr.seqRangeCount == 3u);
    const M2TrackSeqRange& r0 = model.tracks.seqRanges[tr.seqRangeOffset + 0u];
    const M2TrackSeqRange& r1 = model.tracks.seqRanges[tr.seqRangeOffset + 1u];
    const M2TrackSeqRange& r2 = model.tracks.seqRanges[tr.seqRangeOffset + 2u];
    CHECK(r0.isExternal == 0u);
    REQUIRE(r0.timeCount == 2u);
    REQUIRE(r0.valueCount == 2u);
    CHECK(model.tracks.timestamps[r0.timeOffset + 1u] == 1000u);
    CHECK(model.tracks.vec3Values[r0.valueOffset + 1u].z == doctest::Approx(6.0f));
    CHECK(r1.isExternal == 1u);
    CHECK(r1.rawTimeFileOffset == 0x1234u);
    CHECK(r1.rawValueFileOffset == 0x2345u);
    CHECK(r2.timeCount == 0u);
    CHECK(r2.valueCount == 0u);

    // Verify texTransform C4Quaternion
    REQUIRE(model.texTransforms.size() == 1u);
    const M2TrackHeader& qr = model.texTransforms[0].rotation;
    CHECK(qr.globalSequence == 0);
    REQUIRE(qr.seqRangeCount == 1u);
    const M2TrackSeqRange& qr0 = model.tracks.seqRanges[qr.seqRangeOffset];
    REQUIRE(qr0.valueCount == 1u);
    CHECK(model.tracks.quatValues[qr0.valueOffset].w == doctest::Approx(0.70710678f));

    // SKIN
    M2Submesh sm{};
    sm.geosetId    = 101u;
    sm.vertexStart = 0u;
    sm.vertexCount = 4u;
    sm.indexStart  = 0u;
    sm.indexCount  = 6u;
    M2Batch bt{};
    bt.submeshIndex  = 0u;
    bt.materialIndex = 1u;
    bt.textureCount  = 1u;
    const auto skinBytes = BuildSyntheticSkin({ 0u, 1u, 2u, 3u }, { 0u, 1u, 2u, 2u, 1u, 3u }, { sm }, { bt }, 64u);

    M2SkinData skin;
    REQUIRE_MESSAGE(ParseM2Skin(skinBytes, static_cast<uint32_t>(model.vertices.size()), skin, err), err);
    CHECK(!skin.usedWideIndices);
    CHECK(!skin.usedWideVertices);
    CHECK(skin.boneCountMax == 64u);
    REQUIRE(skin.indices.size() == 6u);
    CHECK(skin.indices[5] == 3u);
    REQUIRE(skin.submeshes.size() == 1u);
    CHECK(skin.submeshes[0].geosetId == 101u);
    REQUIRE(skin.batches.size() == 1u);
    CHECK(skin.batches[0].materialIndex == 1u);
}

TEST_CASE("M2Asset parses retail MD21 v272 + wide 32-bit SKIN + SKEL parent merge + chunked ANIM") {
    // Wrap synthetic MD20 inside MD21 container with SFID, TXID, SKID, AFID, BFID, LDV1, PFDC.
    auto md20 = BuildSyntheticMd20V264();
    const uint32_t v272 = 272u;
    std::memcpy(md20.data() + 4u, &v272, 4u);

    BinWriter md21;
    md21.AppendChunk(kTagMD21, md20);

    const uint32_t sfidVals[3] = { 10001u, 10002u, 10003u }; // 1 base + 2 LODs
    md21.AppendChunk(kTagSFID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sfidVals), sizeof(sfidVals)));

    const uint32_t txidVals[2] = { 20001u, 0u };
    md21.AppendChunk(kTagTXID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(txidVals), sizeof(txidVals)));

    const uint32_t skidVal = 30001u;
    md21.AppendChunk(kTagSKID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&skidVal), 4u));

    BinWriter afid;
    afid.Append<uint16_t>(4u);
    afid.Append<uint16_t>(0u);
    afid.Append<uint32_t>(40001u);
    md21.AppendChunk(kTagAFID, afid.buf);

    const uint32_t bfidVals[2] = { 50001u, 50002u };
    md21.AppendChunk(kTagBFID, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bfidVals), sizeof(bfidVals)));

    BinWriter ldv1;
    ldv1.Append<uint16_t>(4u);
    ldv1.Append<uint16_t>(3u);
    ldv1.Append<float>(200.0f);
    ldv1.Append<uint8_t>(0u);
    ldv1.Append<uint8_t>(1u);
    ldv1.Append<uint8_t>(2u);
    ldv1.Append<uint8_t>(3u);
    ldv1.Append<uint32_t>(0u);
    md21.AppendChunk(kTagLDV1, ldv1.buf);

    const uint8_t pfdcRaw[6] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02 };
    md21.AppendChunk(kTagPFDC, pfdcRaw);

    M2ModelData model;
    std::string err;
    REQUIRE_MESSAGE(ParseM2(md21.buf, model, err), err);
    CHECK(model.isChunkedMd21);
    CHECK(model.version == 272u);
    REQUIRE(model.skinFileIds.size() == 1u);
    CHECK(model.skinFileIds[0] == 10001u);
    REQUIRE(model.lodSkinFileIds.size() == 2u);
    CHECK(model.lodSkinFileIds[1] == 10003u);
    REQUIRE(model.textures.size() == 2u);
    CHECK(model.textures[0].fileDataId == 20001u);
    CHECK(model.skeletonFileId == 30001u);
    REQUIRE(model.animFileIds.size() == 1u);
    CHECK(model.animFileIds[0].fileDataId == 40001u);
    REQUIRE(model.boneFileIds.size() == 2u);
    CHECK(model.lodConfig.present);
    CHECK(model.lodConfig.lodCount == 3u);
    REQUIRE(model.pfdcBytes.size() == 6u);
    CHECK(model.pfdcBytes[0] == 0xDEu);

    // Wide 32-bit SKIN triangle start (level = 1 -> +65536).
    {
        std::vector<uint16_t> verts = { 0u, 1u, 2u, 3u };
        std::vector<uint16_t> tris(65548u + 3u, 0u);
        tris[0] = 0u; tris[1] = 1u; tris[2] = 2u;
        tris[65548u + 0u] = 1u; tris[65548u + 1u] = 2u; tris[65548u + 2u] = 3u;

        M2Submesh sm0{};
        sm0.geosetId = 0u; sm0.level = 0u; sm0.vertexStart = 0u; sm0.vertexCount = 4u; sm0.indexStart = 0u; sm0.indexCount = 3u;
        M2Submesh sm1{};
        sm1.geosetId = 1u; sm1.level = 1u; sm1.vertexStart = 0u; sm1.vertexCount = 4u; sm1.indexStart = 12u; sm1.indexCount = 3u;

        const auto wideSkinBytes = BuildSyntheticSkin(verts, tris, { sm0, sm1 }, {});
        M2SkinData wideSkin;
        REQUIRE_MESSAGE(ParseM2Skin(wideSkinBytes, 4u, wideSkin, err), err);
        CHECK(wideSkin.usedWideIndices);
        REQUIRE(wideSkin.indices.size() == 6u);
        CHECK(wideSkin.submeshes[1].indexStart == 3u);
        CHECK(wideSkin.indices[3] == 1u);
        CHECK(wideSkin.indices[4] == 2u);
        CHECK(wideSkin.indices[5] == 3u);
    }

    // Wide vertex SKIN (> 65535 skin vertices across 2 submeshes straddling 65536).
    {
        constexpr uint32_t kTotalVerts = 70000u;
        std::vector<uint16_t> verts(kTotalVerts);
        for (uint32_t i = 0u; i < kTotalVerts; ++i) {
            verts[i] = static_cast<uint16_t>(i & 0xFFFFu);
        }
        std::vector<uint16_t> tris = {
            0u, 1u, 2u,
            static_cast<uint16_t>(66000u & 0xFFFFu),
            static_cast<uint16_t>(66001u & 0xFFFFu),
            static_cast<uint16_t>(69999u & 0xFFFFu),
        };
        M2Submesh sm0{};
        sm0.vertexStart = 0u; sm0.vertexCount = 40000u; sm0.indexStart = 0u; sm0.indexCount = 3u;
        M2Submesh sm1{};
        sm1.vertexStart = 40000u; sm1.vertexCount = 30000u; sm1.indexStart = 3u; sm1.indexCount = 3u;

        const auto wideVertSkinBytes = BuildSyntheticSkin(verts, tris, { sm0, sm1 }, {});
        M2SkinData wideVertSkin;
        REQUIRE_MESSAGE(ParseM2Skin(wideVertSkinBytes, kTotalVerts, wideVertSkin, err), err);
        CHECK(wideVertSkin.usedWideVertices);
        REQUIRE(wideVertSkin.indices.size() == 6u);
        CHECK(wideVertSkin.indices[3] == 66000u);
        CHECK(wideVertSkin.indices[4] == 66001u);
        CHECK(wideVertSkin.indices[5] == 69999u);
    }

    // LOD SKIN vertexOffset (+0x2C)
    {
        M2Submesh sm{};
        sm.vertexStart = 0u; sm.vertexCount = 3u; sm.indexStart = 0u; sm.indexCount = 3u;
        const auto lodSkinBytes = BuildSyntheticSkin({ 0u, 1u, 2u }, { 0u, 1u, 2u }, { sm }, {}, 100u);
        M2SkinData lodSkin;
        REQUIRE_MESSAGE(ParseM2Skin(lodSkinBytes, 105u, lodSkin, err, true), err);
        CHECK(lodSkin.vertexOffset == 100u);
        REQUIRE(lodSkin.indices.size() == 3u);
        CHECK(lodSkin.indices[0] == 100u);
        CHECK(lodSkin.indices[2] == 102u);
    }

    // SKEL + SKPD parent merge (with swapped bone order by boneNameCRC and alias-of-own sequence)
    {
        M2Sequence pStand{}; pStand.id = 0u; pStand.duration = 2000u; pStand.flags = M2SequenceFlags::InlineData; pStand.aliasNext = 2u;
        M2Sequence pWalk{};  pWalk.id  = 4u; pWalk.duration  = 1000u; pWalk.flags  = M2SequenceFlags::InlineData; pWalk.aliasNext  = 1u;
        M2Sequence pAlias{}; pAlias.id = 99u; pAlias.duration = 2000u; pAlias.flags = M2SequenceFlags::InlineData | M2SequenceFlags::IsAlias; pAlias.aliasNext = 0u;

        const auto parentBytes = BuildSyntheticSkel(
            "ParentSkel", 0u,
            { 0xAAA1u, 0xBBB2u, 0xCCC3u },
            { -1, 0, 0 },
            { pStand, pWalk, pAlias },
            { 0, 1, 2 },
            10.0f, 20.0f,
            { { 4u, 0u, 77001u } });

        M2Sequence cStand{}; cStand.id = 0u; cStand.duration = 2500u; cStand.flags = M2SequenceFlags::InlineData; cStand.aliasNext = 0u;
        // Swap bone 1 and bone 2 in child to verify boneNameCRC matching!
        const auto childBytes = BuildSyntheticSkel(
            "ChildSkel", 30002u,
            { 0xAAA1u, 0xCCC3u, 0xBBB2u },
            { -1, 0, 0 },
            { cStand },
            { 0 },
            99.0f, 0.0f,
            { { 0u, 0u, 88001u } });

        M2SkeletonData parentSkel, childSkel;
        REQUIRE_MESSAGE(ParseM2Skel(parentBytes, parentSkel, err), err);
        REQUIRE_MESSAGE(ParseM2Skel(childBytes, childSkel, err), err);
        CHECK(childSkel.parentSkeletonId == 30002u);

        REQUIRE_MESSAGE(MergeParentSkel(childSkel, parentSkel, &err), err);
        CHECK(childSkel.ownSequenceCount == 1u);
        REQUIRE(childSkel.sequences.size() == 3u);
        CHECK(childSkel.sequences[0].id == 0u);
        CHECK(childSkel.sequences[0].duration == 2500u); // child's Stand kept
        CHECK(childSkel.sequences[1].id == 4u);
        CHECK(childSkel.sequences[1].fromParentSkel == 1u);
        CHECK(childSkel.sequences[2].id == 99u);
        CHECK(childSkel.sequences[2].duration == 2500u); // parent's alias of Stand now plays child's Stand!

        // Check merged bone 0 translation track: seq 0 -> 99.0f (child), seq 1 -> 20.0f (parent), seq 2 -> 99.0f (alias of child)
        const M2TrackHeader& tr = childSkel.bones[0].translation;
        REQUIRE(tr.seqRangeCount == 3u);
        const auto& r0 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 0u];
        const auto& r1 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 1u];
        const auto& r2 = childSkel.tracks.seqRanges[tr.seqRangeOffset + 2u];
        CHECK(childSkel.tracks.vec3Values[r0.valueOffset].x == doctest::Approx(99.0f));
        CHECK(childSkel.tracks.vec3Values[r1.valueOffset].x == doctest::Approx(20.0f));
        CHECK(childSkel.tracks.vec3Values[r2.valueOffset].x == doctest::Approx(99.0f));
        REQUIRE(childSkel.parentAnimFileIds.size() == 1u);
        CHECK(childSkel.parentAnimFileIds[0].fileDataId == 77001u);
    }

    // ANIM: raw stock + chunked AFM2 / AFSB / AFSA
    {
        const uint8_t rawAnim[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        M2AnimData aRaw;
        REQUIRE_MESSAGE(ParseM2Anim(rawAnim, aRaw, err), err);
        CHECK(!aRaw.isChunked);
        CHECK(aRaw.ModelSection().size() == 12u);
        CHECK(aRaw.BoneSection().size() == 12u);

        BinWriter cw;
        const uint8_t mBytes[4] = { 0x11, 0x22, 0x33, 0x44 };
        const uint8_t bBytes[6] = { 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA };
        cw.AppendChunk(kTagAFM2, mBytes);
        cw.AppendChunk(kTagAFSB, bBytes);

        M2AnimData aChunked;
        REQUIRE_MESSAGE(ParseM2Anim(cw.buf, aChunked, err), err);
        CHECK(aChunked.isChunked);
        CHECK(aChunked.hasDistinctBones);
        CHECK(!aChunked.hasDistinctAttachments);
        CHECK(aChunked.ModelSection().size() == 4u);
        CHECK(aChunked.BoneSection().size() == 6u);
        CHECK(aChunked.AttachmentSection().size() == 4u); // falls back to AFM2
    }
}

TEST_CASE("M2Asset rejects hostile, truncated, and OOB inputs cleanly") {
    M2ModelData model;
    M2SkinData skin;
    M2SkeletonData skel;
    M2AnimData anim;
    std::string err;

    // Empty & tiny buffers
    CHECK(!ParseM2({}, model, err));
    CHECK(!err.empty());
    CHECK(!ParseM2Skin({}, 10u, skin, err));
    CHECK(!ParseM2Skel({}, skel, err));
    CHECK(!ParseM2Anim({}, anim, err));

    // Bad magic
    const uint8_t badMagic[16] = { 'B', 'A', 'D', '!', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    CHECK(!ParseM2(badMagic, model, err));
    CHECK(!ParseM2Skin(badMagic, 10u, skin, err));
    CHECK(!ParseM2Skel(badMagic, skel, err));

    // Truncated MD21 chunk size overflow (0xFFFFFFFF)
    {
        BinWriter w;
        w.Append<uint32_t>(kTagMD21);
        w.Append<uint32_t>(0xFFFFFFFFu);
        w.Append<uint32_t>(0u);
        CHECK(!ParseM2(w.buf, model, err));
    }

    // MD20 with integer-overflow vertex count (0x7FFFFFFF)
    {
        auto m = BuildSyntheticMd20V264();
        const uint32_t huge = 0x7FFFFFFFu;
        std::memcpy(m.data() + 0x3Cu, &huge, 4u);
        CHECK(!ParseM2(m, model, err));
    }

    // MD20 with OOB inline keyframe offset
    {
        auto m = BuildSyntheticMd20V264();
        // Corrupt bone 0's inline sequence 0 timestamp offset past EOF
        uint32_t boneOff = 0u;
        std::memcpy(&boneOff, m.data() + 0x30u, 4u);
        uint32_t tsTabOff = 0u;
        std::memcpy(&tsTabOff, m.data() + boneOff + 0x18u, 4u);
        const uint32_t badOff = 0x00F00000u;
        std::memcpy(m.data() + tsTabOff + 4u, &badOff, 4u);
        CHECK(!ParseM2(m, model, err));
    }

    // SKIN referencing model vertex >= modelVertexCount
    {
        M2Submesh sm{};
        sm.vertexStart = 0u; sm.vertexCount = 3u; sm.indexStart = 0u; sm.indexCount = 3u;
        const auto s = BuildSyntheticSkin({ 0u, 1u, 999u }, { 0u, 1u, 2u }, { sm }, {});
        CHECK(!ParseM2Skin(s, 10u, skin, err));
    }

    // Truncated chunked .anim
    {
        BinWriter w;
        w.Append<uint32_t>(kTagAFM2);
        w.Append<uint32_t>(500u);
        w.Append<uint32_t>(0u);
        CHECK(!ParseM2Anim(w.buf, anim, err));
    }
}

TEST_CASE("M2Asset real game data parse benchmark (auto-skips if WXL_HOST_TEST_GAME Data absent)") {
    const char* envGame = std::getenv("WXL_HOST_TEST_GAME");
    const std::filesystem::path dataRoot =
        (envGame && envGame[0]) ? (std::filesystem::path(envGame) / "Data")
                                : std::filesystem::path();
    std::error_code ec;
    if (!std::filesystem::exists(dataRoot, ec)) {
        MESSAGE("Data folder not present (set WXL_HOST_TEST_GAME to run): skipped");
        return;
    }

    // 1. Scan loose patch directories under Data\ for .m2/.skin/.skel files (including large HD .skel files!).
    std::vector<std::filesystem::path> looseM2s;
    std::vector<std::filesystem::path> looseSkels;
    for (const auto& entry : std::filesystem::directory_iterator(dataRoot, ec)) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        for (auto it = std::filesystem::recursive_directory_iterator(entry.path(), ec);
             it != std::filesystem::recursive_directory_iterator();
             it.increment(ec)) {
            if (ec || !it->is_regular_file(ec)) {
                continue;
            }
            std::string ext = it->path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            });
            if (ext == ".m2" && looseM2s.size() < 200u) {
                looseM2s.push_back(it->path());
            } else if (ext == ".skel") {
                looseSkels.push_back(it->path());
            }
        }
    }

    // Sort loose .skel largest-first so >10 MiB HD character skeletons are exercised first.
    std::sort(looseSkels.begin(), looseSkels.end(), [&](const auto& a, const auto& b) {
        std::error_code e1, e2;
        return std::filesystem::file_size(a, e1) > std::filesystem::file_size(b, e2);
    });

    size_t parsedM2    = 0u;
    size_t parsedSkins = 0u;
    size_t parsedSkels = 0u;
    size_t maxBones    = 0u;
    size_t maxVerts    = 0u;
    size_t largeSkels  = 0u;
    double totalM2Ms   = 0.0;
    double totalSkelMs = 0.0;

    std::vector<uint8_t> bytes;
    std::string err;

    const size_t maxM2ToTest = (std::min)(looseM2s.size(), size_t{ 40u });
    for (size_t i = 0u; i < maxM2ToTest; ++i) {
        if (!ReadDiskFile(looseM2s[i], bytes)) {
            continue;
        }
        M2ModelData m;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ParseM2(bytes, m, err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        REQUIRE_MESSAGE(ok, looseM2s[i].string() << ": " << err);
        ++parsedM2;
        totalM2Ms += ms;
        maxBones = (std::max)(maxBones, m.bones.size());
        maxVerts = (std::max)(maxVerts, m.vertices.size());

        // Try matching 00.skin next to the .m2
        std::filesystem::path skinPath = looseM2s[i];
        skinPath.replace_extension();
        skinPath += "00.skin";
        if (std::filesystem::exists(skinPath, ec) && ReadDiskFile(skinPath, bytes)) {
            M2SkinData s;
            REQUIRE_MESSAGE(ParseM2Skin(bytes, static_cast<uint32_t>(m.vertices.size()), s, err),
                            skinPath.string() << ": " << err);
            ++parsedSkins;
        }
    }

    const size_t maxSkelToTest = (std::min)(looseSkels.size(), size_t{ 20u });
    for (size_t i = 0u; i < maxSkelToTest; ++i) {
        if (!ReadDiskFile(looseSkels[i], bytes)) {
            continue;
        }
        M2SkeletonData sk;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ParseM2Skel(bytes, sk, err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        REQUIRE_MESSAGE(ok, looseSkels[i].string() << ": " << err);
        ++parsedSkels;
        totalSkelMs += ms;
        maxBones = (std::max)(maxBones, sk.bones.size());
        if (bytes.size() >= (10u << 20)) {
            ++largeSkels;
            std::printf("[M2AssetTest] Large SKEL %s (%.2f MiB): %zu bones, %zu seqs parsed in %.2f ms\n",
                        looseSkels[i].filename().string().c_str(),
                        static_cast<double>(bytes.size()) / (1024.0 * 1024.0),
                        sk.bones.size(), sk.sequences.size(), ms);
        }
    }

    // 2. Also mount via FileSystem to exercise archive-resident MD20/MD21/SKIN/SKEL if loose folders had few.
    if (parsedM2 < 10u || parsedSkels == 0u) {
        MountOptions opt;
        opt.dataFolder = dataRoot;
        auto mounted = FileSystem::Mount(opt, 4, {});
        if (mounted) {
            const FileSystem& fs = *mounted.value();
            std::vector<std::string> archM2s;
            std::vector<std::string> archSkels;
            fs.Enumerate("*.m2", [&](std::string_view p, const FileInfo&) {
                if (archM2s.size() < 25u) archM2s.emplace_back(p);
            });
            fs.Enumerate("*.skel", [&](std::string_view p, const FileInfo& info) {
                if (archSkels.size() < 15u || info.size >= (10u << 20)) {
                    archSkels.emplace_back(p);
                }
            });

            for (const std::string& p : archM2s) {
                auto data = fs.Read(p);
                if (!data) continue;
                const auto span = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(data.value().data()), data.value().size());
                M2ModelData m;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = ParseM2(span, m, err);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                REQUIRE_MESSAGE(ok, p << ": " << err);
                ++parsedM2;
                totalM2Ms += ms;
                maxBones = (std::max)(maxBones, m.bones.size());
                maxVerts = (std::max)(maxVerts, m.vertices.size());

                std::string skinP = p.substr(0, p.size() - 3u) + "00.skin";
                if (auto sData = fs.Read(skinP)) {
                    const auto sSpan = std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t*>(sData.value().data()), sData.value().size());
                    M2SkinData s;
                    REQUIRE_MESSAGE(ParseM2Skin(sSpan, static_cast<uint32_t>(m.vertices.size()), s, err),
                                    skinP << ": " << err);
                    ++parsedSkins;
                }
            }

            // Test up to 10 mounted .skel files (prioritizing largest)
            std::sort(archSkels.begin(), archSkels.end(), [&](const std::string& a, const std::string& b) {
                auto ia = fs.Info(a);
                auto ib = fs.Info(b);
                return (ia ? ia.value().size : 0u) > (ib ? ib.value().size : 0u);
            });
            for (size_t i = 0u; i < (std::min)(archSkels.size(), size_t{ 10u }); ++i) {
                auto data = fs.Read(archSkels[i]);
                if (!data) continue;
                const auto span = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(data.value().data()), data.value().size());
                M2SkeletonData sk;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = ParseM2Skel(span, sk, err);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                REQUIRE_MESSAGE(ok, archSkels[i] << ": " << err);
                ++parsedSkels;
                totalSkelMs += ms;
                maxBones = (std::max)(maxBones, sk.bones.size());
                if (span.size() >= (10u << 20)) {
                    ++largeSkels;
                    std::printf("[M2AssetTest] Mounted Large SKEL %s (%.2f MiB): %zu bones, %zu seqs parsed in %.2f ms\n",
                                archSkels[i].c_str(),
                                static_cast<double>(span.size()) / (1024.0 * 1024.0),
                                sk.bones.size(), sk.sequences.size(), ms);
                }
            }
        }
    }

    std::printf("[M2AssetTest] Real data summary: %zu M2 (%.2f ms total), %zu SKIN, %zu SKEL (%zu >=10 MiB, %.2f ms total), maxBones=%zu, maxVerts=%zu\n",
                parsedM2, totalM2Ms, parsedSkins, parsedSkels, largeSkels, totalSkelMs, maxBones, maxVerts);
    std::fflush(stdout);
    CHECK(parsedM2 > 0u);
}
