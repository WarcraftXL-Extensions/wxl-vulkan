/// Vulkan 1.3 GPU readback tests for animated M2 materials, sorted transparent passes,
/// native fadeAlpha dissolve/modulation, and 256-bit submesh visibility masks.

#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace wxl::vulkan::m2;
using namespace wxl::host::capture;
using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::m2;

namespace {

    struct MatTestLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    /// Records Vulkan validation errors and warnings during GPU test execution.
    void MatTestLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<MatTestLogCounters*>(user);
        c->errors += (level == LogLevel::Error) ? 1u : 0u;
        c->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* pfx = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", pfx, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    struct BinWriter {
        std::vector<uint8_t> buf;

        void Align(size_t a) {
            while (buf.size() % a != 0u) buf.push_back(0u);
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
        size_t AppendBytes(const void* data, size_t n) {
            const size_t at = Reserve(n);
            if (n > 0u) std::memcpy(buf.data() + at, data, n);
            return at;
        }
        void PatchArray(size_t at, uint32_t count, uint32_t offset) {
            PutAt<uint32_t>(at, count);
            PutAt<uint32_t>(at + 4u, offset);
        }
    };

    /// Builds an uncompressed 8x8 BGRA BLP2 image with a uniform solid color.
    std::vector<uint8_t> MakeSolidBlp2(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u);
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u;
        blp.buf[0x09u] = 8u;
        blp.PutAt<uint32_t>(0x0Cu, 8u);
        blp.PutAt<uint32_t>(0x10u, 8u);
        const size_t off = blp.Reserve(8u * 8u * 4u);
        for (size_t i = 0u; i < 64u; ++i) {
            blp.buf[off + i * 4u + 0u] = b;
            blp.buf[off + i * 4u + 1u] = g;
            blp.buf[off + i * 4u + 2u] = r;
            blp.buf[off + i * 4u + 3u] = a;
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, 8u * 8u * 4u);
        return blp.buf;
    }

    /// Builds an 8x8 BLP2 image split horizontally: left half (u < 0.5) white, right half (u >= 0.5) blue.
    std::vector<uint8_t> MakeSplitBlp2() {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u);
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u;
        blp.buf[0x09u] = 8u;
        blp.PutAt<uint32_t>(0x0Cu, 8u);
        blp.PutAt<uint32_t>(0x10u, 8u);
        const size_t off = blp.Reserve(8u * 8u * 4u);
        for (uint32_t y = 0u; y < 8u; ++y) {
            for (uint32_t x = 0u; x < 8u; ++x) {
                const size_t idx   = (y * 8u + x) * 4u;
                const bool   right = (x >= 4u);
                blp.buf[off + idx + 0u] = 240u;               // B
                blp.buf[off + idx + 1u] = right ? 0u : 240u;  // G
                blp.buf[off + idx + 2u] = right ? 0u : 240u;  // R
                blp.buf[off + idx + 3u] = 255u;               // A
            }
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, 8u * 8u * 4u);
        return blp.buf;
    }

    /// Writes a single-sequence inline M2Track into @p w at @p trackOff.
    template <typename T>
    void WriteSingleSeqTrack(BinWriter& w,
                             size_t trackOff,
                             uint16_t interpType,
                             int16_t globalSeq,
                             const std::vector<uint32_t>& times,
                             const std::vector<T>& vals) {
        w.PutAt<uint16_t>(trackOff + 0u, interpType);
        w.PutAt<int16_t>(trackOff + 2u, globalSeq);

        w.Align(4u);
        const size_t tsDataOff  = w.AppendBytes(times.data(), times.size() * sizeof(uint32_t));
        const size_t valDataOff = w.AppendBytes(vals.data(), vals.size() * sizeof(T));
        const size_t tsArrOff   = w.Reserve(8u);
        const size_t valArrOff  = w.Reserve(8u);
        w.PatchArray(tsArrOff, static_cast<uint32_t>(times.size()), static_cast<uint32_t>(tsDataOff));
        w.PatchArray(valArrOff, static_cast<uint32_t>(vals.size()), static_cast<uint32_t>(valDataOff));
        w.PatchArray(trackOff + 4u, 1u, static_cast<uint32_t>(tsArrOff));
        w.PatchArray(trackOff + 12u, 1u, static_cast<uint32_t>(valArrOff));
    }

    /// Builds a simple unlit MD20 quad model with one material (@p blendMode) and optional animated color/UV tracks.
    std::vector<uint8_t> BuildQuadM2(const std::string& texPath,
                                     uint16_t blendMode,
                                     bool withAnimMaterial) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        w.PutAt<float>(0xA0u, -2.0f); w.PutAt<float>(0xA4u, -2.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  2.0f); w.PutAt<float>(0xB0u,  2.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  3.0f);

        // One global sequence (3000 ms) so animated material tracks run cleanly without explicit sequence overrides.
        w.Align(4u);
        const uint32_t gDur = 3000u;
        const size_t   gOff = w.AppendBytes(&gDur, sizeof(gDur));
        w.PatchArray(0x14u, 1u, static_cast<uint32_t>(gOff));

        w.Align(16u);
        const size_t vOff     = w.Reserve(4u * sizeof(M2Vertex));
        M2Vertex     verts[4] = {};
        const float  uMax     = withAnimMaterial ? 0.35f : 1.0f;
        verts[0].pos[0] = -1.5f; verts[0].pos[1] = -1.5f; verts[0].uv0[0] = 0.05f; verts[0].uv0[1] = 0.9f;
        verts[1].pos[0] =  1.5f; verts[1].pos[1] = -1.5f; verts[1].uv0[0] = uMax;  verts[1].uv0[1] = 0.9f;
        verts[2].pos[0] =  1.5f; verts[2].pos[1] =  1.5f; verts[2].uv0[0] = uMax;  verts[2].uv0[1] = 0.1f;
        verts[3].pos[0] = -1.5f; verts[3].pos[1] =  1.5f; verts[3].uv0[0] = 0.05f; verts[3].uv0[1] = 0.1f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[2]      = 1.0f;
            verts[i].boneWeights[0] = 255u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        // 1 unlit material (TwoSided | Unlit = 0x05).
        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, 0x05u);
        w.PutAt<uint16_t>(matOff + 2u, blendMode);
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // 1 static texture.
        w.Align(4u);
        const size_t texOff = w.Reserve(16u);
        const size_t strOff = w.AppendBytes(texPath.c_str(), texPath.size() + 1u);
        w.PatchArray(texOff + 8u, static_cast<uint32_t>(texPath.size() + 1u), static_cast<uint32_t>(strOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        // texLookup = { 0 }, texUnitLookup = { 0 }.
        w.Align(4u);
        const size_t tlOff = w.Reserve(2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        w.Align(4u);
        const size_t tuOff = w.Reserve(2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        if (withAnimMaterial) {
            // M2Color (40 bytes): Step track on globalSeq 0:
            //   t=0 -> Red opaque, t=1000 -> White opaque, t=2000 -> White hidden (alpha=0).
            w.Align(4u);
            const size_t colOff = w.Reserve(40u);
            WriteSingleSeqTrack<M2Vec3>(w, colOff + 0u, 0u, 0, { 0u, 1000u, 2000u },
                                        { { 1.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, 1.0f } });
            WriteSingleSeqTrack<uint16_t>(w, colOff + 20u, 0u, 0, { 0u, 1000u, 2000u }, { 32767u, 32767u, 0u });
            w.PatchArray(0x48u, 1u, static_cast<uint32_t>(colOff));

            // M2TextureTransform (60 bytes): Step translation on globalSeq 0:
            //   t=0 -> (0,0,0), t=1000 -> (0.5,0,0) (shifts quad UVs from left white half to right blue half).
            w.Align(4u);
            const size_t xfOff = w.Reserve(60u);
            WriteSingleSeqTrack<M2Vec3>(w, xfOff + 0u, 0u, 0, { 0u, 1000u },
                                        { { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.0f, 0.0f } });
            w.PatchArray(0x60u, 1u, static_cast<uint32_t>(xfOff));

            // texTransformLookup = { 0 }.
            w.Align(4u);
            const size_t xflOff = w.Reserve(2u);
            w.PatchArray(0x98u, 1u, static_cast<uint32_t>(xflOff));
        }
        return w.buf;
    }

    /// Builds an unlit MD20 quad with @p blendMode and a constant M2Color alpha track set to @p fixed16Alpha.
    std::vector<uint8_t> BuildLowAlphaQuadM2(const std::string& texPath, uint16_t blendMode, uint16_t fixed16Alpha) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x44u, 1u);

        w.PutAt<float>(0xA0u, -2.0f); w.PutAt<float>(0xA4u, -2.0f); w.PutAt<float>(0xA8u, -1.0f);
        w.PutAt<float>(0xACu,  2.0f); w.PutAt<float>(0xB0u,  2.0f); w.PutAt<float>(0xB4u,  1.0f);
        w.PutAt<float>(0xB8u,  3.0f);

        w.Align(4u);
        const uint32_t gDur = 1000u;
        const size_t   gOff = w.AppendBytes(&gDur, sizeof(gDur));
        w.PatchArray(0x14u, 1u, static_cast<uint32_t>(gOff));

        w.Align(16u);
        const size_t vOff     = w.Reserve(4u * sizeof(M2Vertex));
        M2Vertex     verts[4] = {};
        verts[0].pos[0] = -1.5f; verts[0].pos[1] = -1.5f; verts[0].uv0[0] = 0.0f; verts[0].uv0[1] = 1.0f;
        verts[1].pos[0] =  1.5f; verts[1].pos[1] = -1.5f; verts[1].uv0[0] = 1.0f; verts[1].uv0[1] = 1.0f;
        verts[2].pos[0] =  1.5f; verts[2].pos[1] =  1.5f; verts[2].uv0[0] = 1.0f; verts[2].uv0[1] = 0.0f;
        verts[3].pos[0] = -1.5f; verts[3].pos[1] =  1.5f; verts[3].uv0[0] = 0.0f; verts[3].uv0[1] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[2]      = 1.0f;
            verts[i].boneWeights[0] = 255u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, 0x05u);
        w.PutAt<uint16_t>(matOff + 2u, blendMode);
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        w.Align(4u);
        const size_t texOff = w.Reserve(16u);
        const size_t strOff = w.AppendBytes(texPath.c_str(), texPath.size() + 1u);
        w.PatchArray(texOff + 8u, static_cast<uint32_t>(texPath.size() + 1u), static_cast<uint32_t>(strOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        w.Align(4u);
        const size_t tlOff = w.Reserve(2u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));
        w.Align(4u);
        const size_t tuOff = w.Reserve(2u);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        w.Align(4u);
        const size_t colOff = w.Reserve(40u);
        WriteSingleSeqTrack<M2Vec3>(w, colOff + 0u, 0u, 0, { 0u }, { { 1.0f, 1.0f, 1.0f } });
        WriteSingleSeqTrack<uint16_t>(w, colOff + 20u, 0u, 0, { 0u }, { fixed16Alpha });
        w.PatchArray(0x48u, 1u, static_cast<uint32_t>(colOff));
        return w.buf;
    }

    /// Builds a SKIN profile referencing one quad batch at @p submeshIndex (creating @p submeshCount submeshes).
    std::vector<uint8_t> BuildQuadSkin(uint16_t submeshCount,
                                       uint16_t activeSubmeshIdx,
                                       uint16_t colorIdx,
                                       uint16_t texXformComboIdx,
                                       uint16_t shaderId = 0u) {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);

        const size_t vOff = w.Reserve(8u);
        for (uint16_t i = 0u; i < 4u; ++i) w.PutAt<uint16_t>(vOff + i * 2u, i);
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));

        const uint16_t idx[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t   iOff   = w.AppendBytes(idx, sizeof(idx));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));

        w.Align(4u);
        const size_t smOff = w.Reserve(static_cast<size_t>(submeshCount) * 48u);
        const size_t aSm   = smOff + static_cast<size_t>(activeSubmeshIdx) * 48u;
        w.PutAt<uint16_t>(aSm + 6u, 4u);
        w.PutAt<uint16_t>(aSm + 10u, 6u);
        w.PatchArray(0x1Cu, submeshCount, static_cast<uint32_t>(smOff));

        w.Align(4u);
        const size_t bOff = w.Reserve(24u);
        w.PutAt<uint16_t>(bOff + 2u, shaderId);
        w.PutAt<uint16_t>(bOff + 4u, activeSubmeshIdx);
        w.PutAt<uint16_t>(bOff + 8u, colorIdx);
        w.PutAt<uint16_t>(bOff + 14u, 1u);               // textureCount
        w.PutAt<uint16_t>(bOff + 16u, 0u);               // textureComboIndex
        w.PutAt<uint16_t>(bOff + 18u, 0u);               // texCoordComboIndex
        w.PutAt<uint16_t>(bOff + 20u, 0xFFFFu);          // transparencyComboIndex
        w.PutAt<uint16_t>(bOff + 22u, texXformComboIdx); // texTransformComboIndex
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(bOff));
        return w.buf;
    }

    void BarrierImg(const VolkDeviceTable& vk, VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                    VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                    VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = srcS; b.srcAccessMask = srcA; b.dstStageMask = dstS; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u; dep.pImageMemoryBarriers = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "M2MaterialsTranspDrawGpuTest.inl"
