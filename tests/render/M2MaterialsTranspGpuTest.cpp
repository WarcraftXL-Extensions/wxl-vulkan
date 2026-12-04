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

TEST_CASE("M2Renderer GPU: animated M2Color/UV/discard, sorted transparents, native fadeAlpha, and 256-bit SubmeshVis") {
    MatTestLogCounters logs;
    const Logger       log(MatTestLogPrint, &logs);
    ProbeOptions       probeOpt;
    probeOpt.validation = true;

    auto ctxRes = Context::Create(probeOpt, log);
    if (!ctxRes) {
        MESSAGE("No Vulkan 1.3 GPU adapter meeting the floor: " << ctxRes.Failure().what);
        return;
    }

    Context&        context   = *ctxRes.Value();
    REQUIRE_MESSAGE(context.Instance().Validation(), "Vulkan validation layer must be active");
    rhi::Device&    device    = context.Device();
    rhi::Allocator& allocator = context.Allocator();
    const auto&     vk        = device.Vk();

    auto bindlessRes = core::Bindless::Create(device, core::BindlessDesc());
    auto framesRes   = core::Frames::Create(device, allocator, context.Graphics(), core::FramesDesc());
    REQUIRE(static_cast<bool>(bindlessRes));
    REQUIRE(static_cast<bool>(framesRes));
    core::Bindless& bindless = *bindlessRes.Value();
    core::Frames&   frames   = *framesRes.Value();

    // Virtual filesystem holding synthetic models for all the test scenarios.
    ankerl::unordered_dense::map<std::string, std::vector<uint8_t>> vfs;
    vfs[NormalizeM2Path("Textures\\SplitWhiteBlue.blp")] = MakeSplitBlp2();
    vfs[NormalizeM2Path("Textures\\OpaqueGreen.blp")]    = MakeSolidBlp2(0u, 200u, 0u, 255u);
    vfs[NormalizeM2Path("Textures\\OpaqueRed.blp")]      = MakeSolidBlp2(240u, 0u, 0u, 255u);
    vfs[NormalizeM2Path("Textures\\AlphaRed50.blp")]     = MakeSolidBlp2(240u, 0u, 0u, 128u);
    vfs[NormalizeM2Path("Textures\\AlphaBlue50.blp")]    = MakeSolidBlp2(0u, 0u, 240u, 128u);
    vfs[NormalizeM2Path("Textures\\AlphaRed100.blp")]    = MakeSolidBlp2(240u, 0u, 0u, 255u);
    vfs[NormalizeM2Path("Textures\\AddWhite.blp")]       = MakeSolidBlp2(200u, 200u, 200u, 255u);
    vfs[NormalizeM2Path("Textures\\AddGreen.blp")]       = MakeSolidBlp2(0u, 100u, 0u, 255u);

    // 1) Animated color + UV + hidden alpha=0 discard opaque quad.
    vfs[NormalizeM2Path("World\\AnimMat.m2")]     = BuildQuadM2("Textures\\SplitWhiteBlue.blp", 0u, true);
    vfs[NormalizeM2Path("World\\AnimMat00.skin")] = BuildQuadSkin(1u, 0u, 0u, 0u);

    // 2) Opaque green wall, AlphaBlend Red/Blue, Additive White/Green, AlphaBlend solid Red (for fadeAlpha).
    vfs[NormalizeM2Path("World\\WallGreen.m2")]     = BuildQuadM2("Textures\\OpaqueGreen.blp", 0u, false);
    vfs[NormalizeM2Path("World\\WallGreen00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu);
    vfs[NormalizeM2Path("World\\TranspRed.m2")]     = BuildQuadM2("Textures\\AlphaRed50.blp", 2u, false);
    vfs[NormalizeM2Path("World\\TranspRed00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu, 0x0010u);
    vfs[NormalizeM2Path("World\\TranspBlue.m2")]     = BuildQuadM2("Textures\\AlphaBlue50.blp", 2u, false);
    vfs[NormalizeM2Path("World\\TranspBlue00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu, 0x0010u);
    vfs[NormalizeM2Path("World\\TranspRedFull.m2")]     = BuildQuadM2("Textures\\AlphaRed100.blp", 2u, false);
    vfs[NormalizeM2Path("World\\TranspRedFull00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu, 0x0010u);
    vfs[NormalizeM2Path("World\\AddWhite.m2")]     = BuildQuadM2("Textures\\AddWhite.blp", 4u, false);
    vfs[NormalizeM2Path("World\\AddWhite00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu, 0x0010u);
    vfs[NormalizeM2Path("World\\AddGreen.m2")]     = BuildQuadM2("Textures\\AddGreen.blp", 4u, false);
    vfs[NormalizeM2Path("World\\AddGreen00.skin")] = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu, 0x0010u);

    // 3) High-index submesh (index 130 >= 128) opaque red quad for 256-bit SubmeshVisMask test.
    vfs[NormalizeM2Path("World\\Sub130.m2")]     = BuildQuadM2("Textures\\OpaqueRed.blp", 0u, false);
    vfs[NormalizeM2Path("World\\Sub13000.skin")] = BuildQuadSkin(132u, 130u, 0xFFFFu, 0xFFFFu);

    // 4) NoAlphaAdd (blendMode 3) with low M2Color alpha (~0.05) and static opaque white quad for ModelTint test.
    vfs[NormalizeM2Path("Textures\\OpaqueWhite.blp")]   = MakeSolidBlp2(240u, 240u, 240u, 255u);
    vfs[NormalizeM2Path("World\\NoAlphaAddLow.m2")]     = BuildLowAlphaQuadM2("Textures\\AddWhite.blp", 3u, 1638u);
    vfs[NormalizeM2Path("World\\NoAlphaAddLow00.skin")] = BuildQuadSkin(1u, 0u, 0u, 0xFFFFu, 0x0010u);
    vfs[NormalizeM2Path("World\\TintWhite.m2")]         = BuildQuadM2("Textures\\OpaqueWhite.blp", 0u, false);
    vfs[NormalizeM2Path("World\\TintWhite00.skin")]     = BuildQuadSkin(1u, 0u, 0xFFFFu, 0xFFFFu);

    M2AssetCacheDesc cacheDesc;
    cacheDesc.workerThreads     = 1u;
    cacheDesc.maxModelsPerFlush = 16u;
    cacheDesc.readFile          = [&vfs](const std::string& p, std::vector<uint8_t>& out) -> bool {
        auto it = vfs.find(NormalizeM2Path(p));
        if (it == vfs.end()) return false;
        out = it->second;
        return true;
    };

    M2AssetCache cache(device, allocator, bindless, std::move(cacheDesc), &frames);
    M2Renderer   renderer(device, allocator, bindless, cache, &frames);

    const uint64_t kAnimMat       = cache.RequestModel({ 0u, "World\\AnimMat.m2", { "World\\AnimMat00.skin" }, {}, {} });
    const uint64_t kWallGreen     = cache.RequestModel({ 0u, "World\\WallGreen.m2", { "World\\WallGreen00.skin" }, {}, {} });
    const uint64_t kTranspRed     = cache.RequestModel({ 0u, "World\\TranspRed.m2", { "World\\TranspRed00.skin" }, {}, {} });
    const uint64_t kTranspBlue    = cache.RequestModel({ 0u, "World\\TranspBlue.m2", { "World\\TranspBlue00.skin" }, {}, {} });
    const uint64_t kTranspFull    = cache.RequestModel({ 0u, "World\\TranspRedFull.m2", { "World\\TranspRedFull00.skin" }, {}, {} });
    const uint64_t kAddWhite      = cache.RequestModel({ 0u, "World\\AddWhite.m2", { "World\\AddWhite00.skin" }, {}, {} });
    const uint64_t kAddGreen      = cache.RequestModel({ 0u, "World\\AddGreen.m2", { "World\\AddGreen00.skin" }, {}, {} });
    const uint64_t kSub130        = cache.RequestModel({ 0u, "World\\Sub130.m2", { "World\\Sub13000.skin" }, {}, {} });
    const uint64_t kNoAlphaAddLow = cache.RequestModel({ 0u, "World\\NoAlphaAddLow.m2", { "World\\NoAlphaAddLow00.skin" }, {}, {} });
    const uint64_t kTintWhite     = cache.RequestModel({ 0u, "World\\TintWhite.m2", { "World\\TintWhite00.skin" }, {}, {} });

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cache.Stats().pendingUploadModels < 10u && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(cache.Stats().pendingUploadModels == 10u);

    constexpr uint32_t kW = 64u, kH = 64u;
    rhi::ImageDesc cDesc;
    cDesc.format = VK_FORMAT_B8G8R8A8_UNORM;
    cDesc.width  = kW; cDesc.height = kH;
    cDesc.usage  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    cDesc.name   = "m2mat-color";
    auto cRes    = allocator.CreateImage(cDesc);
    REQUIRE(static_cast<bool>(cRes));
    rhi::Image cImg = cRes.Value();

    rhi::ImageDesc dDesc;
    dDesc.format = VK_FORMAT_D32_SFLOAT;
    dDesc.width  = kW; dDesc.height = kH;
    dDesc.usage  = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    dDesc.name   = "m2mat-depth";
    auto dRes    = allocator.CreateImage(dDesc);
    REQUIRE(static_cast<bool>(dRes));
    rhi::Image dImg = dRes.Value();

    VkImageViewCreateInfo civ = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    civ.image = cImg.handle; civ.viewType = VK_IMAGE_VIEW_TYPE_2D; civ.format = cDesc.format;
    civ.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    VkImageView cView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &civ, nullptr, &cView) == VK_SUCCESS);

    VkImageViewCreateInfo div = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    div.image = dImg.handle; div.viewType = VK_IMAGE_VIEW_TYPE_2D; div.format = dDesc.format;
    div.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u };
    VkImageView dView = VK_NULL_HANDLE;
    REQUIRE(vk.vkCreateImageView(device.Handle(), &div, nullptr, &dView) == VK_SUCCESS);

    rhi::BufferDesc rbDesc;
    rbDesc.size  = static_cast<uint64_t>(kW) * kH * 4u;
    rbDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    rbDesc.use   = rhi::MemoryUse::GpuToCpu;
    rbDesc.name  = "m2mat-rb";
    auto rbRes   = allocator.CreateBuffer(rbDesc);
    REQUIRE(static_cast<bool>(rbRes));
    rhi::Buffer rb = rbRes.Value();

    auto makeInst = [](uint32_t slotId, uint64_t modelKey, float z, uint8_t fadeAlpha = 255u) {
        NativeM2InstanceRecord rec{};
        rec.slotId    = slotId;
        rec.flags     = kNativeM2InstActive | kNativeM2InstHasFadeAlpha;
        rec.fadeAlpha = fadeAlpha;
        rec.modelKey  = modelKey;
        const float c44[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,z,1 };
        PackNativeM2Matrix(c44, rec);
        return rec;
    };

    const NativeM2InstanceRecord insts[] = {
        makeInst(0u, kAnimMat,       2.0f, 255u), // animated material test
        makeInst(1u, kWallGreen,     5.0f, 255u), // opaque wall at z=5 (clipZ=0.5)
        makeInst(2u, kTranspRed,     3.0f, 255u), // AlphaBlend Red at z=3 (farther)
        makeInst(3u, kTranspBlue,    1.0f, 255u), // AlphaBlend Blue at z=1 (closer)
        makeInst(4u, kAddWhite,      7.0f, 255u), // Additive White behind wall at z=7 (occluded)
        makeInst(5u, kAddGreen,      2.0f, 255u), // Additive Green at z=2 (verifies Blue@1 did not write depth)
        makeInst(6u, kSub130,        2.0f, 128u), // Opaque Red with 50% native fadeAlpha (IGN dissolve)
        makeInst(7u, kTranspFull,    2.0f, 128u), // Transparent Red with 50% native fadeAlpha modulation
        makeInst(8u, kSub130,        2.0f, 255u), // Opaque Red at submesh 130 (256-bit visibility test)
        makeInst(9u, kNoAlphaAddLow, 2.0f, 255u), // NoAlphaAdd white glow at low matColor.a (0.05)
        makeInst(10u, kTintWhite,    2.0f, 255u), // Static opaque white quad without animated tracks (ModelTint test)
    };
    renderer.UpsertInstances(insts);

    bool uploaded = false;
    auto runFrame = [&](uint64_t opaqueMask,
                        uint64_t transpMask,
                        uint64_t transpMask2,
                        uint32_t animTimeMs,
                        uint64_t frameSerial,
                        std::vector<uint8_t>& outBgra) {
        core::FrameSlot* slot = frames.Begin();
        REQUIRE(slot != nullptr);
        VkCommandBuffer cmd = slot->commands;

        if (!uploaded) {
            const FlushResult fr = cache.FlushPendingUploads(cmd, *slot->staging, &frames);
            REQUIRE(fr.modelsUploaded == 10u);
            uploaded = true;
        }

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        BarrierImg(vk, cmd, dImg.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0u,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        const VkClearColorValue        bg     = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkClearDepthStencilValue ds     = { 1.0f, 0u };
        const VkImageSubresourceRange  cRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        const VkImageSubresourceRange  dRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u };
        vk.vkCmdClearColorImage(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg, 1u, &cRange);
        vk.vkCmdClearDepthStencilImage(cmd, dImg.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ds, 1u, &dRange);

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        BarrierImg(vk, cmd, dImg.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

        M2DrawContext ctx;
        ctx.colorView   = cView;
        ctx.colorFormat = cDesc.format;
        ctx.depthView   = dView;
        ctx.depthFormat = dDesc.format;
        ctx.hasStencil  = false;
        ctx.renderArea  = { { 0, 0 }, { kW, kH } };
        ctx.viewport    = { 0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f };
        ctx.scissor     = { { 0, 0 }, { kW, kH } };
        ctx.view[0]     = ctx.view[5] = ctx.view[10] = ctx.view[15] = 1.0f;
        ctx.proj[0]     = 0.5f; ctx.proj[5] = 0.5f; ctx.proj[10] = 0.1f; ctx.proj[15] = 1.0f;
        ctx.flipClipY   = true;
        ctx.animTimeMs  = animTimeMs;
        ctx.frameSerial = frameSerial;

        if (opaqueMask != 0ull) {
            const uint64_t bits[1] = { opaqueMask };
            renderer.DrawOpaque(cmd, slot->index, ctx, bits);
        }
        if (transpMask != 0ull) {
            const uint64_t bits[1] = { transpMask };
            renderer.DrawTransparent(cmd, slot->index, ctx, bits);
        }
        if (transpMask2 != 0ull) {
            const uint64_t bits[1] = { transpMask2 };
            renderer.DrawTransparent(cmd, slot->index, ctx, bits);
        }

        BarrierImg(vk, cmd, cImg.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        cp.imageExtent      = { kW, kH, 1u };
        vk.vkCmdCopyImageToBuffer(cmd, cImg.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1u, &cp);

        REQUIRE(frames.Submit(*slot, VK_NULL_HANDLE, VK_NULL_HANDLE) != 0u);
        REQUIRE(frames.WaitIdle());
        allocator.Invalidate(rb);
        outBgra.resize(static_cast<size_t>(kW) * kH * 4u);
        std::memcpy(outBgra.data(), rb.mapped, outBgra.size());
    };

    std::vector<uint8_t> img;
    auto px = [&](uint32_t x, uint32_t y, uint32_t ch) -> uint8_t {
        return img[(y * kW + x) * 4u + ch]; // 0=B, 1=G, 2=R
    };

    // 1. Animated M2Color tint, M2TextureTransform UV offset, and alpha==0 discard.
    runFrame(1ull << 0u, 0ull, 0ull, 0u, 1u, img);
    CHECK(px(32u, 32u, 2u) > 200u); // Red tint * White left half -> Red
    CHECK(px(32u, 32u, 1u) < 25u);
    CHECK(px(32u, 32u, 0u) < 25u);

    runFrame(1ull << 0u, 0ull, 0ull, 1000u, 2u, img);
    CHECK(px(32u, 32u, 0u) > 200u); // UV +0.5 -> Blue right half * White tint -> Blue
    CHECK(px(32u, 32u, 1u) < 25u);
    CHECK(px(32u, 32u, 2u) < 25u);

    runFrame(1ull << 0u, 0ull, 0ull, 2000u, 3u, img);
    CHECK(px(32u, 32u, 0u) < 10u); // alpha == 0 discards opaque batch cleanly
    CHECK(px(32u, 32u, 1u) < 10u);
    CHECK(px(32u, 32u, 2u) < 10u);

    // 2. Sorted transparent pass (AlphaBlend back-to-front + depth test ON + depth write OFF + Add).
    // Pass 1: Opaque Green@5, then TranspRed@3 + TranspBlue@1 + AddWhite@7 (occluded).
    // Expected back-to-front: Green(0,200,0) -> +Red(0.5)->(120,100,0) -> +Blue(0.5)->(60,50,120).
    runFrame(1ull << 1u, (1ull << 2u) | (1ull << 3u) | (1ull << 4u), 0ull, 0u, 4u, img);
    CHECK(px(32u, 32u, 0u) > 105u); // Blue on top (~120)
    CHECK(px(32u, 32u, 0u) < 140u);
    CHECK(px(32u, 32u, 2u) > 45u);  // Red underneath (~60), proves AddWhite@7 was depth-occluded
    CHECK(px(32u, 32u, 2u) < 75u);
    CHECK(px(32u, 32u, 1u) > 35u);
    CHECK(px(32u, 32u, 1u) < 65u);

    // Same setup + second DrawTransparent with AddGreen@2 (behind Blue@1, in front of Wall@5).
    // Proves Blue@1 had depthWrite OFF: AddGreen@2 passes depth test and adds +100 to green -> ~150!
    runFrame(1ull << 1u, (1ull << 2u) | (1ull << 3u), 1ull << 5u, 0u, 5u, img);
    CHECK(px(32u, 32u, 1u) > 135u);
    CHECK(px(32u, 32u, 1u) < 170u);

    // 3. Native fadeAlpha IGN dissolve on opaque & alpha modulation on transparent.
    runFrame(1ull << 6u, 0ull, 0ull, 0u, 6u, img);
    uint32_t litPx = 0u, discardedPx = 0u;
    for (uint32_t y = 24u; y < 40u; ++y) {
        for (uint32_t x = 24u; x < 40u; ++x) {
            if (px(x, y, 2u) > 200u) ++litPx;
            else if (px(x, y, 2u) < 10u) ++discardedPx;
        }
    }
    CHECK(litPx > 80u);
    CHECK(discardedPx > 80u);

    // Transparent quad (solid Red 240, alpha=255) modulated by fadeAlpha=128 -> ~120 over Black.
    runFrame(0ull, 1ull << 7u, 0ull, 0u, 7u, img);
    CHECK(px(32u, 32u, 2u) > 105u);
    CHECK(px(32u, 32u, 2u) < 135u);
    CHECK(px(32u, 32u, 1u) < 15u);

    // 4. 256-bit SubmeshVisMask (submesh index 130 in word 2).
    runFrame(1ull << 8u, 0ull, 0ull, 0u, 8u, img);
    CHECK(px(32u, 32u, 2u) > 200u); // visible by default

    NativeM2SubmeshVisRecord hide130{};
    hide130.slotId  = 8u;
    hide130.flags   = 0u;
    hide130.mask[0] = ~0ull;
    hide130.mask[1] = ~0ull;
    hide130.mask[2] = ~(1ull << (130u - 128u));
    hide130.mask[3] = ~0ull;
    renderer.UpsertSubmeshVisibility({ &hide130, 1u });

    runFrame(1ull << 8u, 0ull, 0ull, 0u, 9u, img);
    CHECK(px(32u, 32u, 2u) < 10u); // hidden via word 2 bit 2

    NativeM2SubmeshVisRecord showAll{};
    showAll.slotId = 8u;
    showAll.flags  = kNativeM2SubmeshVisAllVisible;
    for (uint64_t& word : showAll.mask) word = ~0ull;
    renderer.UpsertSubmeshVisibility({ &showAll, 1u });

    runFrame(1ull << 8u, 0ull, 0ull, 0u, 10u, img);
    CHECK(px(32u, 32u, 2u) > 200u); // restored to visible

    // 5. NoAlphaAdd (blendMode 3) scales RGB by low matColor.a instead of blowing out to full white.
    // AddWhite (200,200,200) * 0.05 alpha -> ~10 over black background (never ~200).
    runFrame(0ull, 1ull << 9u, 0ull, 0u, 11u, img);
    CHECK(px(32u, 32u, 2u) >= 5u);
    CHECK(px(32u, 32u, 2u) <= 20u);
    CHECK(px(32u, 32u, 1u) >= 5u);
    CHECK(px(32u, 32u, 1u) <= 20u);
    CHECK(px(32u, 32u, 0u) >= 5u);
    CHECK(px(32u, 32u, 0u) <= 20u);

    // 6. Custom ModelTint (diffuse + emissive) on a static model without animated material tracks.
    // Diffuse-only golden tint (0.83, 0.80, 0.11) on white (240) -> ~(199, 192, 26).
    NativeM2ModelTintRecord tintRec{};
    tintRec.slotId      = 10u;
    tintRec.flags       = 0u;
    tintRec.diffuse[0]  = 0.83f;
    tintRec.diffuse[1]  = 0.80f;
    tintRec.diffuse[2]  = 0.11f;
    tintRec.emissive[0] = 0.0f;
    tintRec.emissive[1] = 0.0f;
    tintRec.emissive[2] = 0.0f;
    renderer.UpsertModelTints({ &tintRec, 1u });

    runFrame(1ull << 10u, 0ull, 0ull, 0u, 12u, img);
    const uint8_t difOnlyR = px(32u, 32u, 2u);
    const uint8_t difOnlyG = px(32u, 32u, 1u);
    const uint8_t difOnlyB = px(32u, 32u, 0u);
    CHECK(difOnlyR >= 185u);
    CHECK(difOnlyR <= 212u);
    CHECK(difOnlyG >= 178u);
    CHECK(difOnlyG <= 205u);
    CHECK(difOnlyB >= 15u);
    CHECK(difOnlyB <= 40u);

    // Add emissive (0.2, 0.1, 0.0) -> R clamps to ~240, G rises to ~216, B stays golden (~26).
    tintRec.emissive[0] = 0.20f;
    tintRec.emissive[1] = 0.10f;
    tintRec.emissive[2] = 0.00f;
    renderer.UpsertModelTints({ &tintRec, 1u });

    runFrame(1ull << 10u, 0ull, 0ull, 0u, 13u, img);
    CHECK(px(32u, 32u, 2u) > difOnlyR + 20u);
    CHECK(px(32u, 32u, 1u) > difOnlyG + 12u);
    CHECK(px(32u, 32u, 0u) <= 40u);

    // Clear tint via kNativeM2TintClear -> restores neutral white (240, 240, 240).
    NativeM2ModelTintRecord clearTint{};
    clearTint.slotId = 10u;
    clearTint.flags  = kNativeM2TintClear;
    renderer.UpsertModelTints({ &clearTint, 1u });

    runFrame(1ull << 10u, 0ull, 0ull, 0u, 14u, img);
    CHECK(px(32u, 32u, 2u) > 225u);
    CHECK(px(32u, 32u, 1u) > 225u);
    CHECK(px(32u, 32u, 0u) > 225u);

    renderer.Shutdown(&frames);
    cache.Shutdown(&frames);
    REQUIRE(frames.WaitIdle());
    frames.Graves().CollectAll();
    allocator.Destroy(rb);
    vk.vkDestroyImageView(device.Handle(), dView, nullptr);
    vk.vkDestroyImageView(device.Handle(), cView, nullptr);
    allocator.Destroy(dImg);
    allocator.Destroy(cImg);

    CHECK(logs.errors == 0u);
    CHECK(logs.warnings == 0u);
}
