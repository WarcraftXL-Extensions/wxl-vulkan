// Vulkan 1.3 GPU validation & pixel/stencil readback test for wxl-vulkan-render-m2 M2Renderer + NativeM2 protocol.
// Verifies:
//   1. M2MD / M2IN / M2DR / M2CL binary round-trip through wxl::host::capture::ReadChunk + PackNativeM2Matrix row-vector math.
//   2. Full M2Renderer::DrawOpaque rendering Opaque + AlphaKey + TwoSided synthetic M2 models via vkCmdDrawIndexedIndirect
//      into a real B8G8R8A8_UNORM + D24S8/D32S8 Dynamic Rendering pass with WoW D3D9 projection + Y-flip.
//   3. CPU readback of lit textured pixels, AlphaKey cutout (alpha < 128/255 discarded leaving background & stencil 0),
//      semantic stencil == 3 (outdoor M2) and 0x43 (indoor M2 in a second DrawOpaque in the same frame),
//      SIMD frustum culling of off-screen instances, and 0 Vulkan validation errors/warnings.

#include <doctest/doctest.h>

#include "wxl/vulkan/m2/M2Asset.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/m2/M2AssetCache.hpp"
#include "wxl/vulkan/render/m2/M2Renderer.hpp"

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cmath>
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

    struct LogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void LogPrint(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = (level == LogLevel::Error) ? "error: " : (level == LogLevel::Warning) ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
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

    // Builds a solid or split-alpha BGRA8 BLP2 texture (16x16, 1 mip).
    // When splitAlpha is true, top half (y < h/2) has alpha=255 and bottom half (y >= h/2) has alpha=20.
    std::vector<uint8_t> MakeQuadBlp2(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, bool splitAlpha) {
        BinWriter blp;
        blp.Reserve(0x94u);
        blp.PutAt<uint32_t>(0x00u, 0x32504C42u); // 'BLP2'
        blp.PutAt<uint32_t>(0x04u, 1u);
        blp.buf[0x08u] = 3u; // raw BGRA8
        blp.buf[0x09u] = 8u; // alpha depth
        blp.buf[0x0Au] = 0u;
        blp.buf[0x0Bu] = 0u; // single mip
        blp.PutAt<uint32_t>(0x0Cu, w);
        blp.PutAt<uint32_t>(0x10u, h);

        const size_t byteSize = static_cast<size_t>(w) * h * 4u;
        const size_t off      = blp.Reserve(byteSize);
        for (uint32_t y = 0u; y < h; ++y) {
            const uint8_t a = (splitAlpha && y >= h / 2u) ? 20u : 255u;
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t p = off + (static_cast<size_t>(y) * w + x) * 4u;
                blp.buf[p + 0u] = b;
                blp.buf[p + 1u] = g;
                blp.buf[p + 2u] = r;
                blp.buf[p + 3u] = a;
            }
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, static_cast<uint32_t>(byteSize));
        return blp.buf;
    }

    // Builds a synthetic MD20 quad in the XY plane (z=0), local x in [-1, 1], y in [-1, 1], facing +Z (normal = 0,0,1).
    // Winding: (BL, BR, TR), (BL, TR, TL) -> CCW when viewed from +Z in D3D9 (+Y up) and Vulkan (Y-flipped + CCW).
    std::vector<uint8_t> BuildQuadM2(const std::string& texFile, uint16_t matFlags, uint16_t blendMode) {
        BinWriter w;
        w.Reserve(0x138u);
        w.PutAt<uint32_t>(0x00u, kTagMD20);
        w.PutAt<uint32_t>(0x04u, 264u);
        w.PutAt<uint32_t>(0x10u, 0u);
        w.PutAt<uint32_t>(0x44u, 1u); // numSkinProfiles

        // Bounding box [-1, -1, -0.1] .. [1, 1, 0.1], radius 1.5
        w.PutAt<float>(0xA0u, -1.0f);
        w.PutAt<float>(0xA4u, -1.0f);
        w.PutAt<float>(0xA8u, -0.1f);
        w.PutAt<float>(0xACu, 1.0f);
        w.PutAt<float>(0xB0u, 1.0f);
        w.PutAt<float>(0xB4u, 0.1f);
        w.PutAt<float>(0xB8u, 1.5f);

        w.Align(16u);
        const size_t vOff = w.Reserve(4u * sizeof(M2Vertex));
        // v0 = bottom-left (u=0, v=1), v1 = bottom-right (u=1, v=1), v2 = top-right (u=1, v=0), v3 = top-left (u=0, v=0)
        M2Vertex verts[4] = {};
        verts[0].pos[0] = -1.0f; verts[0].pos[1] = -1.0f; verts[0].pos[2] = 0.0f; verts[0].uv0[0] = 0.0f; verts[0].uv0[1] = 1.0f;
        verts[1].pos[0] =  1.0f; verts[1].pos[1] = -1.0f; verts[1].pos[2] = 0.0f; verts[1].uv0[0] = 1.0f; verts[1].uv0[1] = 1.0f;
        verts[2].pos[0] =  1.0f; verts[2].pos[1] =  1.0f; verts[2].pos[2] = 0.0f; verts[2].uv0[0] = 1.0f; verts[2].uv0[1] = 0.0f;
        verts[3].pos[0] = -1.0f; verts[3].pos[1] =  1.0f; verts[3].pos[2] = 0.0f; verts[3].uv0[0] = 0.0f; verts[3].uv0[1] = 0.0f;
        for (int i = 0; i < 4; ++i) {
            verts[i].normal[0] = 0.0f;
            verts[i].normal[1] = 0.0f;
            verts[i].normal[2] = 1.0f;
            verts[i].boneWeights[0] = 255u;
        }
        std::memcpy(w.buf.data() + vOff, verts, sizeof(verts));
        w.PatchArray(0x3Cu, 4u, static_cast<uint32_t>(vOff));

        // 1 material
        w.Align(4u);
        const size_t matOff = w.Reserve(4u);
        w.PutAt<uint16_t>(matOff + 0u, matFlags);
        w.PutAt<uint16_t>(matOff + 2u, blendMode);
        w.PatchArray(0x70u, 1u, static_cast<uint32_t>(matOff));

        // 1 static texture
        w.Align(4u);
        const size_t texOff = w.Reserve(16u);
        const size_t strOff = w.AppendBytes(texFile.c_str(), texFile.size() + 1u);
        w.PutAt<uint32_t>(texOff + 0u, 0u); // static type
        w.PutAt<uint32_t>(texOff + 4u, M2TextureFlags::WrapX | M2TextureFlags::WrapY);
        w.PatchArray(texOff + 8u, static_cast<uint32_t>(texFile.size() + 1u), static_cast<uint32_t>(strOff));
        w.PatchArray(0x50u, 1u, static_cast<uint32_t>(texOff));

        // texLookup = [0], texUnitLookup = [0]
        w.Align(4u);
        const size_t tlOff = w.Reserve(2u);
        w.PutAt<uint16_t>(tlOff, 0u);
        w.PatchArray(0x80u, 1u, static_cast<uint32_t>(tlOff));

        w.Align(4u);
        const size_t tuOff = w.Reserve(2u);
        w.PutAt<int16_t>(tuOff, 0);
        w.PatchArray(0x88u, 1u, static_cast<uint32_t>(tuOff));

        return w.buf;
    }

    std::vector<uint8_t> BuildQuadSkin(uint16_t shaderId) {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);

        // vertex map [0, 1, 2, 3]
        const size_t vOff = w.Reserve(4u * 2u);
        for (uint16_t i = 0u; i < 4u; ++i) w.PutAt<uint16_t>(vOff + i * 2u, i);
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));

        // 2 CCW triangles: (0, 1, 2), (0, 2, 3)
        const uint16_t idx[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t iOff     = w.AppendBytes(idx, sizeof(idx));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));

        // 1 submesh (48 B)
        w.Align(4u);
        const size_t smOff = w.Reserve(48u);
        w.PutAt<uint16_t>(smOff + 4u, 0u); // vertexStart
        w.PutAt<uint16_t>(smOff + 6u, 4u); // vertexCount
        w.PutAt<uint16_t>(smOff + 8u, 0u); // indexStart
        w.PutAt<uint16_t>(smOff + 10u, 6u); // indexCount
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(smOff));

        // 1 batch (24 B)
        w.Align(4u);
        const size_t bOff = w.Reserve(24u);
        w.PutAt<uint16_t>(bOff + 2u, shaderId);
        w.PutAt<uint16_t>(bOff + 4u, 0u);     // submeshIndex
        w.PutAt<uint16_t>(bOff + 8u, 0xFFFFu);// colorIndex
        w.PutAt<uint16_t>(bOff + 10u, 0u);    // materialIndex
        w.PutAt<uint16_t>(bOff + 14u, 1u);    // textureCount
        w.PutAt<uint16_t>(bOff + 16u, 0u);    // textureComboIndex
        w.PutAt<uint16_t>(bOff + 18u, 0u);    // texCoordComboIndex
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(bOff));

        return w.buf;
    }

    void TransitionImage(const VolkDeviceTable& vk,
                         VkCommandBuffer cmd,
                         VkImage img,
                         VkImageAspectFlags aspect,
                         VkImageLayout oldLayout,
                         VkImageLayout newLayout,
                         VkPipelineStageFlags2 srcStage,
                         VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage,
                         VkAccessFlags2 dstAccess) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask        = srcStage;
        b.srcAccessMask       = srcAccess;
        b.dstStageMask        = dstStage;
        b.dstAccessMask       = dstAccess;
        b.oldLayout           = oldLayout;
        b.newLayout           = newLayout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image               = img;
        b.subresourceRange    = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep  = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u;
        dep.pImageMemoryBarriers    = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Builds a simple WoW/D3D9 row-major orthographic projection mapping x in [-2, 2], y in [-2, 2], z in [0, 10] -> [-1,1]x[-1,1]x[0,1].
    void MakeOrthoD3dRowMajor(float halfW, float halfH, float zNear, float zFar, float out[16]) {
        std::memset(out, 0, 16 * sizeof(float));
        out[0]  = 1.0f / halfW;
        out[5]  = 1.0f / halfH;
        out[10] = 1.0f / (zFar - zNear);
        out[14] = -zNear / (zFar - zNear);
        out[15] = 1.0f;
    }

    void MakeTranslationScaleC44(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
        std::memset(out, 0, 16 * sizeof(float));
        out[0]  = sx;
        out[5]  = sy;
        out[10] = sz;
        out[12] = tx;
        out[13] = ty;
        out[14] = tz;
        out[15] = 1.0f;
    }

} // namespace

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "M2RendererChunkTest.inl"
#include "M2RendererOpaqueGpuTest.inl"
