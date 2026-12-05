// Vulkan 1.3 GPU & protocol tests for per-instance submesh visibility masks, live sequence cross-fade,
// and async external .skel (SKID/SKPD) + .anim streaming in M2AssetCache and M2Renderer.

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

    struct SyncLogCounters {
        uint32_t errors   = 0u;
        uint32_t warnings = 0u;
    };

    void SyncLogPrint(void* user, LogLevel level, std::string_view line) {
        auto* c = static_cast<SyncLogCounters*>(user);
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
        template <typename T>
        size_t Append(const T& v) {
            const size_t at = Reserve(sizeof(T));
            PutAt(at, v);
            return at;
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
        void AppendChunk(uint32_t tag, std::span<const uint8_t> payload) {
            Append<uint32_t>(tag);
            Append<uint32_t>(static_cast<uint32_t>(payload.size()));
            AppendBytes(payload.data(), payload.size());
        }
    };

    std::vector<uint8_t> MakeSolidBlp2(uint8_t r, uint8_t g, uint8_t b) {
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
            blp.buf[off + i * 4u + 3u] = 255u;
        }
        blp.PutAt<uint32_t>(0x14u, static_cast<uint32_t>(off));
        blp.PutAt<uint32_t>(0x54u, 8u * 8u * 4u);
        return blp.buf;
    }

    std::vector<uint8_t> BuildSingleQuadSkin() {
        BinWriter w;
        w.Reserve(0x30u);
        w.PutAt<uint32_t>(0x00u, kTagSKIN);
        const uint16_t vLut[4] = { 0u, 1u, 2u, 3u };
        const uint16_t tris[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
        const size_t   vOff = w.AppendBytes(vLut, sizeof(vLut));
        w.PatchArray(0x04u, 4u, static_cast<uint32_t>(vOff));
        const size_t iOff = w.AppendBytes(tris, sizeof(tris));
        w.PatchArray(0x0Cu, 6u, static_cast<uint32_t>(iOff));
        const size_t bOff = w.Reserve(4u * 4u);
        w.PatchArray(0x14u, 4u, static_cast<uint32_t>(bOff));
        w.Align(4u);
        const size_t smOff = w.Reserve(0x30u);
        w.PutAt<uint16_t>(smOff + 0x06u, 4u);
        w.PutAt<uint16_t>(smOff + 0x0Au, 6u);
        w.PatchArray(0x1Cu, 1u, static_cast<uint32_t>(smOff));
        const size_t btOff = w.Reserve(0x18u);
        w.PutAt<uint16_t>(btOff + 0x08u, 0xFFFFu);
        w.PutAt<uint16_t>(btOff + 0x0Eu, 1u);
        w.PatchArray(0x24u, 1u, static_cast<uint32_t>(btOff));
        return w.buf;
    }

    void BarrierImg(const VolkDeviceTable& vk,
                    VkCommandBuffer cmd,
                    VkImage img,
                    VkImageAspectFlags aspect,
                    VkImageLayout oldL,
                    VkImageLayout newL,
                    VkPipelineStageFlags2 srcS,
                    VkAccessFlags2 srcA,
                    VkPipelineStageFlags2 dstS,
                    VkAccessFlags2 dstA) {
        VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = srcS; b.srcAccessMask = srcA; b.dstStageMask = dstS; b.dstAccessMask = dstA;
        b.oldLayout = oldL; b.newLayout = newL; b.image = img;
        b.subresourceRange = { aspect, 0u, 1u, 0u, 1u };
        VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u; dep.pImageMemoryBarriers = &b;
        vk.vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "M2StateSyncChunkTest.inl"
#include "M2StateSyncCrossFadeGpuTest.inl"
#include "M2StateSyncSteadyRateGpuTest.inl"
