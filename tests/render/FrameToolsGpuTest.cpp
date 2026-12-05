// Unit & GPU validation tests for wxl-vulkan-render-frame tools:
//   1. CPU statistical verification of deterministic 64x64x64 Spatio-Temporal Blue Noise
//   2. GPU upload & bindless registration of 64x64x64 R8_UNORM BlueNoise 2D array
//   3. Half-Res Depth Downsample (min/max/avg/checker) + 2x2 Joint Bilateral Upsample
//      (depth + normal + 8-bit stencil edge preservation, including stencil-only isolation check)
//   4. SceneColorPyramid 13-tap Jimenez downsample mip 0..3 readback + mid-session resize
// All GPU tests execute under the Vulkan 1.3 validation layer and assert 0 errors and 0 warnings.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/vulkan/render/Probe.hpp"
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/frame/FrameTools.hpp"
#include "wxl/vulkan/render/frame/RenderTargets.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

using namespace wxl::vulkan::render;
using namespace wxl::vulkan::render::frame;

namespace {

    struct LogCounters {
        uint32_t errors = 0;
        uint32_t warnings = 0;
    };

    void PrintLog(void* user, LogLevel level, std::string_view line) {
        auto* counters = static_cast<LogCounters*>(user);
        counters->errors += (level == LogLevel::Error) ? 1u : 0u;
        counters->warnings += (level == LogLevel::Warning) ? 1u : 0u;
        const char* prefix = level == LogLevel::Error ? "error: " : level == LogLevel::Warning ? "warning: " : "";
        std::printf("%s%.*s\n", prefix, static_cast<int>(line.size()), line.data());
        std::fflush(stdout);
    }

    // IEEE 754 binary16 (half-float) to binary32 (float) decoder for RGBA16F CPU readback checks.
    float HalfToFloat(uint16_t h) {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
        const uint32_t exp = (h >> 10u) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0u;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign;
            } else {
                uint32_t m = mant;
                int32_t e = -14;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1u;
                    --e;
                }
                m &= 0x03FFu;
                bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
            }
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13u);
        } else {
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

    struct RgbaF32 {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float a = 0.0f;
    };

    RgbaF32 SampleHalf4(const void* mapped, uint32_t width, uint32_t x, uint32_t y) {
        const auto* words = static_cast<const uint16_t*>(mapped);
        const size_t base = (static_cast<size_t>(y) * width + x) * 4u;
        return {
            HalfToFloat(words[base + 0u]),
            HalfToFloat(words[base + 1u]),
            HalfToFloat(words[base + 2u]),
            HalfToFloat(words[base + 3u]),
        };
    }

    RgbaF32 SampleFloat4(const void* mapped, uint32_t width, uint32_t x, uint32_t y) {
        const auto* floats = static_cast<const float*>(mapped);
        const size_t base = (static_cast<size_t>(y) * width + x) * 4u;
        return { floats[base + 0u], floats[base + 1u], floats[base + 2u], floats[base + 3u] };
    }

} // namespace

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases. The *Check.inl files hold no case: they define the GPU case's sections, so they come before it.
#include "FrameToolsBlueNoiseTest.inl"
#include "FrameToolsHalfResDepthCheck.inl"
#include "FrameToolsPyramidCheck.inl"
#include "FrameToolsGpuPassTest.inl"
