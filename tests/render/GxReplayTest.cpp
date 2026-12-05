// End-to-end GPU test of the Vulkan replay (.gxcap -> ReplayGxCapture -> PNG + parity < 0.5%).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "../SharedImageProbe.hpp"
#include "Dx9Assembler.hpp"
#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/NativeM2.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/host/protocol/GxSession.hpp"
#include "wxl/vulkan/render/GxSession.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "wxl/vulkan/render/legacy/Dx9Program.hpp"
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"

#include <tuple>

#include <cstdio>
#include <cstring>
#include <d3d11_1.h>
#include <dxgi1_2.h>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cap = wxl::host::capture;

namespace {
    void SetRow(cap::RegisterFile& file, uint32_t row, float x, float y, float z, float w) {
        file.rows[row][0] = x;
        file.rows[row][1] = y;
        file.rows[row][2] = z;
        file.rows[row][3] = w;
        file.known[row] = 1;
    }
} // namespace

// The native passes' runner on a known image, against figures worked out by hand: the scene 0xFF336699
// (51, 102, 153), the depth cleared to 1 and written to 0.5 on the left half by a draw that writes no colour.
//   identity (tint 0.6, 1, 0.25, 1): (51 x 0.6, 102, 153 x 0.25) = (30.6, 102, 38.25) -> (31, 102, 38) everywhere;
//   depth_tint (colour 1, 0, 0, 1; density 0.5): fog = 1 - exp(-0.5 / (1 - depth)): 1 - e^-1 = 0.63212 on the left,
//   (51 x 0.36788 + 255 x 0.63212, 102 x 0.36788, 153 x 0.36788) = (179.95, 37.52, 56.29) -> (180, 38, 56);
//   1 on the right (depth 1: nothing drawn), (255, 0, 0);
//   identity blended (tint 5, 0, 0, 0.6): the program's (1, 0, 0) (0.2 x 5, clamped) at alpha 0.6 over the scene,
//   (0.6 + 0.2 x 0.4, 0.4 x 0.4, 0.6 x 0.4) x 255 = (173.4, 40.8, 61.2) -> (173, 41, 61), the target's alpha kept.
// Each replay compares its image with the SHOT those figures make (at most 1 apart on a channel) and fails on any
// message of the validation layer.
namespace {
    struct NativeCase {
        const char*        program;
        uint32_t           flags;
        std::vector<float> params;
        bool               depthDraw;
        uint32_t           left, right;  // expected 0xAARRGGBB
        /// The passes written in place of the one above, and the expected pixel at (x, y).
        std::function<void(cap::Writer&)>             passes = {};
        std::function<uint32_t(uint32_t, uint32_t)> expected = {};
    };

    std::vector<uint8_t> NativeCapture(uint32_t w, uint32_t h, const NativeCase& c) {
        cap::Writer     w8;
        cap::FileHeader hdr{};
        hdr.magic         = cap::kMagic;
        hdr.version       = cap::kVersion;
        hdr.headerSize    = sizeof(hdr);
        hdr.api           = 1;
        hdr.width         = w;
        hdr.height        = h;
        hdr.engineFrame   = 1;
        hdr.sessionFrames = 1;
        hdr.mirror        = 1;
        w8.PutRecord(hdr);

        struct Vertex {
            float    x, y, z;
            uint32_t color;
        };
        // The left half, x from -1 to 0, at depth 0.5: two triangles.
        const Vertex verts[6] = {
            { -1.0f, -1.0f, 0.5f, 0xFFFFFFFFu }, { 0.0f, -1.0f, 0.5f, 0xFFFFFFFFu }, { 0.0f, 1.0f, 0.5f, 0xFFFFFFFFu },
            { -1.0f, -1.0f, 0.5f, 0xFFFFFFFFu }, { 0.0f, 1.0f, 0.5f, 0xFFFFFFFFu },  { -1.0f, 1.0f, 0.5f, 0xFFFFFFFFu },
        };
        const uint64_t poolId = 0x1000ull, bufId = 0x2000ull;
        {
            cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkPool);
            w8.PutRecord(p);
            w8.End(s);
        }
        {
            cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
            size_t s = w8.Begin(cap::kChunkData);
            w8.PutRecord(d);
            w8.Put(verts, sizeof(verts));
            w8.End(s);
        }
        {
            cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 6, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkBuffer);
            w8.PutRecord(b);
            w8.End(s);
        }
        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(h);
        state.window[3] = static_cast<float>(w);
        auto setIdent = [](cap::Matrix& m) {
            std::memset(&m, 0, sizeof(m));
            m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        };
        setIdent(state.projection);
        setIdent(state.projNative);
        setIdent(state.xforms[8]);
        setIdent(state.xforms[9]);
        setIdent(state.xforms[10]);
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);  // depth test, depth write, colour write, fill
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u;  // depth test, LESS_OR_EQUAL (14 = 0)
        rs[15].words[0] = 1u;  // depth write
        rs[16].words[0] = 0u;  // no colour written: the draw writes the depth only
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF336699u);
            w8.End(s);
        }
        if (c.depthDraw) {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }
        if (c.passes) {
            c.passes(w8);
        } else {
            cap::NativePassRecord record{};
            record.abi        = cap::kNativePassAbi;
            record.flags      = c.flags;
            record.nameBytes  = static_cast<uint32_t>(std::strlen(c.program));
            record.paramBytes = static_cast<uint32_t>(c.params.size() * sizeof(float));
            cap::WriteNativePass(w8, record, nullptr, c.params.data(), c.program);
        }
        {
            std::vector<uint32_t> shot(static_cast<size_t>(w) * h);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    shot[static_cast<size_t>(y) * w + x] = c.expected ? c.expected(x, y) : x < w / 2 ? c.left : c.right;
            size_t s = w8.Begin(cap::kChunkShot);
            w8.Put32(w);
            w8.Put32(h);
            w8.Put(shot.data(), shot.size() * 4);
            w8.End(s);
        }
        {
            cap::EndRecord er{};
            er.draws  = c.depthDraw ? 1 : 0;
            er.clears = 1;
            size_t s = w8.Begin(cap::kChunkEnd);
            w8.PutRecord(er);
            w8.End(s);
        }
        return w8.Bytes();
    }
}

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "GxReplayCaptureTest.inl"
#include "GxReplayFixedFunctionTest.inl"
#include "GxReplayLegacyProgramTest.inl"
#include "GxReplayLiveSessionTest.inl"
#include "GxReplayPartitionTest.inl"
#include "GxReplayPassTest.inl"
#include "GxReplaySceneTest.inl"
#include "GxReplayShaderConstantTest.inl"
#include "NativeM2ChunkTest.inl"
