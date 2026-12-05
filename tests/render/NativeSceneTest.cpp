// What the native passes of wxl.gxnative version 3 know of the scene, run by the engine's replay and read back through the
// test's own program (tests/render/native-scene/stest_show.hlsl: one exact 32-bit word per pixel).
//   - The world's linear depth and its Hi-Z on a real capture of the game (WXL_HOST_SCENE_CAPTURE, a
//     frame-000.gxcap of the game's Logs\captures; skipped without it): its frame block made from the capture's own STAT (the world's
//     view, projection and viewport at its first draw: 0..0.94), the linear depth against the CPU's from the raw depth
//     (< 0.1 %), every Hi-Z level against the min and max of the level before (exact), the frame block's words, and the
//     costs at 1920 x 1080.
//   - The frame before (kNativePassHistory) on three frames of a synthetic capture.
//   - Files (kNativeInputFile): KTX2 and DDS files written here, 2D and 3D, with their levels, read back texel by texel;
//     a missing and a refused file skip their pass and are said.
//   - Another extension's volume (kNativeInputSharedVolume): written by its owner, changed by a guest, read back.
// Every replay runs under the validation layer: one message fails it.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/NativePass.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/host/capture/Writer.hpp"
#include "wxl/vulkan/render/GxReplay.hpp"
#include "wxl/vulkan/render/native/NativeFiles.hpp"
#include "wxl/vulkan/render/native/NativeInterface.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {
    namespace cap = wxl::host::capture;
    namespace sh  = wxl::vulkan::render::shaders;
    namespace fs  = std::filesystem;

    constexpr const char* kShow = "wxl-host/stest_show";

    /// The word a pixel of stest_show holds (its bytes in red, green, blue, alpha; the pixel read back as BGRA8).
    uint32_t Word(uint32_t px) { return ((px >> 16) & 0xFFu) | (px & 0xFF00u) | ((px & 0xFFu) << 16) | (px & 0xFF000000u); }
    float    AsFloat(uint32_t w) {
        float f;
        std::memcpy(&f, &w, 4);
        return f;
    }
    uint32_t AsWord(float f) {
        uint32_t w;
        std::memcpy(&w, &f, 4);
        return w;
    }

    struct Input {
        uint32_t    kind, sampler;
        uint64_t    id;
        std::string string;
    };

    void WritePass(cap::Writer& out, const char* name, uint32_t flags, std::vector<uint32_t> params, std::vector<Input> inputs = {},
                   const int32_t (&rect)[4] = { 0, 0, 0, 0 }) {
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = flags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
        record.paramBytes = static_cast<uint32_t>(params.size() * 4);
        record.inputCount = static_cast<uint32_t>(inputs.size());
        std::memcpy(record.rect, rect, sizeof rect);
        cap::NativePassInput refs[cap::kNativePassMaxInputs]{};
        std::string_view     strings[cap::kNativePassMaxInputs];
        for (size_t i = 0; i < inputs.size(); ++i) {
            refs[i]    = { inputs[i].kind, inputs[i].sampler, inputs[i].id };
            strings[i] = inputs[i].string;
        }
        REQUIRE(cap::NativePassInvalid(record, refs) == nullptr);
        cap::WriteNativePass(out, record, refs, params.data(), name, strings);
    }

    Input File(const std::string& path, uint32_t sampler = cap::kNativeSamplerPointClamp) {
        return { cap::kNativeInputFile, sampler, cap::NativeStringInputId(static_cast<uint32_t>(path.size())), path };
    }

    /// A frame block of @p event from a view, a projection and a viewport.
    cap::NativeFrameRecord Frame(uint32_t event, const float* view, const float* proj, const float* viewport, double seconds) {
        cap::NativeFrameRecord f{};
        f.abi          = cap::kNativeFrameAbi;
        f.event        = event;
        f.clientFrame  = 1234;
        f.flags        = cap::kNativeFrameWorld;
        f.seconds      = seconds;
        f.deltaSeconds = 0.016f;
        std::memcpy(f.view, view, 64);
        std::memcpy(f.projection, proj, 64);
        std::memcpy(f.viewport, viewport, 24);
        cap::NativeEyeOf(f.view, f.camera);
        REQUIRE(cap::NativeFrameInvalid(f) == nullptr);
        return f;
    }

    bool WriteFile(const fs::path& path, const std::vector<uint8_t>& bytes) {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(f);
    }

    std::vector<uint8_t> ReadFile(const fs::path& path) {
        std::ifstream f(path, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    std::string Notes(const wxl::vulkan::render::GxReplayReport& rep) {
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        return notes;
    }

    bool NoGpu(const wxl::vulkan::render::GxReplayReport& rep) { return !rep.ok && rep.error.find("no GPU") != std::string::npos; }

    wxl::vulkan::render::GxReplayReport Replay(const fs::path& capture, uint32_t repeat = 0) {
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = capture.string();
        opt.outputPng        = (capture.parent_path() / (capture.stem().string() + "-vulkan.png")).string();
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.repeat           = repeat;
        opt.keepPixels       = true;
        opt.nativeExtensions = WXL_HOST_NATIVE_SCENE_TEST_ROOT;
        return wxl::vulkan::render::ReplayGxCapture(opt);
    }

    /// A synthetic frame of w x h: cleared to 0xFF336699 (depth 1), the left half's depth drawn at 0.5 (no colour), then
    /// @p passes.
    std::vector<uint8_t> Synthetic(uint32_t w, uint32_t h, const std::function<void(cap::Writer&)>& passes) {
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
        state.appMasterEnables = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8);
        state.primVertexMask   = 0x1u | 0x400u;
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };
        std::vector<uint8_t> lastState;
        w8.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        cap::RenderState rs[cap::kRenderStates]{};
        rs[13].words[0] = 1u;
        rs[15].words[0] = 1u;
        rs[16].words[0] = 0u;
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF336699u);
            w8.End(s);
        }
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }
        passes(w8);
        {
            cap::EndRecord er{};
            er.draws  = 1;
            er.clears = 1;
            size_t s = w8.Begin(cap::kChunkEnd);
            w8.PutRecord(er);
            w8.End(s);
        }
        return w8.Bytes();
    }

    // A view and a projection as the game's (projA -0.2001, projB 1.000286), the depth range 0..0.94.
    const float kView[16] = { 0, 0, 1, 0, -1, 0, 0, 0, 0, 1, 0, 0, 100, -50, 25, 1 };
    const float kProj[16] = { 1.104f, 0, 0, 0, 0, 1.9626f, 0, 0, 0, 0, 1.000286f, 1, 0, 0, -0.2001f, 0 };
    const float kWorldViewport[6] = { 0, 1, 0, 1, 0, 0.94f };

    /// The linear depth the engine's program makes from a raw depth (NativeScene.hlsl), the reference in double.
    double LinearOf(double raw, double zMin, double zMax, double projA, double projB) {
        if (raw >= zMax) return RENDER_NATIVE_SKY_DEPTH;
        return projA / ((raw - zMin) / (zMax - zMin) - projB);
    }
}

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "NativeSceneDepthTest.inl"
#include "NativeSceneInputTest.inl"
