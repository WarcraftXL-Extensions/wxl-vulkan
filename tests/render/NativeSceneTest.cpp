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

// --- The linear depth and its Hi-Z on the game's own frame ---------------------------------------------------------------

namespace {
    /// The first world draw's state (viewport depth 0..0.94 on the back buffer) and where the END chunk is.
    struct WorldOf final : cap::StreamSink {
        cap::DeviceState last{}, world{};
        bool             found = false;
        bool OnState(const cap::DeviceState& s) override {
            last = s;
            return true;
        }
        bool OnDraw(const cap::DrawRecord&) override {
            if (!found && last.viewport[5] > 0.9f && last.viewport[5] < 0.95f && last.targetTexture[0] == 0) {
                world = last;
                found = true;
            }
            return true;
        }
    };

    size_t EndOffset(const std::vector<uint8_t>& bytes) {
        cap::FileHeader h{};
        std::memcpy(&h, bytes.data(), sizeof h);
        size_t at = h.headerSize;
        while (at + 8 <= bytes.size()) {
            cap::ChunkHeader c{};
            std::memcpy(&c, bytes.data() + at, sizeof c);
            if (c.id == cap::kChunkEnd) return at;
            at += 8 + ((static_cast<size_t>(c.size) + 3) & ~size_t(3));
        }
        return 0;
    }

    fs::path GameCapture() {
        const char* env = std::getenv("WXL_HOST_SCENE_CAPTURE");
        return env ? fs::path(env) : fs::path();
    }
}

TEST_CASE("the world's linear depth and its Hi-Z on a real capture, against the CPU's from the raw depth and its STAT")
{
    const fs::path source = GameCapture();
    if (!fs::exists(source)) {
        MESSAGE("no capture of the game at ", source.string(), " (WXL_HOST_SCENE_CAPTURE): skipped");
        return;
    }
    const std::vector<uint8_t> bytes = ReadFile(source);
    WorldOf world;
    std::string error;
    REQUIRE_MESSAGE(cap::ReadStream(bytes.data(), bytes.size(), world, &error), error);
    REQUIRE(world.found);
    const size_t end = EndOffset(bytes);
    REQUIRE(end > 0);
    cap::FileHeader header{};
    std::memcpy(&header, bytes.data(), sizeof header);
    const uint32_t W = header.width, H = header.height;

    const cap::DeviceState& s = world.world;
    const cap::NativeFrameRecord begin = Frame(cap::kNativeFrameWorldBegin, s.xforms[10].m, s.projNative.m, s.viewport, 4321.0625);
    const double zMin = s.viewport[4], zMax = s.viewport[5], projA = s.projNative.m[14], projB = s.projNative.m[10];
    MESSAGE("the world of ", source.string(), " (", W, "x", H, "): viewport z ", zMin, "..", zMax, ", projA ", projA, " projB ", projB);

    const fs::path dir = fs::temp_directory_path() / "wxl_host_native_scene";
    std::error_code ec;
    fs::create_directories(dir, ec);
    auto run = [&](const char* name, uint32_t flags, std::vector<uint32_t> params, uint32_t repeat = 0, bool withEnd = false) {
        cap::Writer extra;
        cap::WriteNativeFrame(extra, begin);
        if (withEnd) {
            cap::NativeFrameRecord e = begin;
            e.event                  = cap::kNativeFrameWorldEnd;
            cap::WriteNativeFrame(extra, e);
        }
        WritePass(extra, kShow, flags, std::move(params));
        std::vector<uint8_t> copy(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(end));
        copy.insert(copy.end(), extra.Bytes().begin(), extra.Bytes().end());
        copy.insert(copy.end(), bytes.begin() + static_cast<std::ptrdiff_t>(end), bytes.end());
        const fs::path path = dir / (std::string(name) + ".gxcap");
        REQUIRE(WriteFile(path, copy));
        return Replay(path, repeat);
    };

    const auto linear = run("linear", cap::kNativePassLinearDepth, { 0, 0, 0, 0 });
    if (NoGpu(linear)) {
        MESSAGE("no Vulkan 1.3 GPU");
        return;
    }
    INFO(linear.error, Notes(linear));
    REQUIRE(linear.ok);
    CHECK(linear.validationMessages == 0);
    REQUIRE(linear.pixels.size() == static_cast<size_t>(W) * H);
    const auto raw = run("raw", cap::kNativePassReadsDepth, { 1, 0, 0, 0 });
    REQUIRE(raw.ok);
    REQUIRE(raw.pixels.size() == linear.pixels.size());

    // The linear depth against the CPU's, pixel by pixel.
    size_t   worldPixels = 0, skyPixels = 0, wrong = 0;
    double   worst = 0, worstAt = 0;
    std::vector<float> gpu(linear.pixels.size());
    for (size_t i = 0; i < linear.pixels.size(); ++i) {
        const double d    = AsFloat(Word(raw.pixels[i]));
        const double want = LinearOf(d, zMin, zMax, projA, projB);
        const float  got  = AsFloat(Word(linear.pixels[i]));
        gpu[i]            = got;
        if (want >= RENDER_NATIVE_SKY_DEPTH) {
            ++skyPixels;
            wrong += got != RENDER_NATIVE_SKY_DEPTH;
            continue;
        }
        ++worldPixels;
        const double rel = std::abs(got - want) / want;
        if (rel > worst) worst = rel, worstAt = want;
        wrong += rel >= 1e-3;
    }
    MESSAGE("linear depth: ", worldPixels, " world pixels, ", skyPixels, " sky; largest relative gap ", worst, " (at ", worstAt, " yd)");
    CHECK(worldPixels > linear.pixels.size() / 4);
    CHECK(wrong == 0);
    CHECK(worst < 1e-3);

    // Every Hi-Z level against the min and max of the one before (from the GPU's linear depth), exactly.
    const auto mins = run("hizmin", cap::kNativePassLinearDepth, { 2, 0, 0, 0 });
    const auto maxs = run("hizmax", cap::kNativePassLinearDepth, { 3, 0, 0, 0 });
    REQUIRE(mins.ok);
    REQUIRE(maxs.ok);
    std::vector<float> lo = gpu, hi = gpu;
    // The levels as the engine makes them: level 0 half the window rounded up, then Vulkan's mips (halved, rounded down),
    // the last texel of a row or column taking the rest of an odd level before.
    const uint32_t w0 = (W + 1) / 2, h0 = (H + 1) / 2;
    uint32_t       levelCount = 1;
    while (((std::max)(w0, h0) >> levelCount) > 0) ++levelCount;
    uint32_t sw = W, shh = H, x0 = 0, levels = 0, hizWrong = 0;
    for (uint32_t l = 0; l < levelCount; ++l) {
        const uint32_t w = l ? (std::max)(sw >> 1, 1u) : w0, h = l ? (std::max)(shh >> 1, 1u) : h0;
        std::vector<float> nlo(static_cast<size_t>(w) * h), nhi(nlo.size());
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                float          a = 3.0e38f, b = -3.0e38f;
                const uint32_t xe = x == w - 1 ? sw - 1 : (std::min)(2 * x + 1, sw - 1);
                const uint32_t ye = y == h - 1 ? shh - 1 : (std::min)(2 * y + 1, shh - 1);
                for (uint32_t sy = 2 * y; sy <= ye; ++sy)
                    for (uint32_t sx = 2 * x; sx <= xe; ++sx) {
                        a = (std::min)(a, lo[static_cast<size_t>(sy) * sw + sx]);
                        b = (std::max)(b, hi[static_cast<size_t>(sy) * sw + sx]);
                    }
                nlo[static_cast<size_t>(y) * w + x] = a;
                nhi[static_cast<size_t>(y) * w + x] = b;
                const size_t at = static_cast<size_t>(y) * W + x0 + x;
                hizWrong += AsWord(a) != Word(mins.pixels[at]) || AsWord(b) != Word(maxs.pixels[at]);
            }
        lo  = std::move(nlo);
        hi  = std::move(nhi);
        x0 += w;
        sw  = w;
        shh = h;
        ++levels;
    }
    // The whole level 0's min and max: the last level's texel.
    CHECK(lo.size() == 1);
    MESSAGE("Hi-Z: ", levels, " levels checked, ", hizWrong, " texels apart");
    CHECK(hizWrong == 0);

    // The frame block's words (stest_show mode 5).
    const auto block = run("block", cap::kNativePassLinearDepth, { 5, 0, 0, 0 });
    REQUIRE(block.ok);
    std::vector<uint32_t> words(RENDER_NATIVE_FRAME_ROWS * 4);
    for (size_t i = 0; i < words.size(); ++i) words[i] = Word(block.pixels[i]);
    sh::NativeFrame f;
    std::memcpy(&f, words.data(), sizeof f);
    for (int r = 0; r < 4; ++r) {
        CHECK(f.view[r].x == s.xforms[10].m[r * 4 + 0]);
        CHECK(f.view[r].w == s.xforms[10].m[r * 4 + 3]);
        CHECK(f.projection[r].z == s.projNative.m[r * 4 + 2]);
    }
    CHECK(f.depthRange.x == s.viewport[4]);
    CHECK(f.depthRange.y == s.viewport[5]);
    CHECK(f.depthRange.z == s.projNative.m[14]);
    CHECK(f.depthRange.w == s.projNative.m[10]);
    CHECK(f.viewport.x == 0.0f);
    CHECK(f.viewport.y == 0.0f);
    CHECK(f.viewport.z == static_cast<float>(W));
    CHECK(f.viewport.w == static_cast<float>(H));
    CHECK(f.window.x == static_cast<float>(W));
    CHECK(f.window.y == static_cast<float>(H));
    CHECK((f.state.x & (RENDER_NATIVE_FRAME_WORLD | RENDER_NATIVE_FRAME_LINEAR_DEPTH)) == (RENDER_NATIVE_FRAME_WORLD | RENDER_NATIVE_FRAME_LINEAR_DEPTH));
    CHECK((f.state.x & RENDER_NATIVE_FRAME_PREV_WORLD) == 0);
    CHECK(f.state.y == 1);
    double seconds = 0;
    const uint64_t bits = static_cast<uint64_t>(f.clock.x) | (static_cast<uint64_t>(f.clock.y) << 32);
    std::memcpy(&seconds, &bits, 8);
    CHECK(seconds == 4321.0625);
    CHECK(f.clock.w == 1234);
    CHECK(f.camera.x == doctest::Approx(begin.camera[0]));
    CHECK(f.camera.w == doctest::Approx(-projA / projB));
    CHECK(f.hiz.x == levels);
    CHECK(f.hiz.y == (W + 1) / 2);
    // The inverse takes a pixel of the world back to where the projection puts it.
    {
        size_t at = 0;
        for (size_t i = 0; i < gpu.size(); i += 997)
            if (gpu[i] < 100.0f) {
                at = i;
                break;
            }
        const float  d  = AsFloat(Word(raw.pixels[at]));
        const double px = static_cast<double>(at % W) + 0.5, py = static_cast<double>(at / W) + 0.5;
        const double ndc[4] = { 2 * px / W - 1, 1 - 2 * py / H, (d - zMin) / (zMax - zMin), 1 };
        double world4[4] = {}, clip[4] = {};
        const sh::float4* inv = f.inverseViewProjection;
        const sh::float4* vp  = f.viewProjection;
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) world4[j] += ndc[k] * (&inv[k].x)[j];
        for (int j = 0; j < 4; ++j) world4[j] /= world4[3];
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) clip[j] += world4[k] * (&vp[k].x)[j];
        CHECK(clip[0] / clip[3] == doctest::Approx(ndc[0]).epsilon(1e-3));
        CHECK(clip[1] / clip[3] == doctest::Approx(ndc[1]).epsilon(1e-3));
        CHECK(clip[3] == doctest::Approx(gpu[at]).epsilon(1e-3));  // w = the view depth
    }

    // The costs at the capture's size: the linear depth and its Hi-Z, the history (30 steady frames each).
    const auto cost = run("cost", cap::kNativePassLinearDepth | cap::kNativePassHistory, { 0, 0, 0, 0 }, 30, true);
    REQUIRE(cost.ok);
    CHECK(cost.validationMessages == 0);
    for (const std::string& note : cost.nativePassNotes)
        if (note.find("GPU") != std::string::npos || note.find("timed") != std::string::npos) MESSAGE(note);
    fs::remove_all(dir, ec);
}

// --- The frame before ---------------------------------------------------------------------------------------------------

TEST_CASE("the frame before's linear depth and colour, taken at the world's end once a pass asks")
{
    constexpr uint32_t kW = 64, kH = 64;
    const fs::path dir = fs::temp_directory_path() / "wxl_host_native_scene_history";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::vector<uint8_t> bytes = Synthetic(kW, kH, [](cap::Writer& out) {
        cap::WriteNativeFrame(out, Frame(cap::kNativeFrameWorldBegin, kView, kProj, kWorldViewport, 10.0));
        cap::WriteNativeFrame(out, Frame(cap::kNativeFrameWorldEnd, kView, kProj, kWorldViewport, 10.0));
        WritePass(out, kShow, cap::kNativePassHistory, { 6, 0, 0, 0 });
    });
    REQUIRE(WriteFile(dir / "history.gxcap", bytes));
    // Three frames: the first asks, the second takes, the third reads the second's.
    const auto rep = Replay(dir / "history.gxcap", 2);
    if (NoGpu(rep)) return;
    INFO(rep.error, Notes(rep));
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    REQUIRE(rep.pixels.size() == kW * kH);
    const double a = static_cast<double>(kProj[14]) * 0.94, c = 0.0 + static_cast<double>(kProj[10]) * 0.94;
    const float  nearHalf = static_cast<float>(a / (0.5 - c));
    uint32_t     wrong = 0;
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t w = Word(rep.pixels[y * kW + x]);
            if (x < kW / 2) wrong += std::abs(AsFloat(w) - nearHalf) > nearHalf * 1e-5f;  // the left half's depth 0.5
            else wrong += w != 0xFF336699u;                                                    // the clear colour
        }
    MESSAGE("history: ", wrong, " pixels apart (linear depth ", nearHalf, " yd on the left, the clear colour on the right)", Notes(rep));
    CHECK(wrong == 0);
    CHECK(Notes(rep).find("asks for the frame before") != std::string::npos);
    fs::remove_all(dir, ec);
}

// --- Files --------------------------------------------------------------------------------------------------------------

namespace {
    uint16_t Half(float v) {
        // Exact for the test's values (integers and halves below 2048).
        uint32_t f;
        std::memcpy(&f, &v, 4);
        const uint32_t sign = (f >> 16) & 0x8000u;
        const int32_t  e    = static_cast<int32_t>((f >> 23) & 0xFF) - 127 + 15;
        if ((f & 0x7FFFFFFFu) == 0) return static_cast<uint16_t>(sign);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | ((f >> 13) & 0x3FFu));
    }

    struct Image {
        uint32_t format, w, h, d, levels;
        std::function<std::vector<uint8_t>(uint32_t level, uint32_t lw, uint32_t lh, uint32_t ld)> texels;
    };

    void Put32(std::vector<uint8_t>& b, uint32_t v) { b.insert(b.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 4); }
    void Put64(std::vector<uint8_t>& b, uint64_t v) { b.insert(b.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8); }

    std::vector<uint8_t> Ktx2(const Image& im, uint32_t typeSize, uint32_t levelCount) {
        std::vector<uint8_t> b = { 0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n' };
        Put32(b, im.format);
        Put32(b, typeSize);
        Put32(b, im.w);
        Put32(b, im.h);
        Put32(b, im.d > 1 ? im.d : 0);
        Put32(b, 0);
        Put32(b, 1);
        Put32(b, levelCount);
        Put32(b, 0);
        const uint32_t dfdAt = 80 + 24 * im.levels, dfdBytes = 44;
        Put32(b, dfdAt);
        Put32(b, dfdBytes);
        Put32(b, 0);
        Put32(b, 0);
        Put64(b, 0);
        Put64(b, 0);
        std::vector<std::vector<uint8_t>> data;
        for (uint32_t l = 0; l < im.levels; ++l)
            data.push_back(im.texels(l, (std::max)(im.w >> l, 1u), (std::max)(im.h >> l, 1u), (std::max)(im.d >> l, 1u)));
        uint64_t at = dfdAt + dfdBytes;
        // The smallest level last in the file, as the specification lays them (the index says where).
        std::vector<uint64_t> offsets(im.levels);
        for (int l = static_cast<int>(im.levels) - 1; l >= 0; --l) {
            at = (at + 15) & ~15ull;
            offsets[l] = at;
            at += data[l].size();
        }
        for (uint32_t l = 0; l < im.levels; ++l) {
            Put64(b, offsets[l]);
            Put64(b, data[l].size());
            Put64(b, data[l].size());
        }
        Put32(b, dfdBytes);  // a data format descriptor's total size, then zeros (read past)
        b.resize(dfdAt + dfdBytes, 0);
        b.resize(at, 0);
        for (uint32_t l = 0; l < im.levels; ++l) std::memcpy(b.data() + offsets[l], data[l].data(), data[l].size());
        return b;
    }

    std::vector<uint8_t> Dds(const Image& im, uint32_t dxgi, uint32_t fourCc) {
        std::vector<uint8_t> b = { 'D', 'D', 'S', ' ' };
        b.resize(128, 0);
        auto at = [&](size_t o, uint32_t v) { std::memcpy(b.data() + o, &v, 4); };
        at(4, 124);
        at(8, 0x1007u | 0x20000u | (im.d > 1 ? 0x800000u : 0u));
        at(12, im.h);
        at(16, im.w);
        at(24, im.d);
        at(28, im.levels);
        at(76, 32);
        at(80, 0x4u);
        at(84, dxgi ? 0x30315844u : fourCc);  // "DX10"
        at(108, 0x1000u);
        at(112, im.d > 1 ? 0x200000u : 0u);
        if (dxgi) {
            Put32(b, dxgi);
            Put32(b, im.d > 1 ? 4 : 3);
            Put32(b, 0);
            Put32(b, 1);
            Put32(b, 0);
        }
        for (uint32_t l = 0; l < im.levels; ++l) {
            const auto t = im.texels(l, (std::max)(im.w >> l, 1u), (std::max)(im.h >> l, 1u), (std::max)(im.d >> l, 1u));
            b.insert(b.end(), t.begin(), t.end());
        }
        return b;
    }
}

TEST_CASE("files read by the engine (KTX2 and DDS, 2D and 3D, their levels), texel by texel; a missing or refused file skips its pass")
{
    constexpr uint32_t kW = 64, kH = 64;
    const fs::path data = fs::path(WXL_HOST_NATIVE_SCENE_TEST_ROOT) / "wxl-host" / "data" / "test";
    const fs::path dir  = fs::temp_directory_path() / "wxl_host_native_scene_files";
    std::error_code ec;
    fs::create_directories(dir, ec);

    // RGBA8 16 x 8, 3 levels: texel (x, y) of level l = (16 x + l, 16 y + l, 50 l, 255 - x).
    const Image rgba8{ wxl::vulkan::render::native::kFileRgba8, 16, 8, 1, 3, [](uint32_t l, uint32_t w, uint32_t h, uint32_t) {
                          std::vector<uint8_t> t;
                          for (uint32_t y = 0; y < h; ++y)
                              for (uint32_t x = 0; x < w; ++x)
                                  t.insert(t.end(), { static_cast<uint8_t>(16 * x + l), static_cast<uint8_t>(16 * y + l), static_cast<uint8_t>(50 * l),
                                                      static_cast<uint8_t>(255 - x) });
                          return t;
                      } };
    // R16F 3D 8 x 4 x 4, 2 levels: x + 10 y + 100 z + 1000 l.
    const Image r16f3d{ wxl::vulkan::render::native::kFileR16f, 8, 4, 4, 2, [](uint32_t l, uint32_t w, uint32_t h, uint32_t d) {
                           std::vector<uint8_t> t;
                           for (uint32_t z = 0; z < d; ++z)
                               for (uint32_t y = 0; y < h; ++y)
                                   for (uint32_t x = 0; x < w; ++x) {
                                       const uint16_t v = Half(static_cast<float>(x + 10 * y + 100 * z + 1000 * l));
                                       t.insert(t.end(), { static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8) });
                                   }
                           return t;
                       } };
    // R32F 8 x 8 (DDS, DX10): x * 0.5 + y * 100.25.
    const Image r32f{ wxl::vulkan::render::native::kFileR32f, 8, 8, 1, 1, [](uint32_t, uint32_t w, uint32_t h, uint32_t) {
                         std::vector<uint8_t> t;
                         for (uint32_t y = 0; y < h; ++y)
                             for (uint32_t x = 0; x < w; ++x) {
                                 const float v = x * 0.5f + y * 100.25f;
                                 t.insert(t.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 4);
                             }
                         return t;
                     } };
    // RG16F 4 x 4, 2 levels (DDS, FourCC 112): (x + l, y + 0.5).
    const Image rg16f{ wxl::vulkan::render::native::kFileRg16f, 4, 4, 1, 2, [](uint32_t l, uint32_t w, uint32_t h, uint32_t) {
                          std::vector<uint8_t> t;
                          for (uint32_t y = 0; y < h; ++y)
                              for (uint32_t x = 0; x < w; ++x) {
                                  const uint16_t a = Half(static_cast<float>(x + l)), b = Half(y + 0.5f);
                                  t.insert(t.end(), { static_cast<uint8_t>(a), static_cast<uint8_t>(a >> 8), static_cast<uint8_t>(b), static_cast<uint8_t>(b >> 8) });
                              }
                          return t;
                      } };
    REQUIRE(WriteFile(data / "rgba8.ktx2", Ktx2(rgba8, 1, 3)));
    REQUIRE(WriteFile(data / "r16f3d.ktx2", Ktx2(r16f3d, 2, 2)));
    REQUIRE(WriteFile(data / "r32f.dds", Dds(r32f, 41, 0)));
    REQUIRE(WriteFile(data / "rg16f.dds", Dds(rg16f, 0, 112)));
    REQUIRE(WriteFile(data / "bad.ktx2", Ktx2(rgba8, 1, 0)));  // levelCount 0: refused
    fs::remove(data / "missing.ktx2", ec);

    // The parser alone first.
    for (const char* name : { "rgba8.ktx2", "r16f3d.ktx2", "r32f.dds", "rg16f.dds" }) {
        wxl::vulkan::render::native::FileImage im;
        std::string why;
        const auto bytes = ReadFile(data / name);
        CHECK_MESSAGE(wxl::vulkan::render::native::ParseImageFile(bytes, im, why), name, ": ", why);
    }

    struct Tile {
        Image       image;
        const char* path;
        uint32_t    level, slice, channel;
    };
    // Expected float of texel (x, y) of a tile.
    auto expect = [](const Tile& t, uint32_t x, uint32_t y, bool& inside) -> float {
        const uint32_t w = (std::max)(t.image.w >> t.level, 1u), h = (std::max)(t.image.h >> t.level, 1u);
        inside = x < w && y < h;
        if (!inside) return 0.0f;
        const auto texels = t.image.texels(t.level, w, h, (std::max)(t.image.d >> t.level, 1u));
        const uint32_t texel = wxl::vulkan::render::native::FileFormatBytes(t.image.format);
        const uint8_t* p = texels.data() + (static_cast<size_t>(t.slice) * h * w + static_cast<size_t>(y) * w + x) * texel;
        switch (t.image.format) {
        case wxl::vulkan::render::native::kFileRgba8: return p[t.channel] / 255.0f;
        case wxl::vulkan::render::native::kFileR32f: {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
        default: {
            uint16_t h16;
            std::memcpy(&h16, p + 2 * t.channel, 2);
            const uint32_t e = (h16 >> 10) & 0x1F, m = h16 & 0x3FF;
            return e ? std::ldexp(1.0f + m / 1024.0f, static_cast<int>(e) - 15) : std::ldexp(m / 1024.0f, -14);
        }
        }
    };
    const std::vector<Tile> tiles = {
        { rgba8, "test/rgba8.ktx2", 0, 0, 0 }, { rgba8, "test/rgba8.ktx2", 0, 0, 3 }, { rgba8, "test/rgba8.ktx2", 1, 0, 1 },
        { rgba8, "test/rgba8.ktx2", 2, 0, 2 }, { r16f3d, "test/r16f3d.ktx2", 0, 0, 0 }, { r16f3d, "test/r16f3d.ktx2", 0, 3, 0 },
        { r16f3d, "test/r16f3d.ktx2", 1, 1, 0 }, { r32f, "test/r32f.dds", 0, 0, 0 }, { rg16f, "test/rg16f.dds", 0, 0, 0 },
        { rg16f, "test/rg16f.dds", 1, 0, 1 },
    };
    const std::vector<uint8_t> bytes = Synthetic(kW, kH, [&](cap::Writer& out) {
        for (size_t i = 0; i < tiles.size(); ++i) {
            const Tile&    t  = tiles[i];
            const int32_t  ox = static_cast<int32_t>(16 * (i % 4)), oy = static_cast<int32_t>(16 * (i / 4));
            const int32_t  rect[4] = { ox, oy, ox + 16, oy + 16 };
            WritePass(out, kShow, 0, { 4, t.level, t.slice, t.channel | (t.image.d > 1 ? 0x100u : 0u), static_cast<uint32_t>(ox), static_cast<uint32_t>(oy), 0, 0 },
                      { File(t.path) }, rect);
        }
        const int32_t rest[4] = { 32, 48, 48, 64 };
        WritePass(out, kShow, 0, { 4, 0, 0, 0, 32, 48, 0, 0 }, { File("test/missing.ktx2") }, rest);
        WritePass(out, kShow, 0, { 4, 0, 0, 0, 32, 48, 0, 0 }, { File("test/bad.ktx2") }, rest);
    });
    REQUIRE(WriteFile(dir / "files.gxcap", bytes));
    const auto rep = Replay(dir / "files.gxcap");
    if (NoGpu(rep)) return;
    const std::string notes = Notes(rep);
    INFO(rep.error, notes);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.nativePasses == tiles.size() + 2);
    CHECK(rep.nativePassesRun == tiles.size());  // the missing and the refused file's passes skipped
    CHECK(notes.find("native file wxl-host test/missing.ktx2: not found") != std::string::npos);
    CHECK(notes.find("native file wxl-host test/bad.ktx2: refused") != std::string::npos);
    CHECK(notes.find("skipped: its file test/missing.ktx2") != std::string::npos);
    REQUIRE(rep.pixels.size() == kW * kH);
    uint32_t wrong = 0, checked = 0;
    for (size_t i = 0; i < tiles.size(); ++i) {
        const uint32_t ox = static_cast<uint32_t>(16 * (i % 4)), oy = static_cast<uint32_t>(16 * (i / 4));
        for (uint32_t y = 0; y < 16; ++y)
            for (uint32_t x = 0; x < 16; ++x) {
                bool        inside = false;
                const float want   = expect(tiles[i], x, y, inside);
                const float got    = AsFloat(Word(rep.pixels[(oy + y) * kW + ox + x]));
                if (!inside) {
                    wrong += got != 0.0f;
                    continue;
                }
                ++checked;
                const bool ok = tiles[i].image.format == wxl::vulkan::render::native::kFileRgba8 ? std::abs(got * 255.0f - want * 255.0f) < 1e-3f : got == want;
                if (!ok && wrong < 8) MESSAGE("tile ", i, " (", tiles[i].path, ") texel ", x, ",", y, ": ", got, " for ", want);
                wrong += !ok;
            }
    }
    MESSAGE("files: ", checked, " texels read back, ", wrong, " apart", notes);
    CHECK(wrong == 0);
    fs::remove_all(dir, ec);
}

// --- Volumes shared between extensions ----------------------------------------------------------------------------------

TEST_CASE("another extension's volume, by its name, written by its owner, changed by a guest, read back")
{
    constexpr uint32_t kW = 64, kH = 64;
    const fs::path dir = fs::temp_directory_path() / "wxl_host_native_scene_shared";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const uint64_t volume1 = cap::NativeVolumeId(1, cap::kNativeVolumeRgba16f, 8, 8, 4);
    const uint32_t size1   = static_cast<uint32_t>(volume1 >> 32);
    auto shared = [](const std::string& name, uint32_t sampler, uint32_t size = 0) {
        return Input{ cap::kNativeInputSharedVolume, sampler, cap::NativeStringInputId(static_cast<uint32_t>(name.size()), size), name };
    };
    const std::vector<uint8_t> bytes = Synthetic(kW, kH, [&](cap::Writer& out) {
        // A guest before the owner made it: it reads none.
        WritePass(out, "wxl-shared-test/stest_shared", cap::kNativePassCompute, {}, { shared("wxl-host:1", cap::kNativeSamplerStorage) }, { 2, 2, 4, 0 });
        WritePass(out, "wxl-host/vtest_fill", cap::kNativePassCompute, {}, { { cap::kNativeInputVolume, cap::kNativeSamplerStorage, volume1 } },
                  { 2, 2, 4, 0 });
        WritePass(out, "wxl-shared-test/stest_shared", cap::kNativePassCompute, {}, { shared("wxl-host:1", cap::kNativeSamplerStorage, size1) },
                  { 2, 2, 4, 0 });
        // Another size than the owner's, and a volume nobody made: read as none.
        WritePass(out, "wxl-shared-test/stest_shared", cap::kNativePassCompute, {},
                  { shared("wxl-host:1", cap::kNativeSamplerStorage, static_cast<uint32_t>(cap::NativeVolumeId(1, 1, 8, 8, 8) >> 32)) }, { 2, 2, 4, 0 });
        WritePass(out, "wxl-shared-test/stest_shared", cap::kNativePassCompute, {}, { shared("wxl-host:9", cap::kNativeSamplerStorage) }, { 2, 2, 4, 0 });
        WritePass(out, kShow, 0, { 7, 2048, 0, 0 }, { { cap::kNativeInputVolume, cap::kNativeSamplerStorage, volume1 } });
    });
    REQUIRE(WriteFile(dir / "shared.gxcap", bytes));
    const auto rep = Replay(dir / "shared.gxcap");
    if (NoGpu(rep)) return;
    const std::string notes = Notes(rep);
    INFO(rep.error, notes);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.nativePasses == 6);
    CHECK(rep.nativePassesRun == 6);  // a shared volume not there is read as none: the guest runs and changes nothing
    CHECK(notes.find("is not made yet (its extension makes it at its own first pass that names it): it reads none") != std::string::npos);
    CHECK(notes.find("not the size it expects: it reads none") != std::string::npos);
    uint32_t wrong = 0;
    auto     f16 = [](uint32_t h) {
        const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
        return e ? std::ldexp(1.0f + m / 1024.0f, static_cast<int>(e) - 15) : std::ldexp(m / 1024.0f, -14);
    };
    for (uint32_t t = 0; t < 256; ++t) {
        const uint32_t x = t % 8, y = (t / 8) % 8, z = t / 64;
        const uint32_t w0 = Word(rep.pixels[2 * t]), w1 = Word(rep.pixels[2 * t + 1]);
        const float red = f16(w0 & 0xFFFF), green = f16(w0 >> 16), blue = f16(w1 & 0xFFFF), alpha = f16(w1 >> 16);
        const bool ok = red == x / 8.0f + 1.0f && green == y / 8.0f && blue == z / 4.0f && alpha == 0.25f;
        if (!ok && wrong < 4) MESSAGE("texel ", x, ",", y, ",", z, ": ", red, " ", green, " ", blue, " ", alpha);
        wrong += !ok;
    }
    MESSAGE("shared volume: ", wrong, " texels apart", notes);
    CHECK(wrong == 0);
    fs::remove_all(dir, ec);
}
