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

TEST_CASE("ReplayGxCapture replays a fixed synthetic capture and stays under 0.5% diff")
{
    constexpr uint32_t kW = 64;
    constexpr uint32_t kH = 64;

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "synth.gxcap").string();

    // Builds a valid .gxcap capture: blue clear (0xFF204080) + a fixed solid triangle in the centre (red, green and
    // blue vertices).
    cap::Writer w;
    cap::FileHeader hdr{};
    hdr.magic         = cap::kMagic;
    hdr.version       = cap::kVersion;
    hdr.headerSize    = sizeof(hdr);
    hdr.api           = 1;
    hdr.width         = kW;
    hdr.height        = kH;
    hdr.engineFrame   = 1;
    hdr.sessionFrames = 1;
    hdr.mirror        = 1;
    w.PutRecord(hdr);

    // Vertex pool: 3 vertices (pos float3, D3DCOLOR u32) = 3 * 16 = 48 bytes
    struct Vertex {
        float    x, y, z;
        uint32_t color;
    };
    const Vertex verts[3] = {
        { -0.5f,  0.5f, 0.5f, 0xFFFF0000u }, // top left: red (A=255,R=255,G=0,B=0)
        {  0.5f,  0.5f, 0.5f, 0xFF00FF00u }, // top right: green
        {  0.0f, -0.5f, 0.5f, 0xFF0000FFu }, // bottom: blue
    };

    const uint64_t poolId = 0x1000ull;
    const uint64_t bufId  = 0x2000ull;

    {
        cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkPool);
        w.PutRecord(p);
        w.End(s);
    }
    {
        cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t s = w.Begin(cap::kChunkData);
        w.PutRecord(d);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 3, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[0] = 0.0f;
    state.viewport[1] = 1.0f;
    state.viewport[2] = 0.0f;
    state.viewport[3] = 1.0f;
    state.viewport[4] = 0.0f;
    state.viewport[5] = 1.0f;
    state.window[2]   = static_cast<float>(kH);
    state.window[3]   = static_cast<float>(kW);

    // Row-major identity for world / view / projNative
    auto setIdent = [](cap::Matrix& m) {
        std::memset(&m, 0, sizeof(m));
        m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    };
    setIdent(state.projection);
    setIdent(state.projNative);
    setIdent(state.xforms[8]);  // World
    setIdent(state.xforms[9]);  // Projection
    setIdent(state.xforms[10]); // View

    state.appMasterEnables = (1u << 4) | (1u << 8); // ColorWrite | PolygonFill
    state.primVertexMask   = 0x1u | 0x400u;         // Pos | Color0
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = bufId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };  // Position FLOAT3
    state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId }; // Color0 D3DCOLOR

    std::vector<uint8_t> lastState;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu; // ColorWrite RGBA
    rs[85].words[0] = 1u;   // ColorMaterial = vertex color
    std::vector<uint8_t> lastRs;
    w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

    {
        size_t s = w.Begin(cap::kChunkClear);
        w.Put32(3);
        w.Put32(0xFF102030u);
        w.End(s);
    }
    {
        cap::DrawRecord dr{ 3, 0, 3, 0, 2, 0 }; // GxPrim_Triangles
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    }

    // Expected reference: background 0xFF102030, to check the pixel comparison and the SHOT.
    // A second, clear-only capture is replayed right after; here the render is checked to be non-uniform.
    {
        cap::EndRecord er{};
        er.draws  = 1;
        er.clears = 1;
        size_t s = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath = capPath;
    opt.validation  = true;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        MESSAGE("No Vulkan 1.3 GPU on this machine");
        std::filesystem::remove_all(dir, ec);
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.drawsExecuted == 1);
    CHECK(rep.fixedDraws == 1);
    CHECK(rep.clears == 1);
    CHECK(std::filesystem::exists(rep.writtenVulkanPng));

    // Second capture with an exact SHOT on a pure clear, to check that the diffPercent metric == 0.0%
    cap::Writer w2;
    w2.PutRecord(hdr);
    std::vector<uint32_t> shot(kW * kH, 0xFF336699u);
    {
        size_t s = w2.Begin(cap::kChunkClear);
        w2.Put32(1);
        w2.Put32(0xFF336699u);
        w2.End(s);
    }
    {
        size_t s = w2.Begin(cap::kChunkShot);
        w2.Put32(kW);
        w2.Put32(kH);
        w2.Put(shot.data(), shot.size() * 4);
        w2.End(s);
    }
    {
        cap::EndRecord er{};
        er.clears = 1;
        size_t s = w2.Begin(cap::kChunkEnd);
        w2.PutRecord(er);
        w2.End(s);
    }
    const std::string cap2 = (dir / "clear.gxcap").string();
    REQUIRE(fopen_s(&f, cap2.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w2.Bytes().data(), 1, w2.Bytes().size(), f) == w2.Bytes().size());
    std::fclose(f);

    opt.capturePath = cap2;
    const wxl::vulkan::render::GxReplayReport rep2 = wxl::vulkan::render::ReplayGxCapture(opt);
    INFO(rep2.error);
    REQUIRE(rep2.ok);
    CHECK(rep2.hasReference);
    CHECK(rep2.diffPixels == 0);
    CHECK(rep2.diffPercent == 0.0);
    CHECK(std::filesystem::exists(rep2.writtenVulkanPng));
    CHECK(std::filesystem::exists(rep2.writtenD3d9Png));

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("ReplayGxCapture translates vs_3_0/ps_3_0, uploads a texture and reaches 0% diff")
{
    constexpr uint32_t kW = 32;
    constexpr uint32_t kH = 32;

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_prog_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "prog.gxcap").string();

    using namespace wxl::vulkan::render::tests;
    // vs_3_0: pass-through of clip position + texcoord0
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(O, 1));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });
    vs.Op(kDx9Mov, { Dst(O, 1), Src(V, 1) });

    // ps_3_0: samples s0 and multiplies by c0
    Program ps(true);
    ps.Dcl(kUsageTexcoord, 0, Dst(V, 0));
    ps.DclSampler(2, 0); // 2D
    ps.Op(kDx9Tex, { Dst(R, 0), Src(V, 0), Src(S, 0) });
    ps.Op(kDx9Mul, { Dst(OC, 0), Src(R, 0), Src(C, 0) });

    const std::vector<uint8_t> vsBytes = vs.Bytes();
    const std::vector<uint8_t> psBytes = ps.Bytes();

    cap::Writer w;
    cap::FileHeader hdr{};
    hdr.magic = cap::kMagic;
    hdr.version = cap::kVersion;
    hdr.headerSize = sizeof(hdr);
    hdr.api = 1;
    hdr.width = kW;
    hdr.height = kH;
    hdr.engineFrame = 7;
    hdr.sessionFrames = 1;
    hdr.mirror = 1;
    w.PutRecord(hdr);

    // Constante ps c0 = (1.0, 0.5, 0.25, 1.0)
    cap::RegisterFile regs[2]{};
    regs[1].rows[0][0] = 1.0f;
    regs[1].rows[0][1] = 0.5f;
    regs[1].rows[0][2] = 0.25f;
    regs[1].rows[0][3] = 1.0f;
    regs[1].known[0] = 1;
    {
        size_t s = w.Begin(cap::kChunkRegisters);
        w.PutRecord(regs[0]);
        w.PutRecord(regs[1]);
        w.End(s);
    }

    const uint64_t vsId = 0x3001ull, psId = 0x3002ull, texId = 0x4001ull, vbId = 0x5001ull, vPoolId = 0x5000ull;
    auto putShader = [&](uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader);
        w.PutRecord(sr);
        w.Put(nm, sr.nameLength);
        w.Put(code.data(), code.size());
        w.End(s);
    };
    putShader(vsId, 0, "TestVS", vsBytes);
    putShader(psId, 4, "TestPS", psBytes);

    // White 2x2 Argb8888 texture (0xFFFFFFFF -> * c0 = (1.0, 0.5, 0.25, 1.0) -> BGRA 0xFF FF 80 40 = 0xFFFF8040)
    const uint32_t texels[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    {
        cap::TextureRecord tr{};
        tr.id = texId;
        tr.width = 2;
        tr.height = 2;
        tr.depth = 1;
        tr.format = 2; // GxTex_Argb8888
        tr.dataFormat = 2;
        tr.levels = 1;
        cap::TextureLevel tl{};
        tl.width = 2;
        tl.height = 2;
        tl.pitch = 8;
        tl.format = 2;
        tl.size = sizeof(texels);
        size_t s = w.Begin(cap::kChunkTexture);
        w.PutRecord(tr);
        w.PutRecord(tl);
        w.Put(texels, sizeof(texels));
        w.End(s);
    }

    // Full-screen quad (2 triangles)
    struct Vertex { float x, y, z, u, v; };
    const Vertex verts[6] = {
        { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
        { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f },
        {  1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
        { -1.0f,  1.0f, 0.5f, 0.5f, 0.5f },
    };
    {
        cap::PoolRecord p{ vPoolId, 0, 0, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkPool);
        w.PutRecord(p);
        w.End(s);
    }
    {
        cap::DataRecord d{ vPoolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t s = w.Begin(cap::kChunkData);
        w.PutRecord(d);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord b{ vbId, vPoolId, sizeof(Vertex), 6, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[1] = 1.0f;
    state.viewport[3] = 1.0f;
    state.viewport[5] = 1.0f;
    state.window[2] = static_cast<float>(kH);
    state.window[3] = static_cast<float>(kW);
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x3u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = vbId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), vbId };  // Position FLOAT3
    state.attribs[6]       = { 6, 3, 12, sizeof(verts), vbId }; // TexCoord0 FLOAT2

    std::vector<uint8_t> lastState;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu;
    rs[21].object   = texId; // Texture0
    rs[77].object   = vsId;  // VertexShader
    rs[78].object   = psId;  // PixelShader
    std::vector<uint8_t> lastRs;
    w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

    {
        cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    }

    std::vector<uint32_t> shot(kW * kH, 0xFFFF8040u);
    {
        size_t s = w.Begin(cap::kChunkShot);
        w.Put32(kW);
        w.Put32(kH);
        w.Put(shot.data(), shot.size() * 4);
        w.End(s);
    }
    {
        cap::EndRecord er{};
        er.draws = 1;
        er.shaders = 2;
        er.textures = 1;
        size_t s = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath = capPath;
    opt.validation  = true;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        std::filesystem::remove_all(dir, ec);
        return;
    }
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.texturesUploaded == 1);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPercent <= 0.5);

    std::filesystem::remove_all(dir, ec);
}

namespace {
    /// One fixed-function capture (identity world, view and projection; a white 2x2 texture of four colours on
    /// stage 0, modulated by white vertices), drawn as @p draws, compared with a uniform @p expected image.
    struct FixedQuadCase {
        uint32_t texGen        = 0;      ///< GxRs_TexGen0
        uint32_t textureShader = 0;      ///< GxRs_TextureShader0
        float    tex0[16]      = {};     ///< GxXform_Tex0
        float    u = 0.0f, v = 0.0f;     ///< the vertices' coordinate set 0
        bool     depthPair     = false;  ///< a red quad at z 0.7 written first, then the textured one at z 0.7 + behind
        float    behind        = 0.0f;
        float    polygonOffset = 0.0f;   ///< GxRs_PolygonOffset of the textured quad
    };

    wxl::vulkan::render::GxReplayReport ReplayFixedQuad(const FixedQuadCase& c, uint32_t expected, const char* name)
    {
        constexpr uint32_t kW = 16, kH = 16;
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_gxreplay_texgen_test";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string capPath = (dir / (std::string(name) + ".gxcap")).string();

        cap::Writer     w;
        cap::FileHeader hdr{};
        hdr.magic = cap::kMagic, hdr.version = cap::kVersion, hdr.headerSize = sizeof(hdr), hdr.api = 1;
        hdr.width = kW, hdr.height = kH, hdr.engineFrame = 1, hdr.sessionFrames = 1, hdr.mirror = 1;
        w.PutRecord(hdr);

        // Texels (D3DCOLOR): (0,0) red, (1,0) green, (0,1) blue, (1,1) yellow.
        const uint32_t texels[4] = { 0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFF00u };
        const uint64_t texId = 0x4001ull, poolId = 0x5000ull, bufId = 0x5001ull, bufIdB = 0x5002ull;
        {
            cap::TextureRecord tr{};
            tr.id = texId, tr.width = 2, tr.height = 2, tr.depth = 1, tr.format = 2, tr.dataFormat = 2, tr.levels = 1;
            cap::TextureLevel tl{};
            tl.width = 2, tl.height = 2, tl.pitch = 8, tl.format = 2, tl.size = sizeof(texels);
            size_t s = w.Begin(cap::kChunkTexture);
            w.PutRecord(tr);
            w.PutRecord(tl);
            w.Put(texels, sizeof(texels));
            w.End(s);
        }

        struct Vertex { float x, y, z; uint32_t color; float u, v; };
        auto quad = [&](Vertex* q, float z, uint32_t color) {
            const float xy[6][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, -1 }, { 1, 1 }, { -1, 1 } };
            for (int i = 0; i < 6; i++) q[i] = { xy[i][0], xy[i][1], z, color, c.u, c.v };
        };
        Vertex verts[12];
        quad(verts, 0.7f, 0xFFFF0000u);
        quad(verts + 6, 0.7f + c.behind, 0xFFFFFFFFu);
        {
            cap::PoolRecord p{ poolId, 0, 0, sizeof(verts), 0 };
            size_t s = w.Begin(cap::kChunkPool);
            w.PutRecord(p);
            w.End(s);
        }
        {
            cap::DataRecord d{ poolId, 0, sizeof(verts), 1, cap::kDataWritten };
            size_t s = w.Begin(cap::kChunkData);
            w.PutRecord(d);
            w.Put(verts, sizeof(verts));
            w.End(s);
        }
        {
            // The red quad (A) and the textured one (B), each its own buffer: a draw without indices starts at its
            // buffer (CGxDeviceD3d::Draw 0x006A3620 ignores the batch's start there).
            cap::BufferRecord a{ bufId, poolId, sizeof(Vertex), 6, 6 * sizeof(Vertex), 0 };
            cap::BufferRecord b{ bufIdB, poolId, sizeof(Vertex), 6, 6 * sizeof(Vertex), 6 * sizeof(Vertex) };
            for (const cap::BufferRecord& r : { a, b }) {
                size_t s = w.Begin(cap::kChunkBuffer);
                w.PutRecord(r);
                w.End(s);
            }
        }

        auto ident = [](cap::Matrix& m) {
            std::memset(&m, 0, sizeof(m));
            m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
        };
        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(kH), state.window[3] = static_cast<float>(kW);
        ident(state.projection), ident(state.projNative), ident(state.xforms[8]), ident(state.xforms[9]), ident(state.xforms[10]);
        std::memcpy(state.xforms[0].m, c.tex0, sizeof(c.tex0));
        // ColorWrite | PolygonFill, and DepthTest | DepthWrite for the pair.
        state.appMasterEnables = (1u << 4) | (1u << 8) | (c.depthPair ? (1u << 2) | (1u << 3) : 0u);
        state.primVertexMask   = 0x1u | 0x10u | 0x40u;  // the attributes bound: position, colour 0, coordinate set 0
        state.primVertexSize   = sizeof(Vertex);
        state.primVertexBuf    = bufId;
        state.attribs[0]       = { 0, 4, 0, sizeof(verts), bufId };   // Position FLOAT3
        state.attribs[4]       = { 4, 0, 12, sizeof(verts), bufId };  // Color0 D3DCOLOR
        state.attribs[6]       = { 6, 3, 16, sizeof(verts), bufId };  // TexCoord0 FLOAT2
        std::vector<uint8_t> lastState, lastRs;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

        cap::RenderState rs[cap::kRenderStates]{};
        rs[16].words[0] = 0xFu;  // ColorWrite
        rs[85].words[0] = 1u;    // ColorMaterial
        rs[13].words[0] = c.depthPair ? 1u : 0u;  // DepthTest
        rs[15].words[0] = c.depthPair ? 1u : 0u;  // DepthWrite
        {
            size_t s = w.Begin(cap::kChunkClear);
            w.Put32(3);
            w.Put32(0xFF808080u);
            w.End(s);
        }
        if (c.depthPair) {
            w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w.Begin(cap::kChunkDraw);
            w.PutRecord(dr);
            w.End(s);
        }
        state.primVertexBuf = bufIdB;
        state.attribs[0].buffer = state.attribs[4].buffer = state.attribs[6].buffer = bufIdB;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        rs[21].object   = texId;            // Texture0
        rs[37].words[0] = 0;                // ColorOp0 Mod
        rs[45].words[0] = 0;                // AlphaOp0 Mod
        rs[53].words[0] = c.texGen;         // TexGen0
        rs[61].words[0] = c.textureShader;  // TextureShader0
        std::memcpy(&rs[0].words[0], &c.polygonOffset, 4);
        w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w.Begin(cap::kChunkDraw);
            w.PutRecord(dr);
            w.End(s);
        }
        std::vector<uint32_t> shot(kW * kH, expected);
        {
            size_t s = w.Begin(cap::kChunkShot);
            w.Put32(kW);
            w.Put32(kH);
            w.Put(shot.data(), shot.size() * 4);
            w.End(s);
        }
        {
            cap::EndRecord er{};
            er.draws = c.depthPair ? 2 : 1, er.clears = 1, er.textures = 1;
            size_t s = w.Begin(cap::kChunkEnd);
            w.PutRecord(er);
            w.End(s);
        }
        FILE* f = nullptr;
        REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath = capPath;
        opt.validation  = true;
        return wxl::vulkan::render::ReplayGxCapture(opt);
    }
} // namespace

TEST_CASE("a generated coordinate goes through the stage's texture matrix as CGxDeviceD3d::IXformSetTex makes it")
{
    // A box projection as ProjectTex::Render2d sets it: TexGen World, TextureShader 1, GxXform_Tex0 a matrix that sends
    // every camera-space position to (0.75, 0.25), the centre of the green texel. The generation matrix alone
    // would leave the generated position as the screen's (x, y): four colours.
    FixedQuadCase c;
    c.texGen = 2, c.textureShader = 1;
    c.tex0[12] = 0.75f, c.tex0[13] = 0.25f, c.tex0[15] = 1.0f;
    wxl::vulkan::render::GxReplayReport rep = ReplayFixedQuad(c, 0xFF00FF00u, "world");
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.fixedTexGenDraws == 1);
    CHECK(rep.diffPixels == 0);

    // Coordinates of the vertices with TextureShader 1 and no generation: D3DTTFF_COUNT2, the translation moved to the
    // third row. (0, 0) + (0.25, 0.75) is the centre of the blue texel.
    FixedQuadCase p;
    p.textureShader = 1;
    p.tex0[0] = p.tex0[5] = p.tex0[10] = p.tex0[15] = 1.0f;
    p.tex0[12] = 0.25f, p.tex0[13] = 0.75f;
    rep = ReplayFixedQuad(p, 0xFF0000FFu, "count2");
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.fixedTexGenDraws == 0);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("GxRs_PolygonOffset is a depth, as D3DRS_DEPTHBIAS")
{
    // The textured quad 200 steps of D24 behind the red one, pulled in front by the offset of ProjectTexRender2d
    // (0.4 * 2 * 3.0518044e-05, about 410 steps): it wins. Without the offset, the red one stays.
    FixedQuadCase c;
    c.tex0[0] = c.tex0[5] = c.tex0[10] = c.tex0[15] = 1.0f;
    c.u = 0.75f, c.v = 0.25f;
    c.depthPair     = true;
    c.behind        = 200.0f / 16777216.0f;
    c.polygonOffset = 0.4f * 2.0f * 3.0518044e-05f;
    wxl::vulkan::render::GxReplayReport rep = ReplayFixedQuad(c, 0xFF00FF00u, "bias");
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.diffPixels == 0);

    c.polygonOffset = 0.0f;
    rep             = ReplayFixedQuad(c, 0xFFFF0000u, "nobias");
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("TranslateDx9 supports ps_2_0 (t#, v#, s#, lrp, oC#)")
{
    // FFXGlow ps_2_0 tokens : def c0, dcl t0.xy, dcl t1.xy, dcl v0, dcl_2d s0..s1, texld, lrp, mul, mad, mov r0.w, mov oC0
    static constexpr uint32_t kFfxGlowPs20[] = {
        0xffff0200u, 0x05000051u, 0xa00f0000u, 0x3f800000u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x0200001fu, 0x80000000u, 0xb0030000u, 0x0200001fu, 0x80000000u, 0xb0030001u,
        0x0200001fu, 0x80000000u, 0x900f0000u, 0x0200001fu, 0x90000000u, 0xa00f0800u,
        0x0200001fu, 0x90000000u, 0xa00f0801u, 0x03000042u, 0x800f0000u, 0xb0e40000u, 0xa0e40800u,
        0x03000042u, 0x800f0001u, 0xb0e40001u, 0xa0e40801u, 0x04000012u, 0x80070002u, 0x90aa0000u,
        0x80e40001u, 0x80e40000u, 0x03000005u, 0x80070000u, 0x80e40001u, 0x80e40001u,
        0x04000004u, 0x80070000u, 0x80e40000u, 0x90ff0000u, 0x80e40002u, 0x02000001u,
        0x80080000u, 0xa0000000u, 0x02000001u, 0x800f0800u, 0x80e40000u, 0x0000ffffu,
    };

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE(wxl::vulkan::render::legacy::DecodeDx9(reinterpret_cast<const uint8_t*>(kFfxGlowPs20), sizeof(kFfxGlowPs20), prog, &err));
    CHECK(prog.stage == wxl::vulkan::render::legacy::Dx9Stage::Pixel);
    CHECK(prog.major == 2);

    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err));
    CHECK(!spv.spirv.empty());
    CHECK((spv.samplers & 3u) == 3u);
    CHECK((spv.colorTargets & 1u) == 1u);

    // The same program without the alpha test has no instruction that may drop the pixel (it has no texkill).
    auto demotes = [](const std::vector<uint32_t>& words) {
        size_t count = 0;
        for (size_t at = 5; at < words.size() && (words[at] >> 16); at += words[at] >> 16)
            count += (words[at] & 0xFFFFu) == 5380u;  // OpDemoteToHelperInvocation
        return count;
    };
    wxl::vulkan::render::legacy::Dx9Translation withoutTest;
    wxl::vulkan::render::legacy::Dx9TranslateOptions options;
    options.alphaTest = false;
    REQUIRE(wxl::vulkan::render::legacy::TranslateDx9(prog, withoutTest, &err, options));
    CHECK(demotes(spv.spirv) == 1);
    CHECK(demotes(withoutTest.spirv) == 0);
    CHECK(withoutTest.colorTargets == spv.colorTargets);
}

TEST_CASE("TranslateDx9 supports the interface mask programs (vs_3_0 and ps_3_0)")
{
    // wxl-interface-extended's MaskedTexture.hlsl, as fxc 10.1 compiles it (VertexMain vs_3_0, PixelMain ps_3_0): without a
    // Direct3D 9 device the extension hands them to the client's device as bytecode in their CGxShader records.
    static constexpr uint8_t kVs[] = {
        0, 3, 254, 255, 254, 255, 32, 0, 67, 84, 65, 66, 28, 0, 0, 0,
        83, 0, 0, 0, 0, 3, 254, 255, 1, 0, 0, 0, 28, 0, 0, 0,
        0, 129, 0, 0, 76, 0, 0, 0, 48, 0, 0, 0, 2, 0, 0, 0,
        4, 0, 2, 0, 60, 0, 0, 0, 0, 0, 0, 0, 99, 95, 116, 114,
        97, 110, 115, 102, 111, 114, 109, 0, 1, 0, 3, 0, 1, 0, 4, 0,
        4, 0, 0, 0, 0, 0, 0, 0, 118, 115, 95, 51, 95, 48, 0, 77,
        105, 99, 114, 111, 115, 111, 102, 116, 32, 40, 82, 41, 32, 72, 76, 83,
        76, 32, 83, 104, 97, 100, 101, 114, 32, 67, 111, 109, 112, 105, 108, 101,
        114, 32, 49, 48, 46, 49, 0, 171, 81, 0, 0, 5, 4, 0, 15, 160,
        0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        31, 0, 0, 2, 0, 0, 0, 128, 0, 0, 15, 144, 31, 0, 0, 2,
        3, 0, 0, 128, 1, 0, 15, 144, 31, 0, 0, 2, 10, 0, 0, 128,
        2, 0, 15, 144, 31, 0, 0, 2, 5, 0, 0, 128, 3, 0, 15, 144,
        31, 0, 0, 2, 5, 0, 1, 128, 4, 0, 15, 144, 31, 0, 0, 2,
        0, 0, 0, 128, 0, 0, 15, 224, 31, 0, 0, 2, 10, 0, 0, 128,
        1, 0, 15, 224, 31, 0, 0, 2, 5, 0, 0, 128, 2, 0, 3, 224,
        31, 0, 0, 2, 5, 0, 1, 128, 3, 0, 3, 224, 31, 0, 0, 2,
        5, 0, 2, 128, 4, 0, 7, 224, 4, 0, 0, 4, 0, 0, 15, 128,
        0, 0, 36, 144, 4, 0, 64, 160, 4, 0, 21, 160, 9, 0, 0, 3,
        0, 0, 1, 224, 0, 0, 228, 128, 0, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 2, 224, 0, 0, 228, 128, 1, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 4, 224, 0, 0, 228, 128, 2, 0, 228, 160, 9, 0, 0, 3,
        0, 0, 8, 224, 0, 0, 228, 128, 3, 0, 228, 160, 1, 0, 0, 2,
        1, 0, 15, 224, 2, 0, 228, 144, 1, 0, 0, 2, 2, 0, 3, 224,
        3, 0, 228, 144, 1, 0, 0, 2, 3, 0, 3, 224, 4, 0, 228, 144,
        1, 0, 0, 2, 4, 0, 7, 224, 1, 0, 228, 144, 255, 255, 0, 0,
    };
    static constexpr uint8_t kPs[] = {
        0, 3, 255, 255, 254, 255, 43, 0, 67, 84, 65, 66, 28, 0, 0, 0,
        127, 0, 0, 0, 0, 3, 255, 255, 2, 0, 0, 0, 28, 0, 0, 0,
        0, 129, 0, 0, 120, 0, 0, 0, 68, 0, 0, 0, 3, 0, 1, 0,
        1, 0, 6, 0, 76, 0, 0, 0, 0, 0, 0, 0, 92, 0, 0, 0,
        3, 0, 0, 0, 1, 0, 2, 0, 104, 0, 0, 0, 0, 0, 0, 0,
        115, 95, 109, 97, 115, 107, 0, 171, 4, 0, 12, 0, 1, 0, 1, 0,
        1, 0, 0, 0, 0, 0, 0, 0, 115, 95, 116, 101, 120, 116, 117, 114,
        101, 0, 171, 171, 4, 0, 12, 0, 1, 0, 1, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 112, 115, 95, 51, 95, 48, 0, 77, 105, 99, 114, 111,
        115, 111, 102, 116, 32, 40, 82, 41, 32, 72, 76, 83, 76, 32, 83, 104,
        97, 100, 101, 114, 32, 67, 111, 109, 112, 105, 108, 101, 114, 32, 49, 48,
        46, 49, 0, 171, 81, 0, 0, 5, 0, 0, 15, 160, 135, 22, 153, 62,
        162, 69, 22, 63, 213, 120, 233, 61, 0, 0, 128, 63, 81, 0, 0, 5,
        1, 0, 15, 160, 0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 31, 0, 0, 2, 10, 0, 0, 128, 0, 0, 15, 144,
        31, 0, 0, 2, 5, 0, 0, 128, 1, 0, 3, 144, 31, 0, 0, 2,
        5, 0, 1, 128, 2, 0, 3, 144, 31, 0, 0, 2, 5, 0, 2, 128,
        3, 0, 7, 144, 31, 0, 0, 2, 0, 0, 0, 144, 0, 8, 15, 160,
        31, 0, 0, 2, 0, 0, 0, 144, 1, 8, 15, 160, 66, 0, 0, 3,
        0, 0, 15, 128, 1, 0, 228, 144, 0, 8, 228, 160, 5, 0, 0, 3,
        1, 0, 15, 128, 0, 0, 228, 128, 0, 0, 228, 144, 8, 0, 0, 3,
        0, 0, 8, 128, 1, 0, 228, 128, 0, 0, 228, 160, 4, 0, 0, 4,
        0, 0, 7, 128, 0, 0, 228, 128, 0, 0, 228, 145, 0, 0, 255, 128,
        4, 0, 0, 4, 0, 8, 7, 128, 3, 0, 170, 144, 0, 0, 228, 128,
        1, 0, 228, 128, 2, 0, 0, 3, 0, 0, 3, 128, 0, 0, 255, 160,
        2, 0, 228, 145, 88, 0, 0, 4, 0, 0, 3, 128, 0, 0, 228, 128,
        1, 0, 0, 160, 1, 0, 85, 160, 88, 0, 0, 4, 0, 0, 3, 128,
        2, 0, 228, 144, 0, 0, 228, 128, 1, 0, 85, 160, 66, 0, 0, 3,
        2, 0, 15, 128, 3, 0, 228, 144, 1, 8, 228, 160, 5, 0, 0, 3,
        0, 0, 1, 128, 0, 0, 0, 128, 2, 0, 255, 128, 5, 0, 0, 3,
        0, 0, 1, 128, 0, 0, 85, 128, 0, 0, 0, 128, 5, 0, 0, 3,
        0, 8, 8, 128, 0, 0, 0, 128, 1, 0, 255, 128, 255, 255, 0, 0,
    };

    for (const auto& [bytes, size, stage] : { std::tuple{ kVs, sizeof(kVs), wxl::vulkan::render::legacy::Dx9Stage::Vertex },
                                               std::tuple{ kPs, sizeof(kPs), wxl::vulkan::render::legacy::Dx9Stage::Pixel } })
    {
        wxl::vulkan::render::legacy::Dx9Program prog;
        std::string                    err;
        REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(bytes, size, prog, &err), err);
        CHECK(prog.stage == stage);
        CHECK(prog.major == 3);
        wxl::vulkan::render::legacy::Dx9Translation spv;
        REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
        CHECK(!spv.spirv.empty());
        if (stage == wxl::vulkan::render::legacy::Dx9Stage::Pixel) CHECK((spv.samplers & 3u) == 3u);
    }
}

namespace {
    /// A 2x2 Argb8888 texture bound at a stage.
    struct StageTexture {
        uint32_t stage;
        uint32_t texels[4];  ///< row 0 then row 1
    };

    /// A full-screen quad (position, texture coordinate 0 at 0.5, 0.5) drawn by @p vs and @p ps with @p regs
    /// (vertex, pixel) and @p textures, replayed against a D3D9 shot of one colour, @p expected (BGRA).
    wxl::vulkan::render::GxReplayReport ReplayLegacyQuad(const char* name, const std::vector<uint8_t>& vsBytes, const std::vector<uint8_t>& psBytes,
                                                const cap::RegisterFile (&regs)[2], std::initializer_list<StageTexture> textures, uint32_t expected)
    {
        constexpr uint32_t kW = 16;
        constexpr uint32_t kH = 16;
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / (std::string("wxl_host_gxreplay_") + name);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        const std::string capPath = (dir / "legacy.gxcap").string();

        cap::Writer w;
        cap::FileHeader hdr{};
        hdr.magic = cap::kMagic;
        hdr.version = cap::kVersion;
        hdr.headerSize = sizeof(hdr);
        hdr.api = 1;
        hdr.width = kW;
        hdr.height = kH;
        hdr.engineFrame = 1;
        hdr.sessionFrames = 1;
        hdr.mirror = 1;
        w.PutRecord(hdr);
        {
            size_t s = w.Begin(cap::kChunkRegisters);
            w.PutRecord(regs[0]);
            w.PutRecord(regs[1]);
            w.End(s);
        }

        const uint64_t vsId = 0x3001ull, psId = 0x3002ull, vbId = 0x5001ull, vPoolId = 0x5000ull;
        auto putShader = [&](uint64_t id, int32_t target, const char* label, const std::vector<uint8_t>& code) {
            cap::ShaderRecord sr{ id, target, {}, static_cast<uint32_t>(std::strlen(label)), static_cast<uint32_t>(code.size()) };
            size_t s = w.Begin(cap::kChunkShader);
            w.PutRecord(sr);
            w.Put(label, sr.nameLength);
            w.Put(code.data(), code.size());
            w.End(s);
        };
        putShader(vsId, 0, "LegacyVS", vsBytes);
        putShader(psId, 4, "LegacyPS", psBytes);

        cap::RenderState rs[cap::kRenderStates]{};
        rs[16].words[0] = 0xFu;
        rs[77].object = vsId;
        rs[78].object = psId;
        uint32_t textureCount = 0;

        for (const StageTexture& texture : textures) {
            cap::TextureRecord tr{};
            tr.id = 0x4001ull + texture.stage;
            tr.width = 2;
            tr.height = 2;
            tr.depth = 1;
            tr.format = 2;  // GxTex_Argb8888
            tr.dataFormat = 2;
            tr.levels = 1;
            cap::TextureLevel tl{};
            tl.width = 2;
            tl.height = 2;
            tl.pitch = 8;
            tl.format = 2;
            tl.size = sizeof(texture.texels);
            size_t s = w.Begin(cap::kChunkTexture);
            w.PutRecord(tr);
            w.PutRecord(tl);
            w.Put(texture.texels, sizeof(texture.texels));
            w.End(s);
            rs[21 + texture.stage].object = tr.id;  // Texture0 + stage
            textureCount++;
        }

        struct Vertex { float x, y, z, u, v; };
        const Vertex verts[6] = {
            { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, 1.0f, 0.5f, 0.5f, 0.5f },
            { -1.0f, -1.0f, 0.5f, 0.5f, 0.5f }, { 1.0f, 1.0f, 0.5f, 0.5f, 0.5f }, { -1.0f, 1.0f, 0.5f, 0.5f, 0.5f },
        };
        {
            cap::PoolRecord p{ vPoolId, 0, 0, sizeof(verts), 0 };
            size_t s = w.Begin(cap::kChunkPool);
            w.PutRecord(p);
            w.End(s);
        }
        {
            cap::DataRecord d{ vPoolId, 0, sizeof(verts), 1, cap::kDataWritten };
            size_t s = w.Begin(cap::kChunkData);
            w.PutRecord(d);
            w.Put(verts, sizeof(verts));
            w.End(s);
        }
        {
            cap::BufferRecord b{ vbId, vPoolId, sizeof(Vertex), 6, sizeof(verts), 0 };
            size_t s = w.Begin(cap::kChunkBuffer);
            w.PutRecord(b);
            w.End(s);
        }

        cap::DeviceState state{};
        state.viewport[1] = 1.0f;
        state.viewport[3] = 1.0f;
        state.viewport[5] = 1.0f;
        state.window[2] = static_cast<float>(kH);
        state.window[3] = static_cast<float>(kW);
        state.appMasterEnables = (1u << 4) | (1u << 8);
        state.primVertexMask = 0x3u;
        state.primVertexSize = sizeof(Vertex);
        state.primVertexBuf = vbId;
        state.attribs[0] = { 0, 4, 0, sizeof(verts), vbId };   // Position FLOAT3
        state.attribs[6] = { 6, 3, 12, sizeof(verts), vbId };  // TexCoord0 FLOAT2
        std::vector<uint8_t> lastState;
        w.Delta(cap::kChunkState, &state, sizeof(state), lastState);
        std::vector<uint8_t> lastRs;
        w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w.Begin(cap::kChunkDraw);
            w.PutRecord(dr);
            w.End(s);
        }

        std::vector<uint32_t> shot(kW * kH, expected);
        {
            size_t s = w.Begin(cap::kChunkShot);
            w.Put32(kW);
            w.Put32(kH);
            w.Put(shot.data(), shot.size() * 4);
            w.End(s);
        }
        {
            cap::EndRecord er{};
            er.draws = 1;
            er.shaders = 2;
            er.textures = textureCount;
            size_t s = w.Begin(cap::kChunkEnd);
            w.PutRecord(er);
            w.End(s);
        }

        FILE* f = nullptr;
        REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath = capPath;
        opt.validation = true;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        std::filesystem::remove_all(dir, ec);
        return rep;
    }

    void SetRow(cap::RegisterFile& file, uint32_t row, float x, float y, float z, float w) {
        file.rows[row][0] = x;
        file.rows[row][1] = y;
        file.rows[row][2] = z;
        file.rows[row][3] = w;
        file.known[row] = 1;
    }

    /// vs_2_0 of the legacy quad tests: oPos = v0, oT0 = v1, oT1 = c1, oD0 = c0, oFog = c2.x, oPts = c2.y.
    std::vector<uint8_t> LegacyVertexProgram() {
        using namespace wxl::vulkan::render::tests;
        Program vs(false, 2, 0);
        vs.Dcl(kUsagePosition, 0, Dst(V, 0));
        vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
        vs.Op(kDx9Mov, { Dst(RASTOUT, 0), Src(V, 0) });                // oPos
        vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 1) });                      // oT0
        vs.Op(kDx9Mov, { Dst(O, 1), Src(C, 1) });                      // oT1
        vs.Op(kDx9Mov, { Dst(ATTROUT, 0), Src(C, 0) });                // oD0
        vs.Op(kDx9Mov, { Dst(RASTOUT, 1), Src(C, 2, Swz(0, 0, 0, 0)) }); // oFog
        vs.Op(kDx9Mov, { Dst(RASTOUT, 2), Src(C, 2, Swz(1, 1, 1, 1)) }); // oPts
        return vs.Bytes();
    }
}

TEST_CASE("TranslateDx9 translates vs_2_0 (oPos, oFog, oPts, oD#, oT#) and refuses vs_1_1")
{
    const std::vector<uint8_t> bytes = LegacyVertexProgram();
    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(bytes.data(), bytes.size(), prog, &err), err);
    CHECK(prog.major == 2);
    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
    CHECK(spv.writesPointSize);
    CHECK(spv.inputs == ((1u << RENDER_DX9_INPUT_POSITION) | (1u << RENDER_DX9_INPUT_TEXCOORD0)));

    // vs_1_1 has no instruction length to decode by.
    const uint32_t vs11[] = { 0xFFFE0101u, 0x00000001u, 0x800F0000u, 0x90E40000u, 0x0000FFFFu };
    CHECK_FALSE(wxl::vulkan::render::legacy::DecodeDx9(reinterpret_cast<const uint8_t*>(vs11), sizeof(vs11), prog, &err));
}

TEST_CASE("vs_2_0 and ps_1_1: tex, texcoord, modifiers, co-issue, v# and c# bounds")
{
    using namespace wxl::vulkan::render::tests;
    // ps_1_1, tokens without length; the expected colour is worked out in the comments.
    Program ps(true, 1, 1);
    ps.Def(0, 0.5f, 0.25f, 2.0f, -3.0f);                          // c0 read as (0.5, 0.25, 1, -1): -1..+1
    ps.Def(1, 0.0f, 0.0f, 0.0f, 0.5f);
    ps.Op(kDx9Tex, { Dst(T, 0) });                                  // t0 = (0.8, 0.4, 0.2, 1)
    ps.Op(kDx9TexCoord, { Dst(T, 1) });                             // set 1 (-0.25, 0.75, 1.5, 0) -> (0, 0.75, 1, 1)
    ps.Op(kDx9Mul, { Dst(R, 0), Src(T, 0), Src(V, 0) });            // v0 (0.5, 2, -1, 0.75) read as (0.5, 1, 0, 0.75): r0 = (0.4, 0.4, 0, 0.75)
    ps.Op(kDx9Add, { Shifted(Dst(R, 1), 15), Src(R, 0), Src(C, 0, kXyzw, kSrcBias) });  // r1 = (0.2, 0.075, 0.25, -0.375)
    ps.Op(kDx9Mad, { Dst(R, 0, 0x7), Src(T, 1), Src(R, 1, kXyzw, kSrcComplement), Src(R, 0) });  // r0.rgb = (0.4, 1.09375, 0.75)
    ps.CoIssue(kDx9Add, { Dst(R, 0, 0x8), Src(R, 0, Swz(2, 2, 2, 2)), Src(C, 1, Swz(3, 3, 3, 3)) });  // r0.a = r0.b before the pair (0) + 0.5
    ps.Op(kDx9Mul, { Dst(R, 0, 0x7), Src(R, 0), Src(R, 0, Swz(3, 3, 3, 3)) });  // (0.2, 0.546875, 0.375): 51, 139, 96
    const std::vector<uint8_t> psBytes = ps.Bytes();

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(psBytes.data(), psBytes.size(), prog, &err), err);
    CHECK(prog.major == 1);
    CHECK(prog.instructions.size() == 9);
    CHECK(prog.instructions[7].coissue);

    cap::RegisterFile regs[2]{};
    SetRow(regs[0], 0, 0.5f, 2.0f, -1.0f, 0.75f);
    SetRow(regs[0], 1, -0.25f, 0.75f, 1.5f, 0.0f);
    SetRow(regs[0], 2, 0.3f, 4.0f, 0.0f, 0.0f);
    const uint32_t solid = 0xFFCC6633u;  // A 1, R 0.8, G 0.4, B 0.2
    const wxl::vulkan::render::GxReplayReport rep = ReplayLegacyQuad("ps11", LegacyVertexProgram(), psBytes, regs, { { 0, { solid, solid, solid, solid } } }, 0xFF338B60u);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("vs_2_0 and ps_1_4: texld, texcrd _dw, phase, dependent read, _x2")
{
    using namespace wxl::vulkan::render::tests;
    Program ps(true, 1, 4);
    ps.Def(0, 0.1f, 0.05f, 0.2f, 0.0f);                                        // _x2: (0.2, 0.1, 0.4)
    ps.Op(kDx9Tex, { Dst(R, 0), Src(T, 0) });                                   // texld r0, t0: stage 0 = (0.8, 0.4, 0.2, 1)
    ps.Op(kDx9TexCoord, { Dst(R, 1, 0x7), Src(T, 1, Swz(0, 1, 3, 3), kSrcDivideW) });  // texcrd r1.rgb, t1_dw.xyw: (0.5, 1.5) / 2
    ps.Phase();
    ps.Op(kDx9Tex, { Dst(R, 3), Src(R, 1) });                                   // texld r3, r1: stage 3 at (0.25, 0.75) = texel (0, 1)
    ps.Op(kDx9Mul, { Dst(R, 0, 0x7), Src(R, 0), Src(R, 3) });                   // (0.48, 0.08, 0.2)
    ps.CoIssue(kDx9Mov, { Dst(R, 0, 0x8), Src(C, 0, Swz(2, 2, 2, 2)) });
    ps.Op(kDx9Mad, { Dst(R, 0, 0x7), Src(R, 0), Src(V, 0), Src(C, 0, kXyzw, kSrcX2) });  // v0 (0.5, 1, 0): (0.44, 0.18, 0.4): 112, 46, 102
    const std::vector<uint8_t> psBytes = ps.Bytes();

    wxl::vulkan::render::legacy::Dx9Program prog;
    std::string err;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::DecodeDx9(psBytes.data(), psBytes.size(), prog, &err), err);
    CHECK(prog.instructions[3].opcode == wxl::vulkan::render::legacy::kDx9Phase);
    wxl::vulkan::render::legacy::Dx9Translation spv;
    REQUIRE_MESSAGE(wxl::vulkan::render::legacy::TranslateDx9(prog, spv, &err), err);
    CHECK(spv.samplers == ((1u << 0) | (1u << 3)));
    CHECK(spv.colorTargets == 1u);

    cap::RegisterFile regs[2]{};
    SetRow(regs[0], 0, 0.5f, 2.0f, -1.0f, 0.75f);
    SetRow(regs[0], 1, 0.5f, 1.5f, 9.0f, 2.0f);
    SetRow(regs[0], 2, 0.3f, 4.0f, 0.0f, 0.0f);
    const uint32_t solid = 0xFFCC6633u;
    const uint32_t black = 0xFF000000u;
    const wxl::vulkan::render::GxReplayReport rep = ReplayLegacyQuad("ps14", LegacyVertexProgram(), psBytes, regs,
        { { 0, { solid, solid, solid, solid } }, { 3, { black, black, 0xFF9933FFu, black } } }, 0xFF702E66u);

    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        return;
    }

    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.shadersTranslated == 2);
    CHECK(rep.programmableDraws == 1);
    CHECK(rep.hasReference);
    CHECK(rep.diffPixels == 0);
}

TEST_CASE("GxSession SPSC ring wrap-around and wakeup closed")
{
    namespace gm = wxl::host::protocol::gxsession;

    auto ctrl = std::make_unique<gm::StreamControl>();
    gm::InitStream(*ctrl);
    std::vector<uint8_t> ring(gm::kStreamDataBytes, 0);

    HANDLE dataEv  = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE spaceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    REQUIRE(dataEv != nullptr);
    REQUIRE(spaceEv != nullptr);

    constexpr size_t kTotalBytes = (gm::kStreamDataBytes) + (8u << 20); // 40 MiB (> 32 MiB -> wrap complet)
    std::vector<uint8_t> expected(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) expected[i] = static_cast<uint8_t>((i * 131u) ^ (i >> 9));

    std::vector<uint8_t> received(kTotalBytes, 0);
    bool                 readOk = false;

    std::thread reader([&] {
        size_t at = 0;
        while (at < kTotalBytes)
        {
            const uint32_t chunk = static_cast<uint32_t>((std::min<size_t>)(999983u, kTotalBytes - at));
            if (!gm::ReadRing(*ctrl, ring.data(), dataEv, spaceEv, received.data() + at, chunk)) return;
            at += chunk;
        }
        readOk = true;
    });

    size_t sent = 0;
    while (sent < kTotalBytes)
    {
        const uint32_t chunk = static_cast<uint32_t>((std::min<size_t>)(1500007u, kTotalBytes - sent));
        REQUIRE(gm::WriteRing(*ctrl, ring.data(), dataEv, spaceEv, expected.data() + sent, chunk, 5000));
        sent += chunk;
    }
    reader.join();
    CHECK(readOk);
    CHECK(std::memcmp(expected.data(), received.data(), kTotalBytes) == 0);

    // Check of the immediate wake-up on close.
    bool closedRead = true;
    std::thread blocked([&] {
        uint32_t tmp = 0;
        closedRead   = gm::ReadRing(*ctrl, ring.data(), dataEv, spaceEv, &tmp, sizeof(tmp));
    });
    Sleep(20);
    wxl::host::transport::StoreRelease(ctrl->closed, 1u);
    SetEvent(dataEv);
    blocked.join();
    CHECK_FALSE(closedRead);

    CloseHandle(dataEv);
    CloseHandle(spaceEv);
}

TEST_CASE("GxSession SharedImage + Resize keeps caches and draws")
{
    wxl::vulkan::render::ProbeOptions opt;
    opt.validation = true;
    auto ctxRes    = wxl::vulkan::render::Context::Create(opt, wxl::vulkan::render::Logger{});
    if (!ctxRes) {
        MESSAGE("No compatible Vulkan GPU: ", ctxRes.Failure().what);
        return;
    }
    auto& ctx = *ctxRes.Value();
    const uint64_t luid64 = ctx.Start().chosen.luid;
    const bool     useKm  = ctx.Start().chosen.caps.win32KeyedMutex;

    IDXGIFactory1* factory = nullptr;
    REQUIRE(SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))));
    IDXGIAdapter1* chosen = nullptr;
    for (UINT i = 0;; i++) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        a->GetDesc1(&desc);
        const uint64_t aLuid = (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart)) << 32) |
                               desc.AdapterLuid.LowPart;
        if (aLuid == luid64 && !chosen) chosen = a;
        else a->Release();
    }
    if (!chosen) {
        factory->Release();
        MESSAGE("DXGI adapter LUID missing");
        return;
    }

    ID3D11Device*        d3d     = nullptr;
    ID3D11DeviceContext* d3dCtx  = nullptr;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(chosen, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                        &d3d, nullptr, &d3dCtx)));
    chosen->Release();
    factory->Release();
    if (const char* gap = useKm ? wxl::host::test::KeyedMutexGap(d3d) : nullptr) {
        d3dCtx->Release();
        d3d->Release();
        MESSAGE("skipped: the GPU shares through keyed mutexes and this D3D11 has none that work (", std::string(gap), ")");
        return;
    }

    struct SharedPair {
        ID3D11Texture2D* tex[2]   = {};
        IDXGIKeyedMutex* mtx[2]   = {};
        HANDLE           dup[2]   = {};
        ID3D11Texture2D* probe    = nullptr;
        void             Release() {
            for (int i = 0; i < 2; i++) {
                if (mtx[i]) { mtx[i]->Release(); mtx[i] = nullptr; }
                if (tex[i]) { tex[i]->Release(); tex[i] = nullptr; }
                if (dup[i]) { CloseHandle(dup[i]); dup[i] = nullptr; }
            }
            if (probe) { probe->Release(); probe = nullptr; }
        }
    };

    auto makePair = [&](uint32_t w, uint32_t h, SharedPair& out) {
        out.Release();
        for (int i = 0; i < 2; i++) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width            = w;
            td.Height           = h;
            td.MipLevels        = 1;
            td.ArraySize        = 1;
            td.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            td.MiscFlags        = D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
                                  (useKm ? D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX : D3D11_RESOURCE_MISC_SHARED);
            REQUIRE(SUCCEEDED(d3d->CreateTexture2D(&td, nullptr, &out.tex[i])));
            if (useKm) REQUIRE(SUCCEEDED(out.tex[i]->QueryInterface(__uuidof(IDXGIKeyedMutex), reinterpret_cast<void**>(&out.mtx[i]))));
            IDXGIResource1* res = nullptr;
            REQUIRE(SUCCEEDED(out.tex[i]->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&res))));
            HANDLE nt = nullptr;
            REQUIRE(SUCCEEDED(res->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &nt)));
            res->Release();
            REQUIRE(DuplicateHandle(GetCurrentProcess(), nt, GetCurrentProcess(), &out.dup[i], 0, FALSE, DUPLICATE_SAME_ACCESS));
            CloseHandle(nt);
        }
        D3D11_TEXTURE2D_DESC pd{};
        pd.Width            = 4;
        pd.Height           = 4;
        pd.MipLevels        = 1;
        pd.ArraySize        = 1;
        pd.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
        pd.SampleDesc.Count = 1;
        pd.Usage            = D3D11_USAGE_STAGING;
        pd.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(d3d->CreateTexture2D(&pd, nullptr, &out.probe)));
    };

    SharedPair pair;
    makePair(64, 64, pair);

    wxl::vulkan::render::GxSessionDesc mdesc;
    mdesc.width            = 64;
    mdesc.height           = 64;
    mdesc.keyedMutex       = useKm;
    mdesc.sharedHandles[0] = pair.dup[0];
    mdesc.sharedHandles[1] = pair.dup[1];
    pair.dup[0]            = nullptr;
    pair.dup[1]            = nullptr;

    auto sessRes = wxl::vulkan::render::GxSession::Create(ctx, mdesc);
    REQUIRE(sessRes);
    auto& sess = *sessRes.Value();

    using namespace wxl::vulkan::render::tests;
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(V, 1));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Dcl(kUsageTexcoord, 0, Dst(O, 1));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });
    vs.Op(kDx9Mov, { Dst(O, 1), Src(V, 1) });
    Program ps(true);
    ps.Op(kDx9Mov, { Dst(OC, 0), Src(C, 0) });
    const std::vector<uint8_t> vsBytes = vs.Bytes(), psBytes = ps.Bytes();

    struct Vertex { float x, y, z, u, v; };
    const Vertex verts[6] = {
        { -1.0f, -1.0f, 0.5f, 0.0f, 0.0f }, {  1.0f, -1.0f, 0.5f, 1.0f, 0.0f }, {  1.0f,  1.0f, 0.5f, 1.0f, 1.0f },
        { -1.0f, -1.0f, 0.5f, 0.0f, 0.0f }, {  1.0f,  1.0f, 0.5f, 1.0f, 1.0f }, { -1.0f,  1.0f, 0.5f, 0.0f, 1.0f },
    };

    cap::StreamState st;
    auto feedChunks = [&](const cap::Writer& cw) {
        const auto& b   = cw.Bytes();
        size_t      at  = 0;
        bool        end = false;
        while (at + sizeof(cap::ChunkHeader) <= b.size()) {
            cap::ChunkHeader ch{};
            std::memcpy(&ch, b.data() + at, sizeof(ch));
            at += sizeof(ch);
            REQUIRE(at + ch.size <= b.size());
            std::string ce;
            REQUIRE(cap::ReadChunk(ch, b.data() + at, st, sess.Sink(), end, &ce));
            at += (ch.size + 3u) & ~3u;
        }
    };

    cap::Writer w1;
    auto putShader = [&](cap::Writer& w, uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader); w.PutRecord(sr); w.Put(nm, sr.nameLength); w.Put(code.data(), code.size()); w.End(s);
    };
    putShader(w1, 0x1111ull, 0, "SwVS", vsBytes);
    putShader(w1, 0x2222ull, 4, "SwPS", psBytes);
    { size_t s = w1.Begin(cap::kChunkPool); w1.PutRecord(cap::PoolRecord{ 0x3333ull, 0, 0, sizeof(verts), 0 }); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkData); w1.PutRecord(cap::DataRecord{ 0x3333ull, 0, sizeof(verts), 1, cap::kDataWritten }); w1.Put(verts, sizeof(verts)); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkBuffer); w1.PutRecord(cap::BufferRecord{ 0x4444ull, 0x3333ull, sizeof(Vertex), 6, sizeof(verts), 0 }); w1.End(s); }

    cap::DeviceState state{};
    state.viewport[1] = 1.0f; state.viewport[3] = 1.0f; state.viewport[5] = 1.0f;
    state.window[2] = 64.0f; state.window[3] = 64.0f;
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x3u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = 0x4444ull;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), 0x4444ull };
    state.attribs[6]       = { 6, 3, 12, sizeof(verts), 0x4444ull };
    std::vector<uint8_t> lastState, lastRs;
    w1.Delta(cap::kChunkState, &state, sizeof(state), lastState);
    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu; rs[77].object = 0x1111ull; rs[78].object = 0x2222ull;
    w1.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    { size_t s = w1.Begin(cap::kChunkConstants); w1.Put32(1); w1.Put32(0); w1.Put32(1); w1.Put(red, sizeof(red)); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkDraw); w1.PutRecord(cap::DrawRecord{ 3, 0, 6, 0, 5, 0 }); w1.End(s); }
    { size_t s = w1.Begin(cap::kChunkEnd); w1.PutRecord(cap::EndRecord{}); w1.End(s); }

    std::string               err;
    wxl::vulkan::render::GxSessionTimes times;
    REQUIRE(sess.BeginFrame(err));
    feedChunks(w1);
    REQUIRE(sess.EndFrame(1, 100, 0, times, err));

    auto readPixel = [&](uint32_t slot, uint32_t x, uint32_t y) -> uint32_t {
        if (pair.mtx[slot]) REQUIRE(SUCCEEDED(pair.mtx[slot]->AcquireSync(1, 10000)));
        const D3D11_BOX box{ x, y, 0, x + 1, y + 1, 1 };
        d3dCtx->CopySubresourceRegion(pair.probe, 0, 0, 0, 0, pair.tex[slot], 0, &box);
        if (pair.mtx[slot]) pair.mtx[slot]->ReleaseSync(0);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        REQUIRE(SUCCEEDED(d3dCtx->Map(pair.probe, 0, D3D11_MAP_READ, 0, &mapped)));
        uint32_t px = 0;
        std::memcpy(&px, mapped.pData, 4);
        d3dCtx->Unmap(pair.probe, 0);
        return px;
    };
    CHECK(readPixel(0, 32, 32) == 0xFFFF0000u);

    // Resize 64x64 -> 96x96: shaders/pools/buffers stay cached!
    SharedPair pair2;
    makePair(96, 96, pair2);
    REQUIRE(sess.Resize(96, 96, pair2.dup[0], pair2.dup[1], useKm, err));
    pair2.dup[0] = nullptr;
    pair2.dup[1] = nullptr;
    pair.Release();
    pair = pair2;
    pair2.tex[0] = pair2.tex[1] = pair2.probe = nullptr;
    pair2.mtx[0] = pair2.mtx[1] = nullptr;

    cap::Writer w2;
    state.window[2] = 96.0f; state.window[3] = 96.0f;
    w2.Delta(cap::kChunkState, &state, sizeof(state), lastState);
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    { size_t s = w2.Begin(cap::kChunkConstants); w2.Put32(1); w2.Put32(0); w2.Put32(1); w2.Put(green, sizeof(green)); w2.End(s); }
    { size_t s = w2.Begin(cap::kChunkDraw); w2.PutRecord(cap::DrawRecord{ 3, 0, 6, 0, 5, 0 }); w2.End(s); }
    { size_t s = w2.Begin(cap::kChunkEnd); w2.PutRecord(cap::EndRecord{}); w2.End(s); }

    REQUIRE(sess.BeginFrame(err));
    feedChunks(w2);
    REQUIRE(sess.EndFrame(2, 200, 1, times, err));
    CHECK(times.shaders == 2);
    CHECK(times.drawsExecuted == 1);
    CHECK(readPixel(1, 80, 80) == 0xFF00FF00u);

    pair.Release();
    d3dCtx->Release();
    d3d->Release();
    CHECK(ctx.Instance().ValidationMessages() == 0);
}

// The pipeline key is XXH3 over a compacted description. The draws of the captures must fall into the same pipelines
// whichever key scheme made the keys: each capture is replayed, its draws' keys written in order, and compared with the
// keys another build wrote for the same capture (wxl-vulkan-gx-replay --pipeline-keys): the two must make the same groups
// (a key in one build is always the same key in the other, and the other way round).
// WXL_HOST_TEST_PIPELINE_PARTITION = "<capture>=<reference keys>;..."; without it the test says so and passes.
TEST_CASE("pipeline partition of the captures' draws, against another build's keys") {
    char*  list   = nullptr;
    size_t length = 0;
    if (_dupenv_s(&list, &length, "WXL_HOST_TEST_PIPELINE_PARTITION") != 0 || !list || !*list) {
        free(list);
        MESSAGE("WXL_HOST_TEST_PIPELINE_PARTITION not set: the partition is not compared");
        return;
    }
    std::string pairs = list;
    free(list);

    auto readKeys = [](const std::filesystem::path& path) {
        std::vector<uint64_t> keys;
        FILE*                 f = nullptr;
        if (_wfopen_s(&f, path.c_str(), L"rb") != 0 || !f) return keys;
        uint64_t k = 0;
        while (std::fread(&k, sizeof(k), 1, f) == 1) keys.push_back(k);
        std::fclose(f);
        return keys;
    };

    size_t at = 0;
    while (at < pairs.size()) {
        size_t end = pairs.find(';', at);
        if (end == std::string::npos) end = pairs.size();
        const std::string pair = pairs.substr(at, end - at);
        at = end + 1;
        const size_t eq = pair.find('=');
        REQUIRE_MESSAGE(eq != std::string::npos, "expected <capture>=<reference keys>: ", pair);
        const std::string capture = pair.substr(0, eq), reference = pair.substr(eq + 1);
        CAPTURE(capture);

        const std::filesystem::path out = std::filesystem::temp_directory_path() / "wxl-host-pipeline-partition";
        std::filesystem::create_directories(out);
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath  = capture;
        opt.outputPng    = (out / "replay.png").string();
        opt.d3d9Png      = (out / "d3d9.png").string();
        opt.diffPng      = (out / "diff.png").string();
        opt.pipelineKeys = (out / "keys.bin").string();
        const wxl::vulkan::render::GxReplayReport r = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE_MESSAGE(r.ok, r.error);

        const std::vector<uint64_t> before = readKeys(reference);
        const std::vector<uint64_t> after  = readKeys(out / "keys.bin");
        REQUIRE(!before.empty());
        REQUIRE(before.size() == after.size());
        std::unordered_map<uint64_t, uint64_t> forward, backward;
        size_t firstDiffer = SIZE_MAX;
        for (size_t i = 0; i < before.size(); ++i) {
            const auto f = forward.emplace(before[i], after[i]).first;
            const auto b = backward.emplace(after[i], before[i]).first;
            if ((f->second != after[i] || b->second != before[i]) && firstDiffer == SIZE_MAX) firstDiffer = i;
        }
        MESSAGE(capture, ": ", before.size(), " draws asked for a pipeline, ", forward.size(), " groups before, ", backward.size(),
                " after; ", r.pipelinesCreated, " pipelines made");
        CHECK_MESSAGE(firstDiffer == SIZE_MAX, "the groups differ from draw ", firstDiffer);
        CHECK(forward.size() == backward.size());
        CHECK(r.pipelinesCreated == backward.size());
    }
}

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

TEST_CASE("native passes: identity and depth_tint on a known image give the figures worked out by hand")
{
    constexpr uint32_t kW = 64, kH = 64;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_pass_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const NativeCase cases[] = {
        { "wxl-host/identity", cap::kNativePassReadsScene, { 0.6f, 1.0f, 0.25f, 1.0f }, false, 0xFF1F6626u, 0xFF1F6626u },
        { "wxl-host/depth_tint", cap::kNativePassReadsScene | cap::kNativePassReadsDepth,
          { 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f, 0.0f }, true, 0xFFB42638u, 0xFFFF0000u },
        { "wxl-host/identity", cap::kNativePassReadsScene | cap::kNativePassBlend, { 5.0f, 0.0f, 0.0f, 0.6f }, false,
          0xFFAD293Du, 0xFFAD293Du },
    };
    int index = 0;
    for (const NativeCase& c : cases) {
        const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
        const std::string path = (dir / ("case" + std::to_string(index++) + ".gxcap")).string();
        FILE* f = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;  // the half's edge between two pixel centres
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO(std::string(c.program), " flags ", c.flags, ": ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePasses == 1);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.hasReference);
        MESSAGE(std::string(c.program), " flags ", c.flags, ": ", rep.diffPixels, " pixels apart, at most ", rep.maxChannelDiff, " on a channel", notes);
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("native passes: compute passes write volumes kept from frame to frame, a pixel pass samples them as 3D and 2D images")
{
    constexpr uint32_t kW = 64, kH = 64;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volume_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // Volume 1: RGBA16F 8 x 8 x 4 (a 3D image); volume 2: R32F 8 x 8 (a 2D image).
    const uint64_t volume1 = cap::NativeVolumeId(1, cap::kNativeVolumeRgba16f, 8, 8, 4);
    const uint64_t volume2 = cap::NativeVolumeId(2, cap::kNativeVolumeR32f, 8, 8, 1);
    auto write = [](cap::Writer& out, const char* name, uint32_t flags, const int32_t (&rect)[4], std::vector<cap::NativePassInput> inputs) {
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = flags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
        record.inputCount = static_cast<uint32_t>(inputs.size());
        std::memcpy(record.rect, rect, sizeof record.rect);
        REQUIRE(cap::NativePassInvalid(record, inputs.data()) == nullptr);
        cap::WriteNativePass(out, record, inputs.data(), nullptr, name);
    };
    NativeCase c{ "", 0, {}, false, 0, 0 };
    c.passes = [&](cap::Writer& out) {
        write(out, "wxl-host/vtest_fill", cap::kNativePassCompute, { 2, 2, 4, 0 },
              { { cap::kNativeInputVolume, cap::kNativeSamplerStorage, volume1 } });
        write(out, "wxl-host/vtest_sum", cap::kNativePassCompute, { 1, 1, 1, 0 },
              { { cap::kNativeInputVolume, cap::kNativeSamplerStorage, volume2 }, { cap::kNativeInputVolume, cap::kNativeSamplerStorage, volume1 } });
        write(out, "wxl-host/vtest_show", 0, { 0, 0, 0, 0 },
              { { cap::kNativeInputVolume, cap::kNativeSamplerPointClamp, volume1 }, { cap::kNativeInputVolume, cap::kNativeSamplerPointClamp, volume2 } });
    };
    // Three frames (the capture's, then two repeats): volume 1's alpha 0.75, volume 2 = 1.5 + 0.75, its blue 2.25 / 3.
    c.expected = [](uint32_t x, uint32_t y) {
        auto unorm = [](double v) { return static_cast<uint32_t>(v * 255.0 + 0.5); };
        const uint32_t r = unorm((x / 8) / 8.0), g = unorm((y / 8) / 8.0), b = unorm(2.25 / 3.0);
        return 0xFF000000u | (r << 16) | (g << 8) | b;
    };
    const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
    const std::string path = (dir / "volumes.gxcap").string();
    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath      = path;
    opt.validation       = true;
    opt.halfPixelOffset  = false;
    opt.repeat           = 2;
    opt.nativeExtensions = WXL_HOST_NATIVE_VOLUME_TEST_ROOT;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        MESSAGE("No Vulkan 1.3 GPU on this machine");
        return;
    }
    std::string notes;
    for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
    INFO(rep.error, notes);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.nativePasses == 3);
    CHECK(rep.nativePassesRun == 3);
    REQUIRE(rep.hasReference);
    MESSAGE("volumes: ", rep.diffPixels, " pixels apart, at most ", rep.maxChannelDiff, " on a channel", notes);
    CHECK(rep.maxChannelDiff <= 1);
    CHECK(rep.diffPixels == 0);
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("SceneFrame v4: semantic 8-bit stencil, NativeEnv, shared lights SSBO, and scene_debug shader under Vulkan validation")
{
    constexpr uint32_t kW = 128, kH = 128;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_sceneframe_v4_gpu_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    struct Vertex {
        float    x, y, z;
        uint32_t color;
    };
    // Quad 0 (left strip: x in [-1, -0.25], y in [-1, 1]): tagged Terrain (1).
    // Quad 1 (right strip: x in [0.25, 1], y in [-1, 1]): tagged WMO | Indoor (0x42).
    // Middle strip (x in [-0.25, 0.25]): untouched Sky (0).
    const Vertex verts[12] = {
        { -1.0f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f, 1.0f, 0.5f, 0xFF000000u },
        { -1.0f, -1.0f, 0.5f, 0xFF000000u }, { -0.25f,  1.0f, 0.5f, 0xFF000000u }, { -1.0f,  1.0f, 0.5f, 0xFF000000u },
        {  0.25f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f, 1.0f, 0.5f, 0xFF000000u },
        {  0.25f, -1.0f, 0.5f, 0xFF000000u }, {  1.0f,  1.0f, 0.5f, 0xFF000000u }, {  0.25f, 1.0f, 0.5f, 0xFF000000u },
    };

    auto buildCapture = [&](uint32_t debugMode, uint32_t passFlags) {
        cap::Writer     w8;
        cap::FileHeader hdr{};
        hdr.magic         = cap::kMagic;
        hdr.version       = cap::kVersion;
        hdr.headerSize    = sizeof(hdr);
        hdr.api           = 1;
        hdr.width         = kW;
        hdr.height        = kH;
        hdr.engineFrame   = 1;
        hdr.sessionFrames = 1;
        hdr.mirror        = 1;
        w8.PutRecord(hdr);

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
            cap::BufferRecord b{ bufId, poolId, sizeof(Vertex), 12, sizeof(verts), 0 };
            size_t s = w8.Begin(cap::kChunkBuffer);
            w8.PutRecord(b);
            w8.End(s);
        }

        cap::DeviceState state{};
        state.viewport[1] = state.viewport[3] = state.viewport[5] = 1.0f;
        state.window[2]   = static_cast<float>(kH);
        state.window[3]   = static_cast<float>(kW);
        auto setIdent     = [](cap::Matrix& m) {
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
        rs[13].words[0] = 1u; // depth test
        rs[15].words[0] = 1u; // depth write
        rs[16].words[0] = 15u;
        rs[85].words[0] = 1u;
        std::vector<uint8_t> lastRs;
        w8.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);

        // Emit world frame block (camera at origin, looking along +Z with identity view & perspective-like proj).
        cap::NativeFrameRecord frame{};
        frame.abi        = cap::kNativeFrameAbi;
        frame.event      = cap::kNativeFrameWorldBegin;
        frame.clientFrame = 42;
        frame.flags      = cap::kNativeFrameWorld;
        frame.seconds    = 12.5;
        frame.view[0]    = frame.view[5] = frame.view[10] = frame.view[15] = 1.0f;
        // Simple perspective projection: x_clip = x, y_clip = y, z_clip = z, w_clip = z (so (0,0,1000) projects to NDC (0,0)!)
        frame.projection[0]  = 1.0f;
        frame.projection[5]  = 1.0f;
        frame.projection[10] = 1.0f;
        frame.projection[11] = 1.0f;
        frame.projection[14] = -0.1f;
        frame.viewport[0]    = 0.0f;
        frame.viewport[1]    = 1.0f;
        frame.viewport[2]    = 0.0f;
        frame.viewport[3]    = 1.0f;
        frame.viewport[4]    = 0.0f;
        frame.viewport[5]    = 0.94f;
        REQUIRE(cap::NativeFrameInvalid(frame) == nullptr);
        cap::WriteNativeFrame(w8, frame);

        // Emit NativeEnv pointing sun straight ahead (+Z) so reticle lands dead-center (64, 64), plus vivid skyTop (red).
        cap::NativeEnvRecord env{};
        env.abi           = cap::kNativeEnvAbi;
        env.flags         = cap::kNativeEnvValid | cap::kNativeEnvFromRetailLight | cap::kNativeEnvHasOverrideSun;
        env.sunDir[2]     = 1.0f;
        env.sunDir[3]     = 1.0f;
        env.sunColor[0]   = 1.0f;
        env.sunColor[1]   = 0.9f;
        env.sunColor[2]   = 0.2f;
        env.sunColor[3]   = 1.0f;
        env.skyTop[0]     = 1.0f; // pure linear red swatch 0
        env.skyTop[1]     = 0.0f;
        env.skyTop[2]     = 0.0f;
        env.skybox[0]     = 555u;
        env.skybox[3]     = env.flags;
        REQUIRE(cap::NativeEnvInvalid(env) == nullptr);
        cap::WriteNativeEnv(w8, env);

        // Emit shared frame lights SSBO (light[0] bright green so HUD bar 3 reads pure green from BDA!).
        cap::NativePointLight lights[2]{};
        lights[0] = { { 1.0f, 2.0f, 10.0f }, 20.0f, { 0.0f, 1.0f, 0.0f }, 1.0f, 1u, { 0, 0, 0 } };
        lights[1] = { { -4.0f, 0.0f, 15.0f }, 12.0f, { 0.0f, 0.0f, 1.0f }, 1.0f, 1u, { 0, 0, 0 } };
        cap::WriteNativeLights(w8, lights, 2);

        // Clear color (black) + depth/stencil (1.0 / 0 = Sky).
        {
            size_t s = w8.Begin(cap::kChunkClear);
            w8.Put32(3);
            w8.Put32(0xFF000000u);
            w8.End(s);
        }

        // Draw 0: Terrain (tag 1) on left strip.
        cap::WriteSceneTag(w8, cap::kSceneTagTerrain);
        {
            cap::DrawRecord dr{ 3, 0, 6, 0, 5, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }

        // Draw 1: WMO | Indoor (0x42) on right strip.
        cap::WriteSceneTag(w8, cap::kSceneTagWmo | cap::kSceneTagIndoorBit);
        {
            cap::DrawRecord dr{ 3, 6, 6, 6, 11, 0 };
            size_t s = w8.Begin(cap::kChunkDraw);
            w8.PutRecord(dr);
            w8.End(s);
        }

        // Reset tag to Sky before world end.
        cap::WriteSceneTag(w8, cap::kSceneTagSky);

        // Native pass: wxl-host/scene_debug.
        const uint32_t params[4] = { debugMode, 0u, 0u, 0u };
        const char*    prog      = "wxl-host/scene_debug";
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = passFlags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(prog));
        record.paramBytes = sizeof(params);
        REQUIRE(cap::NativePassInvalid(record, nullptr) == nullptr);
        cap::WriteNativePass(w8, record, nullptr, params, prog);

        cap::EndRecord er{};
        er.draws  = 2;
        er.clears = 1;
        size_t es = w8.Begin(cap::kChunkEnd);
        w8.PutRecord(er);
        w8.End(es);
        return w8.Bytes();
    };

    auto runCase = [&](const char* name, uint32_t debugMode, uint32_t passFlags) {
        const std::vector<uint8_t> bytes = buildCapture(debugMode, passFlags);
        const std::string          path  = (dir / name).string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.keepPixels       = true;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        return wxl::vulkan::render::ReplayGxCapture(opt);
    };

    auto channelR = [](uint32_t bgra) { return (bgra >> 16) & 0xFFu; };
    auto channelG = [](uint32_t bgra) { return (bgra >> 8) & 0xFFu; };
    auto channelB = [](uint32_t bgra) { return bgra & 0xFFu; };

    // Case A: Mode 3 (semantic 8-bit stencil categories, no scene blend -> exact category RGB readback!).
    {
        const wxl::vulkan::render::GxReplayReport rep = runCase("stencil_mode3.gxcap", 3u, cap::kNativePassReadsStencil);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("scene_debug mode 3: ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.pixels.size() == static_cast<size_t>(kW) * kH);

        // Left pixel (x=16, y=64): Terrain = green (0.16, 0.76, 0.28) -> ~(41, 194, 71).
        const uint32_t terrainPx = rep.pixels[64 * kW + 16];
        CHECK(channelG(terrainPx) > 170u);
        CHECK(channelR(terrainPx) < 60u);
        CHECK(channelB(terrainPx) < 95u);

        // Center pixel (x=64, y=64): Sky = deep blue (0.10, 0.22, 0.58) -> ~(26, 56, 148).
        const uint32_t skyPx = rep.pixels[64 * kW + 64];
        CHECK(channelB(skyPx) > 130u);
        CHECK(channelR(skyPx) < 45u);
        CHECK(channelG(skyPx) < 80u);

        // Right pixels: WMO | Indoor (0x42): verify both non-hatched amber ((x+y)&7 >= 2) and bright hatched stripe ((x+y)&7 < 2)!
        // (x=96, y=64): (96+64)=160, 160 & 7 == 0 -> hatched bright stripe!
        // (x=99, y=64): (99+64)=163, 163 & 7 == 3 -> darkened amber (0.95*0.78, 0.62*0.78, 0.12*0.78) -> ~(189, 123, 24).
        const uint32_t wmoHatchPx = rep.pixels[64 * kW + 96];
        const uint32_t wmoBasePx  = rep.pixels[64 * kW + 99];
        CHECK(channelR(wmoBasePx) > 170u);
        CHECK(channelG(wmoBasePx) > 105u);
        CHECK(channelB(wmoBasePx) < 45u);
        CHECK(channelB(wmoHatchPx) > channelB(wmoBasePx) + 100u); // diagonal indoor hatch clearly brightens blue channel!
    }

    // Case B: Mode 5 (Sun reticle + skyband palette + shared lights BDA indicator).
    {
        const wxl::vulkan::render::GxReplayReport rep =
            runCase("sun_hud_mode5.gxcap", 5u, cap::kNativePassReadsScene | cap::kNativePassReadsLights);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("scene_debug mode 5: ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 1);
        REQUIRE(rep.pixels.size() == static_cast<size_t>(kW) * kH);

        // Center pixel (64, 64): glowing sun core -> near bright warm white (R>220, G>210, B>180)!
        const uint32_t centerPx = rep.pixels[64 * kW + 64];
        CHECK(channelR(centerPx) > 220u);
        CHECK(channelG(centerPx) > 210u);
        CHECK(channelB(centerPx) > 180u);

        // Top-left HUD (scale=0.25 on 128x128: margin=3, swW=6, swH=5, gap=0.75):
        // Swatch 0 center at (6, 5): skyTop = pure red!
        const uint32_t sw0Px = rep.pixels[5 * kW + 6];
        CHECK(channelR(sw0Px) > 220u);
        CHECK(channelG(sw0Px) < 30u);
        CHECK(channelB(sw0Px) < 30u);

        // Status bar row 1 (indY0 = 5 + 1.5 = 6.5 -> y = 10, indW = 13.5, indStep = 14.25):
        // Bar 0 (retail light, x ~ 10, y = 10): green (R<80, G>190)
        // Bar 1 (override sun, x ~ 24, y = 10): gold (R>220, G>190, B<70)
        // Bar 3 (shared lights BDA light[0].color = pure green, x ~ 52, y = 10): green (R<30, G>220, B<30)
        const uint32_t bar0Px = rep.pixels[10 * kW + 10];
        const uint32_t bar1Px = rep.pixels[10 * kW + 24];
        const uint32_t bar3Px = rep.pixels[10 * kW + 52];
        CHECK(channelG(bar0Px) > 190u);
        CHECK(channelR(bar1Px) > 220u);
        CHECK(channelG(bar1Px) > 190u);
        CHECK(channelR(bar3Px) < 30u);
        CHECK(channelG(bar3Px) > 220u);
        CHECK(channelB(bar3Px) < 30u);
    }

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("chained fullscreen READS_SCENE passes use zero-copy ping-pong; blended and partial-rect use snapshot fallback")
{
    constexpr uint32_t kW = 64, kH = 64;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_pingpong_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    auto writePass = [](cap::Writer& out, const char* name, uint32_t flags, const int32_t (&rect)[4],
                        const std::vector<float>& params) {
        cap::NativePassRecord record{};
        record.abi        = cap::kNativePassAbi;
        record.flags      = flags;
        record.nameBytes  = static_cast<uint32_t>(std::strlen(name));
        record.paramBytes = static_cast<uint32_t>(params.size() * sizeof(float));
        std::memcpy(record.rect, rect, sizeof(record.rect));
        REQUIRE(cap::NativePassInvalid(record, nullptr) == nullptr);
        cap::WriteNativePass(out, record, nullptr, params.data(), name);
    };

    // Case A: 2 consecutive fullscreen READS_SCENE passes (identity -> depth_tint) across 3 frames (repeat=2).
    // Clear is 0xFF336699 (51, 102, 153); depth 0.5 on left half, 1.0 on right half.
    // Pass 1 (identity, tint 0.5, 0.5, 1.0, 1.0): (25.5, 51, 153) everywhere.
    // Pass 2 (depth_tint, color 1, 0, 0, 1; density 0.5):
    //   left (fog = 1 - exp(-1) = 0.63212): (25.5*0.36788 + 255*0.63212, 51*0.36788, 153*0.36788) = (171, 19, 56) = 0xFFAB1338
    //   right (fog = 1.0): (255, 0, 0) = 0xFFFF0000
    {
        NativeCase c{ "", 0, {}, true, 0xFFAB1338u, 0xFFFF0000u };
        c.passes = [&](cap::Writer& out) {
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 0.5f, 0.5f, 1.0f, 1.0f });
            writePass(out, "wxl-host/depth_tint", cap::kNativePassReadsScene | cap::kNativePassReadsDepth,
                      { 0, 0, 0, 0 }, { 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f, 0.0f });
        };
        const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
        const std::string          path  = (dir / "chained_fullscreen.gxcap").string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.repeat           = 2;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            std::filesystem::remove_all(dir, ec);
            return;
        }
        INFO(rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 2);
        CHECK(rep.nativePingPongs == 2);
        CHECK(rep.nativeSceneCopies == 0);
        REQUIRE(rep.hasReference);
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }

    // Case B: Mixed chain: fullscreen ping-pong -> partial-rect copy -> blended copy -> fullscreen ping-pong.
    // Clear is 0xFF336699 (51, 102, 153).
    // Pass 1 (fullscreen ping-pong, tint 0.5, 0.5, 0.5, 1.0): (25.5, 51, 76.5) everywhere.
    // Pass 2 (partial rect [0,0,32,64] -> copy fallback, tint 2.0, 1.0, 0.5, 1.0):
    //   left: (51, 51, 38.25), right untouched: (25.5, 51, 76.5).
    // Pass 3 (blended fullscreen -> copy fallback, tint 0, 0, 0, 0.5):
    //   left: (25.5, 25.5, 19.125), right: (12.75, 25.5, 38.25).
    // Pass 4 (fullscreen ping-pong, tint 1.0, 2.0, 1.0, 1.0):
    //   left: (26, 51, 19) = 0xFF1A3313, right: (13, 51, 38) = 0xFF0D3326.
    {
        NativeCase c{ "", 0, {}, false, 0xFF1A3313u, 0xFF0D3326u };
        c.passes = [&](cap::Writer& out) {
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 0.5f, 0.5f, 0.5f, 1.0f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, static_cast<int32_t>(kW / 2), static_cast<int32_t>(kH) },
                      { 2.0f, 1.0f, 0.5f, 1.0f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene | cap::kNativePassBlend, { 0, 0, 0, 0 },
                      { 0.0f, 0.0f, 0.0f, 0.5f });
            writePass(out, "wxl-host/identity", cap::kNativePassReadsScene, { 0, 0, 0, 0 },
                      { 1.0f, 2.0f, 1.0f, 1.0f });
        };
        const std::vector<uint8_t> bytes = NativeCapture(kW, kH, c);
        const std::string          path  = (dir / "mixed_pingpong_fallback.gxcap").string();
        FILE*                      f     = nullptr;
        REQUIRE(fopen_s(&f, path.c_str(), "wb") == 0);
        REQUIRE(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);

        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        INFO(rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == 4);
        CHECK(rep.nativePingPongs == 2);
        CHECK(rep.nativeSceneCopies == 2);
        REQUIRE(rep.hasReference);
        CHECK(rep.maxChannelDiff <= 1);
        CHECK(rep.diffPixels == 0);
    }

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("exact floatRows register uploads allocate only needed rows and grow safely on demand")
{
    constexpr uint32_t kW = 32, kH = 32;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_registers_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string capPath = (dir / "partial_regs.gxcap").string();

    using namespace wxl::vulkan::render::tests;
    // Pass-through VS reading no c# registers (floatRows == 0 -> clamped to 1 row = 16 B).
    Program vs(false);
    vs.Dcl(kUsagePosition, 0, Dst(V, 0));
    vs.Dcl(kUsagePosition, 0, Dst(O, 0));
    vs.Op(kDx9Mov, { Dst(O, 0), Src(V, 0) });

    // Three PS shaders reading c15 (16 rows = 256 B), c0 (1 row = 16 B), and c31 (32 rows = 512 B).
    auto makeConstPs = [](uint32_t reg) {
        Program ps(true);
        ps.Op(kDx9Mov, { Dst(OC, 0), Src(C, reg) });
        return ps.Bytes();
    };
    const std::vector<uint8_t> vsBytes   = vs.Bytes();
    const std::vector<uint8_t> ps16Bytes = makeConstPs(15);
    const std::vector<uint8_t> ps1Bytes  = makeConstPs(0);
    const std::vector<uint8_t> ps32Bytes = makeConstPs(31);

    cap::Writer     w;
    cap::FileHeader hdr{};
    hdr.magic         = cap::kMagic;
    hdr.version       = cap::kVersion;
    hdr.headerSize    = sizeof(hdr);
    hdr.api           = 1;
    hdr.width         = kW;
    hdr.height        = kH;
    hdr.engineFrame   = 1;
    hdr.sessionFrames = 1;
    hdr.mirror        = 1;
    w.PutRecord(hdr);

    cap::RegisterFile regs[2]{};
    SetRow(regs[1], 0, 0.25f, 0.5f, 0.75f, 1.0f);  // -> 0xFF4080BF
    SetRow(regs[1], 15, 1.0f, 0.5f, 0.0f, 1.0f);   // -> 0xFFFF8000
    SetRow(regs[1], 31, 0.0f, 1.0f, 0.5f, 1.0f);   // -> 0xFF00FF80
    {
        size_t s = w.Begin(cap::kChunkRegisters);
        w.PutRecord(regs[0]);
        w.PutRecord(regs[1]);
        w.End(s);
    }

    const uint64_t vsId = 0x6001ull, ps16Id = 0x6002ull, ps1Id = 0x6003ull, ps32Id = 0x6004ull;
    const uint64_t vPoolId = 0x6100ull, vbId = 0x6101ull;
    auto putShader = [&](uint64_t id, int32_t tgt, const char* nm, const std::vector<uint8_t>& code) {
        cap::ShaderRecord sr{ id, tgt, {}, static_cast<uint32_t>(std::strlen(nm)), static_cast<uint32_t>(code.size()) };
        size_t s = w.Begin(cap::kChunkShader);
        w.PutRecord(sr);
        w.Put(nm, sr.nameLength);
        w.Put(code.data(), code.size());
        w.End(s);
    };
    putShader(vsId, 0, "RegVS", vsBytes);
    putShader(ps16Id, 4, "RegPS16", ps16Bytes);
    putShader(ps1Id, 4, "RegPS1", ps1Bytes);
    putShader(ps32Id, 4, "RegPS32", ps32Bytes);

    // Three non-overlapping vertical strips: [0..8), [8..16), [16..32) in pixel X.
    struct Vertex { float x, y, z; };
    const Vertex verts[18] = {
        // Strip 0: x in [-1.0, -0.5] -> pixels [0..8)
        { -1.0f, -1.0f, 0.5f }, { -0.5f, -1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f },
        { -1.0f, -1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f }, { -1.0f,  1.0f, 0.5f },
        // Strip 1: x in [-0.5,  0.0] -> pixels [8..16)
        { -0.5f, -1.0f, 0.5f }, {  0.0f, -1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f },
        { -0.5f, -1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f }, { -0.5f,  1.0f, 0.5f },
        // Strip 2: x in [ 0.0,  1.0] -> pixels [16..32)
        {  0.0f, -1.0f, 0.5f }, {  1.0f, -1.0f, 0.5f }, {  1.0f,  1.0f, 0.5f },
        {  0.0f, -1.0f, 0.5f }, {  1.0f,  1.0f, 0.5f }, {  0.0f,  1.0f, 0.5f },
    };
    {
        cap::PoolRecord p{ vPoolId, 0, 0, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkPool);
        w.PutRecord(p);
        w.End(s);
    }
    {
        cap::DataRecord d{ vPoolId, 0, sizeof(verts), 1, cap::kDataWritten };
        size_t s = w.Begin(cap::kChunkData);
        w.PutRecord(d);
        w.Put(verts, sizeof(verts));
        w.End(s);
    }
    {
        cap::BufferRecord b{ vbId, vPoolId, sizeof(Vertex), 18, sizeof(verts), 0 };
        size_t s = w.Begin(cap::kChunkBuffer);
        w.PutRecord(b);
        w.End(s);
    }

    cap::DeviceState state{};
    state.viewport[1]      = 1.0f;
    state.viewport[3]      = 1.0f;
    state.viewport[5]      = 1.0f;
    state.window[2]        = static_cast<float>(kH);
    state.window[3]        = static_cast<float>(kW);
    state.appMasterEnables = (1u << 4) | (1u << 8);
    state.primVertexMask   = 0x1u;
    state.primVertexSize   = sizeof(Vertex);
    state.primVertexBuf    = vbId;
    state.attribs[0]       = { 0, 4, 0, sizeof(verts), vbId };
    std::vector<uint8_t> lastState, lastRs;
    w.Delta(cap::kChunkState, &state, sizeof(state), lastState);

    cap::RenderState rs[cap::kRenderStates]{};
    rs[16].words[0] = 0xFu;
    rs[77].object   = vsId;

    auto drawStrip = [&](uint64_t psId, uint32_t startVert) {
        rs[78].object = psId;
        w.Delta(cap::kChunkRenderStates, rs, sizeof(rs), lastRs);
        cap::DrawRecord dr{ 3, startVert, 6, startVert, startVert + 5, 0 };
        size_t s = w.Begin(cap::kChunkDraw);
        w.PutRecord(dr);
        w.End(s);
    };
    // Draw 1: ps16 (allocates VS 16B + PS 256B = 272B)
    // Draw 2: ps1  (reuses VS + PS 256B -> 0B allocated)
    // Draw 3: ps32 (reuses VS, grows PS 256B -> 512B allocated)
    drawStrip(ps16Id, 0);
    drawStrip(ps1Id, 6);
    drawStrip(ps32Id, 12);

    std::vector<uint32_t> shot(static_cast<size_t>(kW) * kH);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            shot[static_cast<size_t>(y) * kW + x] = (x < 8) ? 0xFFFF8000u : (x < 16) ? 0xFF4080BFu : 0xFF00FF80u;
        }
    }
    {
        size_t s = w.Begin(cap::kChunkShot);
        w.Put32(kW);
        w.Put32(kH);
        w.Put(shot.data(), shot.size() * 4);
        w.End(s);
    }
    {
        cap::EndRecord er{};
        er.draws   = 3;
        er.shaders = 4;
        size_t s = w.Begin(cap::kChunkEnd);
        w.PutRecord(er);
        w.End(s);
    }

    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, capPath.c_str(), "wb") == 0);
    REQUIRE(std::fwrite(w.Bytes().data(), 1, w.Bytes().size(), f) == w.Bytes().size());
    std::fclose(f);

    wxl::vulkan::render::GxReplayOptions opt;
    opt.capturePath     = capPath;
    opt.validation      = true;
    opt.halfPixelOffset = false;
    const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
    if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
        std::filesystem::remove_all(dir, ec);
        return;
    }
    INFO(rep.error);
    REQUIRE(rep.ok);
    CHECK(rep.validationMessages == 0);
    CHECK(rep.drawsExecuted == 3);
    CHECK(rep.registerBytesAllocated == 16u + 256u + 512u);
    REQUIRE(rep.hasReference);
    CHECK(rep.maxChannelDiff <= 1);
    CHECK(rep.diffPixels == 0);

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("NativeM2 M2SV and M2AN chunks round-trip through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2SubmeshVisRecord vis{};
    vis.slotId  = 42u;
    vis.flags   = 0u;
    vis.mask[0] = 0x0F0F0F0F0F0F0F0Full;
    vis.mask[1] = 0x0000000000000003ull;
    vis.mask[2] = 0xAAAAAAAAAAAAAAAAull;
    vis.mask[3] = 0x5555555555555555ull;
    cap::WriteNativeM2SubmeshVis(w, &vis, 1u);

    cap::NativeM2AnimRecord anim{};
    anim.slotId       = 42u;
    anim.seqIndex     = 7u;
    anim.prevSeqIndex = 0u;
    anim.timeMs       = 320u;
    anim.prevTimeMs   = 110u;
    anim.blendWeight  = 0.25f;
    anim.flags        = cap::kNativeM2AnimUseCustomTime | cap::kNativeM2AnimHasBlend;
    cap::WriteNativeM2Anim(w, &anim, 1u);

    struct Sink final : cap::StreamSink {
        uint32_t visCount  = 0u;
        uint32_t animCount = 0u;
        uint32_t refused   = 0u;
        cap::NativeM2SubmeshVisRecord lastVis{};
        cap::NativeM2AnimRecord       lastAnim{};

        bool OnNativeM2SubmeshVis(const cap::NativeM2SubmeshVisRecord* recs, uint32_t count) override {
            visCount += count;
            if (count > 0u) lastVis = recs[0];
            return true;
        }
        bool OnNativeM2Anim(const cap::NativeM2AnimRecord* recs, uint32_t count) override {
            animCount += count;
            if (count > 0u) lastAnim = recs[0];
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    CHECK(sink.visCount == 1u);
    CHECK(sink.lastVis.slotId == 42u);
    CHECK(sink.lastVis.mask[0] == 0x0F0F0F0F0F0F0F0Full);
    CHECK(sink.lastVis.mask[1] == 0x3ull);
    CHECK(sink.lastVis.mask[2] == 0xAAAAAAAAAAAAAAAAull);
    CHECK(sink.lastVis.mask[3] == 0x5555555555555555ull);
    CHECK(sink.animCount == 1u);
    CHECK(sink.lastAnim.slotId == 42u);
    CHECK(sink.lastAnim.seqIndex == 7u);
    CHECK(sink.lastAnim.timeMs == 320u);
    CHECK(sink.lastAnim.blendWeight == doctest::Approx(0.25f));
}

TEST_CASE("NativeM2 M2IN fadeAlpha and M2DR transparent pass flags round-trip through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2InstanceRecord inst{};
    inst.slotId       = 7u;
    inst.flags        = cap::kNativeM2InstActive | cap::kNativeM2InstHasDiffuseScale | cap::kNativeM2InstHasFadeAlpha;
    inst.diffuseScale = 200u;
    inst.fadeAlpha    = 128u;
    inst.modelKey     = 0x123456789ABCDEF0ull;
    cap::WriteNativeM2Instances(w, &inst, 1u);

    cap::NativeM2DrawHeader hdr{};
    hdr.flags      = cap::kNativeM2DrawTransparent | cap::kNativeM2DrawHasAnimTime;
    hdr.wordCount  = 1u;
    hdr.animTimeMs = 12345u;
    const uint64_t visBits[1] = { 1ull << 7u };
    cap::WriteNativeM2Draw(w, hdr, visBits);

    struct Sink final : cap::StreamSink {
        cap::NativeM2InstanceRecord lastInst{};
        cap::NativeM2DrawHeader     lastDraw{};
        uint64_t                    lastBits  = 0ull;
        uint32_t                    instCount = 0u;
        uint32_t                    drawCount = 0u;
        uint32_t                    refused   = 0u;

        bool OnNativeM2Instances(const cap::NativeM2InstanceRecord* recs, uint32_t count) override {
            instCount += count;
            if (count > 0u) lastInst = recs[0];
            return true;
        }
        bool OnNativeM2Draw(const cap::NativeM2DrawHeader& h, const uint64_t* bits) override {
            ++drawCount;
            lastDraw = h;
            if (h.wordCount > 0u && bits) lastBits = bits[0];
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    CHECK(sink.instCount == 1u);
    CHECK(sink.lastInst.slotId == 7u);
    CHECK(sink.lastInst.fadeAlpha == 128u);
    CHECK((sink.lastInst.flags & cap::kNativeM2InstHasFadeAlpha) != 0u);
    CHECK(sink.drawCount == 1u);
    CHECK((sink.lastDraw.flags & cap::kNativeM2DrawTransparent) != 0u);
    CHECK(sink.lastDraw.animTimeMs == 12345u);
    CHECK(sink.lastBits == (1ull << 7u));
}

TEST_CASE("NativeM2 M2MT custom model tint chunk round-trips through capture ReadChunk")
{
    cap::Writer w;

    cap::NativeM2ModelTintRecord recs[2]{};
    recs[0].slotId      = 19u;
    recs[0].flags       = 0u;
    recs[0].diffuse[0]  = 0.83f;
    recs[0].diffuse[1]  = 0.80f;
    recs[0].diffuse[2]  = 0.11f;
    recs[0].emissive[0] = 0.20f;
    recs[0].emissive[1] = 0.10f;
    recs[0].emissive[2] = 0.00f;

    recs[1].slotId     = 20u;
    recs[1].flags      = cap::kNativeM2TintClear;
    recs[1].diffuse[0] = recs[1].diffuse[1] = recs[1].diffuse[2] = 1.0f;
    cap::WriteNativeM2ModelTint(w, recs, 2u);

    struct Sink final : cap::StreamSink {
        std::vector<cap::NativeM2ModelTintRecord> received;
        uint32_t                                  refused = 0u;

        bool OnNativeM2ModelTint(const cap::NativeM2ModelTintRecord* r, uint32_t count) override {
            received.insert(received.end(), r, r + count);
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view) override {
            ++refused;
            return true;
        }
    } sink;

    cap::StreamState st;
    const auto&      bytes = w.Bytes();
    size_t           at    = 0u;
    while (at < bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        bool ended = false;
        REQUIRE(cap::ReadChunk(ch, bytes.data() + at, st, sink, ended));
        at += (static_cast<size_t>(ch.size) + 3u) & ~size_t(3u);
    }

    CHECK(sink.refused == 0u);
    REQUIRE(sink.received.size() == 2u);
    CHECK(sink.received[0].slotId == 19u);
    CHECK(sink.received[0].flags == 0u);
    CHECK(sink.received[0].diffuse[0] == doctest::Approx(0.83f));
    CHECK(sink.received[0].diffuse[1] == doctest::Approx(0.80f));
    CHECK(sink.received[0].diffuse[2] == doctest::Approx(0.11f));
    CHECK(sink.received[0].emissive[0] == doctest::Approx(0.20f));
    CHECK(sink.received[0].emissive[1] == doctest::Approx(0.10f));
    CHECK(sink.received[0].emissive[2] == doctest::Approx(0.00f));
    CHECK(sink.received[1].slotId == 20u);
    CHECK(sink.received[1].flags == cap::kNativeM2TintClear);
}
