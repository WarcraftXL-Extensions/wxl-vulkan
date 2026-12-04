// x86 unit tests of GxCapture, the MSCP v2 format and PNG, without Wow.exe.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "gx/GxCapture.hpp"
#include "gx/nativem2/NativeM2DeltaFilter.hpp"
#include "wxl/host/capture/Format.hpp"
#include "wxl/host/capture/Png.hpp"
#include "wxl/host/capture/Stream.hpp"
#include "wxl/host/capture/Writer.hpp"

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <windows.h>

namespace cap = wxl::host::capture;

namespace
{
    struct CaptureSummary final : cap::StreamSink
    {
        cap::FileHeader  header{};
        cap::DeviceState state{};
        cap::RenderState states[cap::kRenderStates]{};
        bool             gotRegs = false;
        bool             gotGamma = false;
        bool             gotEnd = false;
        uint32_t         clears = 0;
        uint32_t         draws = 0;
        uint32_t         pools = 0;
        uint32_t         buffers = 0;
        uint32_t         dataChunks = 0;
        std::vector<uint8_t> writtenBytes;

        bool OnHeader(const cap::FileHeader& h) override { header = h; return true; }
        bool OnState(const cap::DeviceState& s) override { state = s; return true; }
        bool OnRenderStates(const cap::RenderState (&rs)[cap::kRenderStates]) override {
            std::memcpy(states, rs, sizeof(states));
            return true;
        }
        bool OnRegisters(const cap::RegisterFile (&)[2]) override { gotRegs = true; return true; }
        bool OnGamma(const uint16_t*) override { gotGamma = true; return true; }
        bool OnPool(const cap::PoolRecord&) override { ++pools; return true; }
        bool OnBuffer(const cap::BufferRecord&) override { ++buffers; return true; }
        bool OnData(const cap::DataRecord& r, const uint8_t* bytes) override {
            ++dataChunks;
            if (r.known && bytes && r.size) writtenBytes.assign(bytes, bytes + r.size);
            return true;
        }
        bool OnClear(uint32_t, uint32_t) override { ++clears; return true; }
        bool OnDraw(const cap::DrawRecord&) override { ++draws; return true; }
        bool OnEnd(const cap::EndRecord&) override { gotEnd = true; return true; }
    };
} // namespace

TEST_CASE("EncodePngBgra produces a valid PNG with IHDR/IDAT/IEND")
{
    const uint32_t pixels[4] = { 0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFFFFFFFFu };
    std::vector<uint8_t> png;
    REQUIRE(cap::EncodePngBgra(2, 2, pixels, png));
    REQUIRE(png.size() > 33);
    CHECK(png[0] == 137);
    CHECK(png[1] == 'P');
    CHECK(png[2] == 'N');
    CHECK(png[3] == 'G');
    CHECK(std::memcmp(png.data() + 12, "IHDR", 4) == 0);
}

TEST_CASE("GxCapture records a dummy frame that StreamReader reads back")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;

    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "wxl_host_gxcap_x86_test";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);

    // Fake CGxDevice in memory (size > 0x4000 to cover up to kD3dDevice = 0x397C).
    std::vector<uint8_t> dev(0x4000, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };

    // Window 320x240, api = 1 (D3D9), frame = 42
    writeF(0x174 + 0, 0.0f);
    writeF(0x174 + 4, 0.0f);
    writeF(0x174 + 8, 240.0f);
    writeF(0x174 + 12, 320.0f);
    write32(0x1B4, 1);
    write32(0xF68, 42);

    // Viewport [0..1]
    writeF(0xF70 + 4, 1.0f);
    writeF(0xF70 + 12, 1.0f);
    writeF(0xF70 + 20, 1.0f);

    // Fake render states (86 entries of 0x18)
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    const uint32_t rsPtr = reinterpret_cast<uint32_t>(rs.data());
    write32(0x28F4, rsPtr);

    // Fake pool + buffer + batch
    std::vector<uint8_t> pool(0x40, 0);
    std::memcpy(pool.data() + 0x08, &rsPtr, 0); // zeros -> target=0 (vertex)
    uint32_t usage = 1; // dynamic
    uint32_t psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);

    std::vector<uint8_t> buf(0x20, 0);
    uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);

    // Bind the buffer to the device
    const uint32_t bufAddr = reinterpret_cast<uint32_t>(buf.data());
    write32(0x2870, bufAddr);
    write32(0x28B4, bufAddr);

    uint32_t batch[4] = { 3, 0, 3, 0 }; // GxPrim_Triangles, 3 vertices
    uint32_t fakeVerts[9] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };

    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetCaptureRoot(tmpDir.wstring());
    gxcap::SetMirror(true);
    REQUIRE(gxcap::Start(1));

    gxcap::Registers(0, 0, 1, reinterpret_cast<const float*>(fakeVerts));
    gxcap::SceneBegin(dev.data());
    gxcap::Locked(buf.data(), reinterpret_cast<const char*>(fakeVerts));
    gxcap::Unlocking(buf.data());
    gxcap::Clear(dev.data(), 3, 0xFF112233u);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data());

    REQUIRE_FALSE(gxcap::Active());
    REQUIRE_FALSE(gxcap::LastCaptureFile().empty());

    // Read back the .gxcap written to disk
    FILE* f = nullptr;
    REQUIRE(fopen_s(&f, gxcap::LastCaptureFile().c_str(), "rb") == 0);
    std::fseek(f, 0, SEEK_END);
    const long len = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes(static_cast<size_t>(len));
    REQUIRE(std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size());
    std::fclose(f);

    CaptureSummary sum;
    std::string    err;
    REQUIRE(cap::ReadStream(bytes.data(), bytes.size(), sum, &err));
    CHECK(sum.header.width == 320);
    CHECK(sum.header.height == 240);
    CHECK(sum.header.engineFrame == 42);
    CHECK(sum.gotGamma);
    CHECK(sum.gotRegs);
    CHECK(sum.pools == 1);
    CHECK(sum.buffers == 1);
    CHECK(sum.clears == 1);
    CHECK(sum.draws == 1);
    CHECK(sum.gotEnd);
    CHECK(sum.writtenBytes.size() == 36);

    gxcap::SetMirror(false);
    gxcap::SetFormatTables(nullptr);
    std::filesystem::remove_all(tmpDir, ec);
}

TEST_CASE("GxCapture direct mode without D3D9 (static pools + LiveMirror slot)")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };

    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    write32(0xF68, 7);
    writeF(0xF70 + 4, 1.0f);
    writeF(0xF70 + 12, 1.0f);
    writeF(0xF70 + 20, 1.0f);

    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    // STATIC pool (usage = 0), which must be mirrored in direct mode (without D3D9).
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);

    std::vector<uint8_t> buf(0x20, 0);
    uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);

    const uint32_t bufAddr = reinterpret_cast<uint32_t>(buf.data());
    write32(0x2870, bufAddr);
    write32(0x28B4, bufAddr);

    struct LiveBuf {
        std::vector<uint8_t> bytes;
        uint32_t             lastFrame = 0;
    } live;

    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<LiveBuf*>(u);
        const auto* p = static_cast<const uint8_t*>(d);
        l->bytes.insert(l->bytes.end(), p, p + n);
        return true;
    };
    auto endFn = [](void* u, uint32_t f, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {
        static_cast<LiveBuf*>(u)->lastFrame = f;
    };

    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 10, 20, 30, 40, 50, 60, 70, 80, 90 };

    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 1); // slot = 1

    CHECK(live.lastFrame == 1);
    REQUIRE_FALSE(live.bytes.empty());

    struct DirectSink : cap::StreamSink {
        uint32_t slotSeen = 99;
        uint32_t dataBytes = 0;
        bool OnData(const cap::DataRecord& rec, const uint8_t* b) override {
            if (rec.known && b) dataBytes += rec.size;
            return true;
        }
        bool OnMirrorFrame(uint32_t, uint32_t, uint32_t, uint32_t slot, uint64_t) override {
            slotSeen = slot;
            return true;
        }
    } sink;

    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.bytes.size()) {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.bytes.data() + at, sizeof(ch));
        at += sizeof(ch);
        REQUIRE(at + ch.size <= live.bytes.size());
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.bytes.data() + at, st, sink, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    CHECK(sink.slotSeen == 1);
    CHECK(sink.dataBytes == sizeof(verts)); // the 36 known bytes written into the static pool

    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
}

namespace
{
    /// The host's bookkeeping of pools, buffers and textures (GxReplay.cpp: OnPool, OnBuffer, OnDestroyPool erasing
    /// the pool's buffers, OnTexture, OnDestroyTexture), and for each draw whether its vertex buffer and its
    /// texture 0 are known to it at that point of the stream.
    struct HostBook : cap::StreamSink
    {
        std::map<uint64_t, uint64_t> buffers;  ///< buffer -> pool
        std::set<uint64_t>           pools, textures;
        cap::DeviceState             state{};
        cap::RenderState             states[cap::kRenderStates]{};
        std::vector<int>             drawBufferKnown, drawTextureKnown;

        bool OnState(const cap::DeviceState& s) override { state = s; return true; }
        bool OnRenderStates(const cap::RenderState (&s)[cap::kRenderStates]) override { std::memcpy(states, s, sizeof states); return true; }
        bool OnPool(const cap::PoolRecord& r) override { pools.insert(r.id); return true; }
        bool OnBuffer(const cap::BufferRecord& r) override { buffers[r.id] = r.pool; return true; }
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>&) override { textures.insert(r.id); return true; }
        bool OnDestroyPool(uint64_t id) override
        {
            pools.erase(id);
            std::erase_if(buffers, [&](const auto& b) { return b.second == id; });
            return true;
        }
        bool OnDestroyTexture(uint64_t id) override { textures.erase(id); return true; }
        bool OnDraw(const cap::DrawRecord&) override
        {
            const auto it = buffers.find(state.primVertexBuf);
            drawBufferKnown.push_back(it != buffers.end() && pools.contains(it->second) ? 1 : 0);
            const uint64_t tex = states[cap::kFirstTextureState].object;
            drawTextureKnown.push_back(!tex || textures.contains(tex) ? 1 : 0);
            return true;
        }

        void Read(const std::vector<uint8_t>& bytes, cap::StreamState& st)
        {
            size_t at  = 0;
            bool   end = false;
            while (at + sizeof(cap::ChunkHeader) <= bytes.size())
            {
                cap::ChunkHeader ch{};
                std::memcpy(&ch, bytes.data() + at, sizeof(ch));
                at += sizeof(ch);
                REQUIRE(at + ch.size <= bytes.size());
                std::string err;
                REQUIRE_MESSAGE(cap::ReadChunk(ch, bytes.data() + at, st, *this, end, &err), err);
                at += (ch.size + 3u) & ~3u;
            }
        }
    };
}

// In the switch (direct mode) a pool gets its CPU backing at its first lock (GxDeviceVk EnsurePoolBacking,
// which tells the capture PoolCreatedOrResized). The capture must keep the pool and the buffers it already sent to the
// host: a draw of the next frame on the same buffer must find it known.
TEST_CASE("GxCapture direct mode: a pool created during the session stays known to the host in the following frames")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));  // m_primVertexBuf

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};

    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 10, 20, 30, 40, 50, 60, 70, 80, 90 };

    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);  // the backing made at the first BufData, inside a frame
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    for (int frame = 2; frame <= 3; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
    }
    // A resize of the same pool (BufStream growing a stream pool), its content written again, then drawn.
    psize = 128;
    std::memcpy(pool.data() + 0x10, &psize, 4);
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);

    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    HostBook         host;
    cap::StreamState st;
    host.Read(live, st);
    REQUIRE(host.drawBufferKnown.size() == 5);
    for (size_t i = 0; i < host.drawBufferKnown.size(); ++i)
    {
        INFO("draw of frame " << i + 1);
        CHECK(host.drawBufferKnown[i] == 1);
    }
}

// Gx.Capture while the switch runs: a keyframe of the live stream is a .gxcap of its own (read from an empty
// state, its draw finds its buffer), and the live stream, read on, still works after it.
TEST_CASE("GxCapture direct mode: a keyframe of the live stream reads back on its own")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = 64;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = 3, bsize = 36, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));

    const auto root = std::filesystem::temp_directory_path() / "wxl-host-gx-capture-keyframe";
    std::filesystem::remove_all(root);
    gxcap::SetCaptureRoot(root.wstring());

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint32_t verts[9] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts, sizeof(verts), 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    REQUIRE(gxcap::ArmLiveKeyframe());
    for (int frame = 2; frame <= 3; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), frame & 1);
    }
    CHECK(gxcap::LastKeyframe() == 2);
    const std::string file = gxcap::LastCaptureFile();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    gxcap::SetCaptureRoot(L"");

    // The live stream, read on: three draws, all with their buffer.
    {
        HostBook         host;
        cap::StreamState st;
        host.Read(live, st);
        REQUIRE(host.drawBufferKnown.size() == 3);
        for (int known : host.drawBufferKnown) CHECK(known == 1);
    }
    // The keyframe alone, from its file header on, as wxl-vulkan-gx-replay reads it.
    REQUIRE(std::filesystem::exists(file));
    std::vector<uint8_t> bytes(static_cast<size_t>(std::filesystem::file_size(file)));
    FILE* in = nullptr;
    REQUIRE(fopen_s(&in, file.c_str(), "rb") == 0);
    std::fread(bytes.data(), 1, bytes.size(), in);
    std::fclose(in);
    cap::FileHeader header{};
    REQUIRE(bytes.size() > sizeof header);
    std::memcpy(&header, bytes.data(), sizeof header);
    CHECK(header.magic == cap::kMagic);
    CHECK(header.width == 256);
    CHECK(header.height == 128);
    HostBook         alone;
    cap::StreamState st;
    alone.Read(std::vector<uint8_t>(bytes.begin() + header.headerSize, bytes.end()), st);
    REQUIRE(alone.drawBufferKnown.size() == 1);
    CHECK(alone.drawBufferKnown[0] == 1);
    std::filesystem::remove_all(root);
}

// A keyframe's bytes go to its file as they go into the stream (the frame passing 64 KiB is sent in parts during the
// frame): the file holds, after its header, exactly the bytes of that frame in the live stream. They are not kept in a
// vector until the frame's end: in the world a frame is 170 to 245 MiB, and the vector's growth would throw
// std::bad_alloc.
TEST_CASE("GxCapture direct mode: a keyframe sent in several writes is written as sent")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));
    constexpr uint32_t kBytes = 300u << 10;  // past kLiveFlushBytes (64 KiB) several times
    std::vector<uint8_t> pool(0x40, 0);
    uint32_t usage = 0, psize = kBytes;
    std::memcpy(pool.data() + 0x0C, &usage, 4);
    std::memcpy(pool.data() + 0x10, &psize, 4);
    std::vector<uint8_t> buf(0x20, 0);
    const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data());
    uint32_t itemSize = 12, itemCount = kBytes / 12, bsize = kBytes, bindex = 0;
    std::memcpy(buf.data() + 0x08, &poolAddr, 4);
    std::memcpy(buf.data() + 0x0C, &itemSize, 4);
    std::memcpy(buf.data() + 0x10, &itemCount, 4);
    std::memcpy(buf.data() + 0x14, &bsize, 4);
    std::memcpy(buf.data() + 0x18, &bindex, 4);
    write32(0x28B4, reinterpret_cast<uint32_t>(buf.data()));
    std::vector<uint8_t> verts(kBytes);
    for (size_t i = 0; i < verts.size(); ++i) verts[i] = static_cast<uint8_t>(i * 7 + 3);

    const auto root = std::filesystem::temp_directory_path() / "wxl-host-gx-capture-keyframe";
    std::filesystem::remove_all(root);
    gxcap::SetCaptureRoot(root.wstring());

    struct Live
    {
        std::vector<uint8_t> bytes;
        uint32_t             writes = 0;
    } live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<Live*>(u);
        l->bytes.insert(l->bytes.end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        ++l->writes;
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kZero[13] = {};
    gxcap::FormatTables tables{ kZero, kZero, kZero };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::PoolCreatedOrResized(pool.data(), psize);
    gxcap::BufData(buf.data(), verts.data(), kBytes, 0);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    REQUIRE(gxcap::ArmLiveKeyframe());
    const size_t   from   = live.bytes.size();
    const uint32_t writes = live.writes;
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);  // the keyframe sends the pool whole again: past 64 KiB, sent during the frame
    gxcap::Present(dev.data(), 1);
    const size_t to = live.bytes.size();
    CHECK(live.writes - writes >= 2);
    CHECK(gxcap::LastKeyframe() == 2);
    const std::string file = gxcap::LastCaptureFile();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    gxcap::SetCaptureRoot(L"");

    REQUIRE(std::filesystem::exists(file));
    std::vector<uint8_t> bytes(static_cast<size_t>(std::filesystem::file_size(file)));
    FILE* in = nullptr;
    REQUIRE(fopen_s(&in, file.c_str(), "rb") == 0);
    std::fread(bytes.data(), 1, bytes.size(), in);
    std::fclose(in);
    cap::FileHeader header{};
    REQUIRE(bytes.size() > sizeof header);
    std::memcpy(&header, bytes.data(), sizeof header);
    CHECK(header.magic == cap::kMagic);
    CHECK(header.width == 256);
    CHECK(header.height == 128);
    const std::vector<uint8_t> body(bytes.begin() + header.headerSize, bytes.end());
    const std::vector<uint8_t> sent(live.bytes.begin() + static_cast<std::ptrdiff_t>(from), live.bytes.begin() + static_cast<std::ptrdiff_t>(to));
    CHECK(body.size() > kBytes);
    CHECK(body == sent);
    HostBook         alone;
    cap::StreamState st;
    alone.Read(body, st);
    REQUIRE(alone.drawBufferKnown.size() == 1);
    CHECK(alone.drawBufferKnown[0] == 1);
    std::filesystem::remove_all(root);
}

// A render target the client gave a callback (the glue scene's targets) goes to the host as a target (no
// texels, not unreadable) and its callback is not called; a texture of the same kind without the flag is read.
namespace
{
    int g_rtCallbackCalls = 0;
    uint32_t g_texels[16] = { 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233,
                              0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233, 0xFF112233 };
    void __cdecl TexCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t* stride, const void** texels)
    {
        ++g_rtCallbackCalls;
        if (command == 1)
        {
            *stride = 16;
            *texels = g_texels;
        }
    }

    struct TexBook : cap::StreamSink
    {
        std::map<uint64_t, cap::TextureRecord> records;
        std::map<uint64_t, size_t>             levels;
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>& l) override
        {
            records[r.id] = r;
            levels[r.id]  = l.size();
            return true;
        }
    };
}

TEST_CASE("GxCapture direct mode: a render target is sent as a target, without reading its texels")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    auto makeTex = [](std::vector<uint8_t>& t, uint32_t flags) {
        t.assign(0x60, 0);
        const uint32_t w = 4, h = 4, fmt = 2, cb = reinterpret_cast<uint32_t>(&TexCallback);
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x28, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
        std::memcpy(t.data() + 0x34, &cb, 4);
    };
    std::vector<uint8_t> target, plain;
    makeTex(target, 0x281);  // m_renderTarget (bit 7), as the glue scene's 512x512 targets
    makeTex(plain, 0x201);

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    // Bit depth 32 for format 2 (Argb8888), block 1: what Pitch and Rows read.
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    g_rtCallbackCalls = 0;
    gxcap::Target(dev.data(), 0, target.data(), 0);
    CHECK(g_rtCallbackCalls == 0);
    const uint32_t plainAddr = reinterpret_cast<uint32_t>(plain.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &plainAddr, 4);
    gxcap::Draw(dev.data(), batch, 0);
    CHECK(g_rtCallbackCalls > 0);
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    TexBook          book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    const uint64_t targetId = reinterpret_cast<uint32_t>(target.data()), plainId = plainAddr;
    REQUIRE(book.records.contains(targetId));
    CHECK(book.records[targetId].unreadable == 0);
    CHECK(book.levels[targetId] == 0);
    REQUIRE(book.records.contains(plainId));
    CHECK(book.records[plainId].unreadable == 0);
    CHECK(book.levels[plainId] == 1);
}

// A render target drawn by its callback, as the indoor minimap's (CGMinimapFrame::MinimapTextureCallback 0x00581CD0:
// on Latch it binds the target, clears it to black and draws the tiles). D3D9 latches it at its update
// (CGxDeviceD3d::ITexUpload 0x006A2D80), so the switch must latch it too, or the host samples an image nothing has
// written.
namespace
{
    std::vector<uint32_t> g_minimapCommands;
    void*                 g_minimapDevice = nullptr;
    void*                 g_minimapTarget = nullptr;
    void __cdecl MinimapCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t*, const void**)
    {
        namespace gxcap = wxl::vulkan::extension::gx::capture;
        g_minimapCommands.push_back(command);
        if (command != 1) return;
        gxcap::Target(g_minimapDevice, 0, g_minimapTarget, 0);
        gxcap::Clear(g_minimapDevice, 1, 0xFF000000u);
        gxcap::TexUploadDirect(g_minimapDevice, g_minimapTarget);  // updated again from inside: not latched twice
        gxcap::Target(g_minimapDevice, 0, nullptr, 0);
    }
}

TEST_CASE("GxCapture direct mode: an updated render target runs its draw callback, as D3D9 does")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    std::vector<uint8_t> target(0x60, 0);
    const uint32_t w = 256, h = 256, fmt = 2, flags = 0x181, cb = reinterpret_cast<uint32_t>(&MinimapCallback);
    std::memcpy(target.data() + 0x14, &w, 4);
    std::memcpy(target.data() + 0x18, &h, 4);
    std::memcpy(target.data() + 0x24, &fmt, 4);
    std::memcpy(target.data() + 0x28, &fmt, 4);
    std::memcpy(target.data() + 0x2C, &flags, 4);  // m_renderTarget (bit 7)
    std::memcpy(target.data() + 0x34, &cb, 4);
    g_minimapDevice = dev.data();
    g_minimapTarget = target.data();

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    gxcap::SceneBegin(dev.data());
    // Bound outside an update (the draws that sample it): its callback is not latched.
    g_minimapCommands.clear();
    const uint32_t targetAddr = reinterpret_cast<uint32_t>(target.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &targetAddr, 4);
    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::Draw(dev.data(), batch, 0);
    CHECK(g_minimapCommands.empty());
    // Its update (GxTexUpdate then the bind, slot 0): Lock, Latch for its one level, Unlock, as ITexUpload.
    gxcap::TexUploadDirect(dev.data(), target.data());
    CHECK(g_minimapCommands == std::vector<uint32_t>{ 0u, 1u, 2u });
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct Book : TexBook
    {
        std::vector<std::pair<uint64_t, uint32_t>> clears;  ///< (target at the clear, color)
        uint64_t                                   current = 0;
        bool OnTarget(uint32_t buffer, uint32_t, uint64_t id) override
        {
            if (buffer == 0) current = id;
            return true;
        }
        bool OnClear(uint32_t, uint32_t argb) override
        {
            clears.push_back({ current, argb });
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(book.records.contains(targetAddr));
    CHECK(book.records[targetAddr].unreadable == 0);
    CHECK(book.levels[targetAddr] == 0);
    REQUIRE(book.clears.size() == 1);
    CHECK(book.clears[0].first == targetAddr);
    CHECK(book.clears[0].second == 0xFF000000u);
}

// An atlas of small textures (CGxTexFlags::m_bit15): its callback gives the tile being updated, with the
// tile's stride, at CGxTex::m_updateRect, and a stride of 0 on one texel outside an update. What the host gets is the
// whole level with the tile in its place, and nothing read past the single texel.
namespace
{
    bool     g_atlasUpdating = false;
    uint32_t g_tile[16];
    uint32_t g_single = 0xDEADBEEF;
    int  g_atlasCalls = 0, g_atlasCallsOutside = 0;
    void __cdecl AtlasCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t, void*, uint32_t* stride, const void** texels)
    {
        ++g_atlasCalls;
        if (!g_atlasUpdating) ++g_atlasCallsOutside;  // ResolveMipLevel marks the atlas dirty then
        if (command != 1) return;
        if (!g_atlasUpdating)
        {
            *stride = 0;
            *texels = &g_single;
            return;
        }
        *stride = 16;  // the tile's width (4 texels of 4 bytes), as ResolveMipLevel gives it
        *texels = g_tile;
    }
}

TEST_CASE("GxCapture direct mode: an atlas receives the tile in its place")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    std::vector<uint8_t> atlas(0x60, 0);
    const uint32_t w = 8, h = 8, fmt = 2, flags = 0x8201, cb = reinterpret_cast<uint32_t>(&AtlasCallback);
    const int32_t  rect[4] = { 4, 4, 8, 8 };  // minY, minX, maxY, maxX: the bottom right tile
    std::memcpy(atlas.data(), rect, sizeof rect);
    std::memcpy(atlas.data() + 0x14, &w, 4);
    std::memcpy(atlas.data() + 0x18, &h, 4);
    std::memcpy(atlas.data() + 0x24, &fmt, 4);
    std::memcpy(atlas.data() + 0x28, &fmt, 4);
    std::memcpy(atlas.data() + 0x2C, &flags, 4);
    std::memcpy(atlas.data() + 0x34, &cb, 4);
    for (auto& t : g_tile) t = 0xFF00FF00;

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    g_atlasUpdating = true;
    gxcap::TexUploadDirect(dev.data(), atlas.data());
    g_atlasUpdating = false;
    const uint32_t atlasAddr = reinterpret_cast<uint32_t>(atlas.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &atlasAddr, 4);
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    // Two more frames binding the atlas: its callback must not be latched again outside an update.
    g_atlasCallsOutside = 0;
    for (int frame = 0; frame < 2; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
    }
    CHECK(g_atlasCallsOutside == 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct LevelBook : cap::StreamSink
    {
        std::vector<uint32_t> texels;
        bool OnTexture(const cap::TextureRecord&, const std::vector<cap::TextureLevelView>& l) override
        {
            if (!l.empty()) texels.assign(reinterpret_cast<const uint32_t*>(l[0].bytes), reinterpret_cast<const uint32_t*>(l[0].bytes) + l[0].header.size / 4);
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(book.texels.size() == 64);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
        {
            INFO("texel " << x << "," << y);
            CHECK(book.texels[y * 8 + x] == ((x >= 4 && y >= 4) ? 0xFF00FF00u : 0u));
        }
}

// Bench (run with -tc="*bench*" -ns): what the capture costs the client's main thread per frame in the
// switch, on a frame shaped as Plumetombe's (about 1 300 draws; a render state, a texture and the constants changing
// at each draw; a third of the draws on stream data written just before, 1 KiB each).
TEST_CASE("GxCapture direct mode: cost per frame bench" * doctest::skip())
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 1080.0f);
    writeF(0x174 + 12, 1920.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    // A static pool and buffer, a stream pool and buffer.
    auto makePool = [](std::vector<uint8_t>& pool, uint32_t usage, uint32_t size) {
        pool.assign(0x40, 0);
        std::memcpy(pool.data() + 0x0C, &usage, 4);
        std::memcpy(pool.data() + 0x10, &size, 4);
    };
    auto makeBuf = [](std::vector<uint8_t>& buf, const std::vector<uint8_t>& pool, uint32_t size) {
        buf.assign(0x20, 0);
        const uint32_t poolAddr = reinterpret_cast<uint32_t>(pool.data()), item = 32, items = size / 32, index = 0;
        std::memcpy(buf.data() + 0x08, &poolAddr, 4);
        std::memcpy(buf.data() + 0x0C, &item, 4);
        std::memcpy(buf.data() + 0x10, &items, 4);
        std::memcpy(buf.data() + 0x14, &size, 4);
        std::memcpy(buf.data() + 0x18, &index, 4);
    };
    std::vector<uint8_t> staticPool, streamPool, staticBuf, streamBuf;
    makePool(staticPool, 0, 1 << 20);
    makePool(streamPool, 2, 1 << 20);
    makeBuf(staticBuf, staticPool, 1 << 20);
    makeBuf(streamBuf, streamPool, 1024);
    std::vector<std::vector<uint8_t>> textures(50);
    for (auto& t : textures)
    {
        t.assign(0x60, 0);
        const uint32_t w = 64, h = 64, fmt = 2, flags = 0x80;  // targets: no texels to read, the cost of the bookkeeping
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
    }

    std::vector<uint8_t> live;
    live.reserve(64u << 20);
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        if (l->size() > (48u << 20)) l->clear();
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

    std::vector<uint8_t> data(1024, 7);
    float                constants[4 * 8] = {};
    uint32_t             batch[4]         = { 3, 0, 300, 0 };
    std::vector<double>  frames;
    LARGE_INTEGER        f;
    QueryPerformanceFrequency(&f);
    gxcap::SceneBegin(dev.data());
    for (int frame = 0; frame < 120; ++frame)
    {
        LARGE_INTEGER t0, t1;
        QueryPerformanceCounter(&t0);
        for (uint32_t d = 0; d < 1300; ++d)
        {
            const bool stream = d % 3 == 0;
            const uint32_t bufAddr = reinterpret_cast<uint32_t>(stream ? streamBuf.data() : staticBuf.data());
            write32(0x28B4, bufAddr);
            write32(0x28BC, bufAddr);
            if (stream)
            {
                char* p = reinterpret_cast<char*>(data.data());
                gxcap::Locked(streamBuf.data(), p);
                gxcap::Unlocking(streamBuf.data());
            }
            const uint32_t blend = d % 4, texAddr = reinterpret_cast<uint32_t>(textures[d % textures.size()].data());
            std::memcpy(rs.data() + 1 * 0x18, &blend, 4);
            std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &texAddr, 4);
            constants[0] = static_cast<float>(d);
            gxcap::Registers(0, d % 200, 2, constants);
            gxcap::Draw(dev.data(), batch, 1);
        }
        gxcap::Present(dev.data(), frame & 1);
        gxcap::SceneBegin(dev.data());
        QueryPerformanceCounter(&t1);
        frames.push_back(1e6 * (t1.QuadPart - t0.QuadPart) / f.QuadPart);
    }
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    std::sort(frames.begin() + 10, frames.end());
    std::printf("capture of a frame of 1300 draws: p50 %.0f us, p99 %.0f us (%.2f us a draw)\n", frames[10 + (frames.size() - 10) / 2],
                frames[10 + (frames.size() - 10) * 99 / 100], frames[10 + (frames.size() - 10) / 2] / 1300.0);
}

// Render.SwitchCaptureDeltas: the host's copy of what the capture sends, from the stream alone: the state and
// the render states at each draw, the pools' bytes (DATA and DPAT).
namespace
{
    struct HostCopy final : cap::StreamSink
    {
        cap::DeviceState                         state{};
        cap::RenderState                         rs[cap::kRenderStates]{};
        std::map<uint64_t, std::vector<uint8_t>> pools;
        std::vector<std::vector<uint8_t>>        atDraws;  ///< state then render states, at each draw
        uint32_t                                 patches = 0, patchRuns = 0, datas = 0;
        bool OnState(const cap::DeviceState& s) override { state = s; return true; }
        bool OnRenderStates(const cap::RenderState (&r)[cap::kRenderStates]) override { std::memcpy(rs, r, sizeof rs); return true; }
        bool OnPool(const cap::PoolRecord& r) override
        {
            if (!pools.contains(r.id)) pools[r.id].assign(r.size, 0);
            return true;
        }
        bool OnData(const cap::DataRecord& r, const uint8_t* b) override
        {
            ++datas;
            if (r.known && b) std::memcpy(pools[r.pool].data() + r.offset, b, r.size);
            return true;
        }
        bool OnDataPatch(const cap::DataRecord& r, uint32_t runs, const uint8_t* b, size_t n) override
        {
            ++patches;
            patchRuns += runs;
            return cap::ApplyDataPatch(r, runs, b, n, pools[r.pool].data() + r.offset);
        }
        bool OnDraw(const cap::DrawRecord&) override
        {
            std::vector<uint8_t> v(sizeof state + sizeof rs);
            std::memcpy(v.data(), &state, sizeof state);
            std::memcpy(v.data() + sizeof state, rs, sizeof rs);
            atDraws.push_back(std::move(v));
            return true;
        }
        void Read(const std::vector<uint8_t>& live)
        {
            cap::StreamState st;
            size_t           at  = 0;
            bool             end = false;
            while (at + sizeof(cap::ChunkHeader) <= live.size())
            {
                cap::ChunkHeader ch{};
                std::memcpy(&ch, live.data() + at, sizeof ch);
                at += sizeof ch;
                std::string err;
                REQUIRE_MESSAGE(cap::ReadChunk(ch, live.data() + at, st, *this, end, &err), err);
                at += (ch.size + 3u) & ~3u;
            }
        }
    };

    bool LiveAppend(void* u, const void* d, uint32_t n)
    {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    }
    void LiveEndNothing(void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {}

    /// The same frames of draws through the capture, with or without its deltas; what the host gets.
    HostCopy DrawsThroughCapture(bool deltas)
    {
        namespace gxcap = wxl::vulkan::extension::gx::capture;
        static std::vector<uint8_t> dev, rs, pool, buf;
        dev.assign(0x3EA4, 0);
        rs.assign(cap::kRenderStates * 0x18, 0);
        auto put32 = [](std::vector<uint8_t>& m, uint32_t off, uint32_t v) { std::memcpy(m.data() + off, &v, 4); };
        put32(dev, 0x174 + 8, 0x43870000u);   // 270.0f
        put32(dev, 0x174 + 12, 0x43F00000u);  // 480.0f
        put32(dev, 0x1B4, 1);
        put32(dev, 0x28F0, cap::kRenderStates);
        put32(dev, 0x28F4, reinterpret_cast<uint32_t>(rs.data()));
        pool.assign(0x40, 0);
        put32(pool, 0x0C, 2);    // stream
        put32(pool, 0x10, 512);  // m_size
        buf.assign(0x20, 0);
        put32(buf, 0x08, reinterpret_cast<uint32_t>(pool.data()));
        put32(buf, 0x0C, 16);
        put32(buf, 0x10, 16);
        put32(buf, 0x14, 256);
        put32(dev, 0x28B4, reinterpret_cast<uint32_t>(buf.data()));
        put32(dev, 0x28A8, 1);
        put32(dev, 0x2870, reinterpret_cast<uint32_t>(buf.data()));
        std::vector<uint8_t> backing(512, 0);

        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        gxcap::SetDeltas(deltas);
        static std::vector<uint8_t> live;
        live.clear();
        REQUIRE(gxcap::StartLiveMirror(&LiveAppend, &LiveEndNothing, &live));
        gxcap::PoolCreatedOrResized(pool.data(), 512);

        uint32_t seed     = 12345;
        auto     next     = [&] { return seed = seed * 1664525u + 1013904223u; };
        uint32_t batch[4] = { 3, 0, 3, 0 };
        for (int frame = 0; frame < 4; ++frame)
        {
            gxcap::SceneBegin(dev.data());
            for (int d = 0; d < 64; ++d)
            {
                // A few fields of the device and of the render states, as the client moves them between draws.
                for (int k = 0; k < 3; ++k)
                {
                    const uint32_t field = next() % 6;
                    if (field == 0) put32(dev, 0x1008 + (next() % 11) * 0x118 + 8 + (next() % 16) * 4, next());  // a matrix
                    if (field == 1) put32(dev, 0x1008 + (next() % 11) * 0x118, next() % 5);                       // a level
                    if (field == 2) put32(dev, 0x2790 + (next() % 14) * 0x10 + (next() % 4) * 4, next() % 8);     // an attribute
                    if (field == 3) put32(rs, (next() % cap::kRenderStates) * 0x18 + (next() % 3) * 4, next() % 4);
                    if (field == 4) put32(rs, (next() % cap::kRenderStates) * 0x18 + 0xC, next());  // not captured
                    if (field == 5) put32(dev, 0x2548 + (next() % 4) * 0x48 + (next() % 18) * 4, next());  // a light
                }
                // The object states stay null (no texture nor shader to read).
                for (uint32_t i = 0; i < cap::kRenderStates; ++i)
                    if (cap::IsObjectState(i)) put32(rs, i * 0x18, 0);
                // The client locks the buffer's 256 bytes and writes a few of them.
                const uint32_t index = (frame * 64 + d) % 2 ? 256u : 0u;
                put32(buf, 0x18, index);
                if (d % 5 != 4) backing[index + next() % 256] = static_cast<uint8_t>(next());
                gxcap::Locked(buf.data(), reinterpret_cast<const char*>(backing.data() + index));
                gxcap::Unlocking(buf.data());
                gxcap::Draw(dev.data(), batch, 0);
            }
            gxcap::Present(dev.data(), frame & 1);
        }
        gxcap::StopLiveMirror();
        gxcap::SetDeltas(true);
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);

        HostCopy host;
        host.Read(live);
        REQUIRE(host.pools.contains(reinterpret_cast<uint32_t>(pool.data())));
        CHECK(std::memcmp(host.pools[reinterpret_cast<uint32_t>(pool.data())].data(), backing.data(), 512) == 0);
        return host;
    }
} // namespace

TEST_CASE("GxCapture direct mode: the field deltas give the host what the blocks gave")
{
    const HostCopy blocks = DrawsThroughCapture(false);
    const HostCopy fields = DrawsThroughCapture(true);
    REQUIRE(blocks.atDraws.size() == 256);
    REQUIRE(fields.atDraws.size() == blocks.atDraws.size());
    for (size_t i = 0; i < blocks.atDraws.size(); ++i)
    {
        INFO("draw " << i);
        CHECK(fields.atDraws[i] == blocks.atDraws[i]);
    }
    // Without the deltas every write goes whole; with them, the writes over bytes the host holds go as patches.
    CHECK(blocks.patches == 0);
    CHECK(fields.patches > 200);
    CHECK(fields.patchRuns < fields.patches);  // a write of the same bytes is a patch of no run
}

TEST_CASE("Stream: a reader that does not hold the pool bytes refuses a DPAT")
{
    cap::Writer  w;
    const size_t s = w.Begin(cap::kChunkDataPatch);
    w.PutRecord(cap::DataRecord{ 1, 0, 16, 1, cap::kDataWritten });
    w.Put32(0);
    w.End(s);
    cap::StreamSink  plain;
    cap::StreamState st;
    cap::ChunkHeader ch{};
    std::memcpy(&ch, w.Bytes().data(), sizeof ch);
    bool        end = false;
    std::string err;
    CHECK_FALSE(cap::ReadChunk(ch, w.Bytes().data() + sizeof ch, st, plain, end, &err));
    CHECK(err.find("DPAT") != std::string::npos);

    // A run outside its range is refused.
    const uint8_t runs[12]  = { 12, 0, 0, 0, 8, 0, 0, 0, 1, 2, 3, 4 };
    uint8_t       range[16] = {};
    CHECK_FALSE(cap::ApplyDataPatch(cap::DataRecord{ 1, 0, 16, 1, 0 }, 1, runs, sizeof runs, range));
}

// The client's start calls DeviceSetFormat twice and the switch's DeviceSetFormat ends with SceneBegin: a scene begun
// again with no present between. The host must end the first frame with the same device state and render states as
// when the scene is begun once (the first scene's bytes must not be dropped while the capture takes them as sent, or
// the login screen is drawn black).
TEST_CASE("GxCapture direct mode: a scene begun again without a present keeps what it wrote")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    auto run = [](bool twice, HostBook& host) {
        std::vector<uint8_t> dev(0x3EA4, 0);
        auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
        auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
        writeF(0x174 + 8, 1080.0f);
        writeF(0x174 + 12, 1920.0f);
        write32(0x1B4, 1);
        write32(0xF68, 7);
        writeF(0xF70 + 4, 1.0f);
        writeF(0xF70 + 12, 1.0f);
        writeF(0xF70 + 20, 1.0f);
        std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
        for (uint32_t i = 0; i < cap::kRenderStates; ++i)
            if (!cap::IsObjectState(i)) std::memcpy(rs.data() + i * 0x18, &i, 4);  // every render state not zero
        write32(0x28F0, cap::kRenderStates);
        write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

        std::vector<uint8_t> bytes;
        auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
            auto* b = static_cast<std::vector<uint8_t>*>(u);
            b->insert(b->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
            return true;
        };
        auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &bytes));
        gxcap::SceneBegin(dev.data());              // DeviceSetFormat, first call
        if (twice) gxcap::SceneBegin(dev.data());   // the second call, no present between
        gxcap::Clear(dev.data(), 1u, 0xFF000000u);
        gxcap::Present(dev.data(), 0);
        gxcap::StopLiveMirror();
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);
        cap::StreamState st;
        host.Read(bytes, st);
    };
    HostBook once, twice;
    run(false, once);
    run(true, twice);
    CHECK(std::memcmp(&once.state, &twice.state, sizeof once.state) == 0);
    CHECK(std::memcmp(once.states, twice.states, sizeof once.states) == 0);
    cap::DeviceState none{};
    CHECK(std::memcmp(&once.state, &none, sizeof none) != 0);  // the state did reach the host
}

// A texture's texels written once, from the callback into the block they are sent from; a level of 32 KiB or more
// goes from that block straight into the stream. The host reads the same chunks as if the whole chunk went through
// the writer: every level's texels in place (a callback stride wider than the packed rows), the chunk's
// padding (16-bit texels, an odd width), the chunks around it in order, and the bytes counted as texture bytes.
namespace
{
    constexpr uint32_t kBigW = 257, kBigH = 257, kBigStride = 520;  // 16-bit texels: 514 bytes a row, packed
    std::vector<uint8_t> g_bigMip0, g_bigMip1;
    uint8_t              g_bigSeed = 0;
    uint8_t BigTexel(uint32_t mip, uint32_t row, uint32_t col) { return static_cast<uint8_t>(row * 7u + col * 13u + mip * 31u + g_bigSeed); }
    void    FillBig()
    {
        g_bigMip0.assign(static_cast<size_t>(kBigStride) * kBigH, 0xCD);  // the stride's tail is not the texture's
        for (uint32_t r = 0; r < kBigH; ++r)
            for (uint32_t c = 0; c < kBigW * 2; ++c) g_bigMip0[r * kBigStride + c] = BigTexel(0, r, c);
        g_bigMip1.resize(256u * 128u);
        for (uint32_t r = 0; r < 128; ++r)
            for (uint32_t c = 0; c < 256; ++c) g_bigMip1[r * 256 + c] = BigTexel(1, r, c);
    }
    void __cdecl BigCallback(uint32_t command, uint32_t, uint32_t, uint32_t, uint32_t mip, void*, uint32_t* stride, const void** texels)
    {
        if (command != 1) return;
        *stride = mip == 0 ? kBigStride : 256u;
        *texels = mip == 0 ? g_bigMip0.data() : g_bigMip1.data();
    }
    void BigMipRange(const void* texture, uint32_t* w, uint32_t* h, uint32_t* baseMip, uint32_t* mipEnd)
    {
        std::memcpy(w, static_cast<const uint8_t*>(texture) + 0x14, 4);
        std::memcpy(h, static_cast<const uint8_t*>(texture) + 0x18, 4);
        *baseMip = 0;
        *mipEnd  = (*w == kBigW) ? 2u : 1u;
    }
}

TEST_CASE("GxCapture direct mode: texels leave from their block, large levels go straight into the stream")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    auto makeTex = [](std::vector<uint8_t>& t, uint32_t w, uint32_t h, uint32_t fmt, uint32_t cb) {
        t.assign(0x60, 0);
        const uint32_t flags = 0x201;
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x28, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
        std::memcpy(t.data() + 0x34, &cb, 4);
    };
    std::vector<uint8_t> big, small;
    makeTex(big, kBigW, kBigH, 3, reinterpret_cast<uint32_t>(&BigCallback));  // format 3: 16 bits a texel
    makeTex(small, 4, 4, 2, reinterpret_cast<uint32_t>(&TexCallback));
    const uint32_t bigAddr = reinterpret_cast<uint32_t>(big.data()), smallAddr = reinterpret_cast<uint32_t>(small.data());
    std::memcpy(rs.data() + cap::kFirstTextureState * 0x18, &bigAddr, 4);
    std::memcpy(rs.data() + (cap::kFirstTextureState + 1) * 0x18, &smallAddr, 4);

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes, &BigMipRange };
    gxcap::SetFormatTables(&tables);
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    gxcap::TakeFrameCosts();
    (void)gxcap::TakeUploadsByCallback();

    // Frame 1: the big texture updated (kept until its bind), the small one read at its bind. Frame 2: the big one
    // updated twice before its bind (the first block given back), with other texels.
    uint32_t batch[4] = { 3, 0, 3, 0 };
    uint64_t textureBytes = 0;
    for (int frame = 0; frame < 2; ++frame)
    {
        gxcap::SceneBegin(dev.data());
        g_bigSeed = static_cast<uint8_t>(frame * 50);
        FillBig();
        gxcap::TexUploadDirect(dev.data(), big.data());
        if (frame == 1)
        {
            g_bigSeed = 99;
            FillBig();
            gxcap::TexUploadDirect(dev.data(), big.data());
        }
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Draw(dev.data(), batch, 0);
        gxcap::Present(dev.data(), 0);
        textureBytes += gxcap::TakeFrameCosts().textureBytes;
    }
    const std::string texels = gxcap::TakeUploadsByCallback();
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);
    INFO(texels);
    CHECK(texels.find("MiB straight from their block") != std::string::npos);
    CHECK(texels.find("of which 0.0 MiB straight") == std::string::npos);

    struct Book : cap::StreamSink
    {
        std::vector<std::pair<cap::TextureRecord, std::vector<std::vector<uint8_t>>>> textures;
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>& l) override
        {
            std::vector<std::vector<uint8_t>> levels;
            for (const auto& v : l) levels.emplace_back(v.bytes, v.bytes + v.header.size);
            textures.push_back({ r, std::move(levels) });
            return true;
        }
    } book;
    cap::StreamState st;
    size_t           at = 0, tex = 0, draws = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        if (ch.id == cap::kChunkTexture) tex += sizeof ch + ((ch.size + 3u) & ~3u);
        if (ch.id == cap::kChunkDraw) ++draws;
        at += sizeof ch;
        INFO("chunk " << ch.id << " at " << at);
        REQUIRE(at + ch.size <= live.size());
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, book, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    CHECK(at == live.size());
    CHECK(draws == 4);
    CHECK(textureBytes == tex);
    // Frame 1: big then small (stage order); frame 2: big only (the small one is still with the host).
    REQUIRE(book.textures.size() == 3);
    for (size_t i : { size_t(0), size_t(2) })
    {
        const auto& entry  = book.textures[i];
        const auto& levels = entry.second;
        CHECK(entry.first.id == bigAddr);
        CHECK(entry.first.format == 3);
        REQUIRE(entry.first.levels == 2);
        REQUIRE(levels.size() == 2);
        REQUIRE(levels[0].size() == kBigW * 2u * kBigH);
        REQUIRE(levels[1].size() == 256u * 128u);
        g_bigSeed = i == 0 ? 0 : 99;
        bool same = true;
        for (uint32_t r = 0; r < kBigH && same; ++r)
            for (uint32_t c = 0; c < kBigW * 2; ++c) same = same && levels[0][r * kBigW * 2 + c] == BigTexel(0, r, c);
        for (uint32_t r = 0; r < 128 && same; ++r)
            for (uint32_t c = 0; c < 256; ++c) same = same && levels[1][r * 256 + c] == BigTexel(1, r, c);
        CHECK(same);
    }
    CHECK(book.textures[1].first.id == smallAddr);
    REQUIRE(book.textures[1].second.size() == 1);
    CHECK(book.textures[1].second[0].size() == 64);
}

// A native pass asked for through wxl.gxnative goes into the live stream at the point of the call, after the
// draw before it and after the textures it reads and writes (sent as a draw sends its own), and nothing is written when
// it is refused.
TEST_CASE("GxCapture direct mode: a native pass goes into the stream in its place, after its textures")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

    auto makeTex = [](std::vector<uint8_t>& t, uint32_t flags) {
        t.assign(0x60, 0);
        const uint32_t w = 4, h = 4, fmt = 2, cb = reinterpret_cast<uint32_t>(&TexCallback);
        std::memcpy(t.data() + 0x14, &w, 4);
        std::memcpy(t.data() + 0x18, &h, 4);
        std::memcpy(t.data() + 0x24, &fmt, 4);
        std::memcpy(t.data() + 0x28, &fmt, 4);
        std::memcpy(t.data() + 0x2C, &flags, 4);
        std::memcpy(t.data() + 0x34, &cb, 4);
    };
    std::vector<uint8_t> lut, target;
    makeTex(lut, 0x201);
    makeTex(target, 0x281);  // a render target (bit 7)

    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};
    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);

    const float          params[4] = { 1.0f, 0.5f, 0.25f, 0.0f };
    gxcap::NativeInputRef input{ cap::kNativeInputGxTexture, cap::kNativeSamplerLinearClamp, lut.data() };
    const char*          why = nullptr;

    // Not the switch's live stream: refused.
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK(std::string(why) == "not the switch's live stream");

    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK(std::string(why).starts_with("outside a frame"));
    (void)gxcap::TakeNativePassCounts();

    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    const size_t beforeBad = live.size();
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "../grade", nullptr, 0, nullptr, 0, nullptr, nullptr, why));
    CHECK_FALSE(gxcap::NativePass(dev.data(), 0, "wxl-test/dummy", params, sizeof params, &input, 1, nullptr, lut.data(), why));
    CHECK(std::string(why) == "target not a render target (CGxTexFlags bit 7)");
    CHECK(live.size() == beforeBad);
    REQUIRE_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-test/dummy", params, sizeof params, &input, 1, nullptr,
                                      target.data(), why),
                    (why ? why : ""));
    gxcap::Draw(dev.data(), batch, 0);
    gxcap::Present(dev.data(), 0);
    const auto counts = gxcap::TakeNativePassCounts();
    CHECK(counts.written == 1);
    CHECK(counts.refused == 2);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    // The order the host reads: draw, the pass's textures, the pass, the next draw.
    struct Order final : cap::StreamSink
    {
        std::vector<std::string> seen;
        cap::NativePassRecord    record{};
        cap::NativePassInput     input{};
        std::vector<uint8_t>     params;
        std::string              name;
        bool OnDraw(const cap::DrawRecord&) override { seen.push_back("draw"); return true; }
        bool OnTexture(const cap::TextureRecord& r, const std::vector<cap::TextureLevelView>&) override
        {
            seen.push_back("tex " + std::to_string(r.id));
            return true;
        }
        bool OnNativePass(const cap::NativePassView& v) override
        {
            seen.push_back("pass");
            record = v.record;
            input  = v.inputs[0];
            params.assign(v.params, v.params + v.record.paramBytes);
            name = std::string(v.name);
            return true;
        }
        bool OnNativePassRefused(uint32_t, std::string_view why) override
        {
            seen.push_back("refused " + std::string(why));
            return true;
        }
    } order;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, order, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    const std::string lutId = std::to_string(reinterpret_cast<uint32_t>(lut.data()));
    const std::string rtId  = std::to_string(reinterpret_cast<uint32_t>(target.data()));
    const std::vector<std::string> expected = { "draw", "tex " + lutId, "tex " + rtId, "pass", "draw" };
    CHECK(order.seen == expected);
    CHECK(order.name == "wxl-test/dummy");
    CHECK(order.record.flags == cap::kNativePassReadsScene);
    CHECK(order.record.target == reinterpret_cast<uint32_t>(target.data()));
    CHECK(order.input.id == reinterpret_cast<uint32_t>(lut.data()));
    REQUIRE(order.params.size() == sizeof params);
    CHECK(std::memcmp(order.params.data(), params, sizeof params) == 0);
}

TEST_CASE("GxCapture direct mode: the frame block and the entries named by a string go into the stream")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    std::vector<uint8_t> dev(0x3EA4, 0);
    auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
    auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
    writeF(0x174 + 8, 128.0f);
    writeF(0x174 + 12, 256.0f);
    write32(0x1B4, 1);
    std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
    write32(0x28F0, cap::kRenderStates);
    write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));
    std::vector<uint8_t> live;
    auto writeFn = [](void* u, const void* d, uint32_t n) -> bool {
        auto* l = static_cast<std::vector<uint8_t>*>(u);
        l->insert(l->end(), static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
        return true;
    };
    auto endFn = [](void*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {};

    cap::NativeFrameRecord frame{};
    frame.abi     = cap::kNativeFrameAbi;
    frame.event   = cap::kNativeFrameWorldBegin;
    frame.flags   = cap::kNativeFrameWorld;
    frame.seconds = 3601.5;
    frame.view[0] = frame.view[5] = frame.view[10] = frame.view[15] = 1.0f;
    frame.projection[0] = frame.projection[5] = frame.projection[11] = 1.0f;
    frame.projection[10] = 1.000286f;
    frame.projection[14] = -0.2001f;
    const float viewport[6] = { 0, 1, 0, 1, 0, 0.94f };
    std::memcpy(frame.viewport, viewport, sizeof viewport);

    static const uint32_t kDepth[13] = { 0, 32, 32, 16, 16, 16, 4, 8, 8, 16, 32, 32, 32 };
    static const uint32_t kBlock[13] = { 1, 1, 1, 1, 1, 1, 4, 4, 4, 1, 1, 1, 1 };
    static const uint32_t kBytes[13] = { 0, 4, 4, 2, 2, 2, 8, 16, 16, 2, 4, 4, 4 };
    gxcap::FormatTables tables{ kDepth, kBlock, kBytes };
    gxcap::SetFormatTables(&tables);
    const char* why = nullptr;
    gxcap::SetDirectMode(true);
    REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));
    uint32_t batch[4] = { 3, 0, 3, 0 };
    gxcap::SceneBegin(dev.data());
    gxcap::Draw(dev.data(), batch, 0);
    REQUIRE_MESSAGE(gxcap::NativeFrame(&frame, sizeof frame, why), (why ? why : ""));
    cap::NativeFrameRecord bad = frame;
    bad.viewport[5] = 2.0f;
    CHECK_FALSE(gxcap::NativeFrame(&bad, sizeof bad, why));
    gxcap::NativeInputRef inputs[3];
    inputs[0] = { cap::kNativeInputFile, cap::kNativeSamplerLinearWrap, nullptr, 0, "world/maps/2863/2863_mist_ground.ktx2" };
    inputs[1] = { cap::kNativeInputSharedVolume, cap::kNativeSamplerStorage, nullptr, 0x1234u, "wxl-modern-adt:2" };
    inputs[2] = { cap::kNativeInputFile, cap::kNativeSamplerLinearWrap, nullptr, 0, "World/Bad.ktx2" };
    const int32_t one[4] = { 1, 1, 1, 0 };
    CHECK_FALSE(gxcap::NativePass(dev.data(), cap::kNativePassCompute, "wxl-mist/inject", nullptr, 0, inputs, 3, one,
                                  nullptr, why));
    CHECK(std::string(why) == "a file's path not made of segments of a-z 0-9 . _ - split by '/'");
    const int32_t groups[4] = { 4, 2, 1, 0 };
    REQUIRE_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassCompute | cap::kNativePassLinearDepth, "wxl-mist/inject", nullptr, 0, inputs, 2, groups,
                                      nullptr, why),
                    (why ? why : ""));
    gxcap::Present(dev.data(), 0);
    gxcap::StopLiveMirror();
    gxcap::SetDirectMode(false);
    gxcap::SetFormatTables(nullptr);

    struct Seen final : cap::StreamSink
    {
        std::vector<cap::NativeFrameRecord> frames;
        std::vector<std::string>            strings;
        cap::NativePassView                 pass{};
        uint64_t                            sharedId = 0;
        uint32_t                            passes = 0;
        bool OnNativeFrame(const cap::NativeFrameRecord& f) override
        {
            frames.push_back(f);
            return true;
        }
        bool OnNativePass(const cap::NativePassView& v) override
        {
            ++passes;
            for (uint32_t i = 0; i < v.record.inputCount; ++i) strings.emplace_back(v.strings[i]);
            sharedId = v.inputs[1].id;
            return true;
        }
    } seen;
    cap::StreamState st;
    size_t           at  = 0;
    bool             end = false;
    while (at + sizeof(cap::ChunkHeader) <= live.size())
    {
        cap::ChunkHeader ch{};
        std::memcpy(&ch, live.data() + at, sizeof ch);
        at += sizeof ch;
        std::string err;
        REQUIRE(cap::ReadChunk(ch, live.data() + at, st, seen, end, &err));
        at += (ch.size + 3u) & ~3u;
    }
    REQUIRE(seen.frames.size() == 1);
    CHECK(seen.frames[0].seconds == 3601.5);
    CHECK(seen.frames[0].viewport[5] == 0.94f);
    CHECK(seen.passes == 1);
    REQUIRE(seen.strings.size() == 2);
    CHECK(seen.strings[0] == "world/maps/2863/2863_mist_ground.ktx2");
    CHECK(seen.strings[1] == "wxl-modern-adt:2");
    CHECK((seen.sharedId >> 32) == 0x1234u);
}

TEST_CASE("NativeM2 delta filter: epsilon transform jitter suppression and steady-rate M2AN throttling")
{
    namespace nmd = wxl::vulkan::extension::gx::nativem2::detail;

    // 1. Epsilon transform delta filter.
    cap::NativeM2InstanceRecord base{};
    base.slotId       = 7u;
    base.modelKey     = 0x123456789ABCDEF0ull;
    base.diffuseScale = 240u;
    base.fadeAlpha    = 255u;
    base.worldRow0[0] = 1.0f; base.worldRow0[3] = 100.0f;
    base.worldRow1[1] = 1.0f; base.worldRow1[3] = -50.0f;
    base.worldRow2[2] = 1.0f; base.worldRow2[3] = 12.5f;

    nmd::TransformSnapshot snap{};
    nmd::StoreTransformSnapshot(snap, base);

    cap::NativeM2InstanceRecord jittered = base;
    jittered.worldRow0[0] += 5.0e-5f; // <= 1e-4 rotation noise
    jittered.worldRow1[2] -= 8.0e-5f;
    jittered.worldRow0[3] += 3.0e-4f; // <= 5e-4 translation noise (0.3 mm)
    jittered.worldRow2[3] -= 4.0e-4f;
    CHECK(nmd::IsTransformWithinEpsilon(snap, jittered));

    cap::NativeM2InstanceRecord moved = base;
    moved.worldRow0[3] += 6.0e-4f; // > 0.5 mm -> must upsert
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, moved));

    cap::NativeM2InstanceRecord rotated = base;
    rotated.worldRow0[1] += 2.0e-4f; // > 1e-4 -> must upsert
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, rotated));

    cap::NativeM2InstanceRecord faded = base;
    faded.fadeAlpha = 200u;
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, faded));

    cap::NativeM2InstanceRecord nanRec = base;
    nanRec.worldRow0[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(nmd::IsTransformWithinEpsilon(snap, nanRec));

    // 2. Steady-rate M2AN delta predictor.
    nmd::SteadyAnimTracker tracker{};
    uint32_t               emittedCount = 0u;
    uint32_t               steadyEmits  = 0u;
    for (uint32_t f = 0u; f < 100u; ++f)
    {
        cap::NativeM2AnimRecord rec{};
        rec.slotId   = 7u;
        rec.seqIndex = 4u;
        rec.timeMs   = f * 16u;
        rec.flags    = cap::kNativeM2AnimUseCustomTime;
        if (nmd::FilterAnimRecord(tracker, 1000u + f * 16u, rec))
        {
            ++emittedCount;
            if ((rec.flags & cap::kNativeM2AnimSteadyRate) != 0u)
            {
                ++steadyEmits;
            }
        }
    }
    // Frames 0, 1 (confirm), and 2 (enter steady-rate) emit; frames 3..99 are throttled.
    CHECK(emittedCount == 3u);
    CHECK(steadyEmits == 1u);

    // Same-frame pass 1 (sceneDelta == 0) must not emit a duplicate M2AN.
    {
        cap::NativeM2AnimRecord pass1{};
        pass1.slotId   = 7u;
        pass1.seqIndex = 4u;
        pass1.timeMs   = 99u * 16u;
        pass1.flags    = cap::kNativeM2AnimUseCustomTime;
        CHECK_FALSE(nmd::FilterAnimRecord(tracker, 1000u + 99u * 16u, pass1));
    }

    // Immediate pause (death/chest clamp): scene advances by 16 ms while timeMs stops advancing.
    {
        cap::NativeM2AnimRecord paused{};
        paused.slotId   = 7u;
        paused.seqIndex = 4u;
        paused.timeMs   = 99u * 16u;
        paused.flags    = cap::kNativeM2AnimUseCustomTime;
        REQUIRE(nmd::FilterAnimRecord(tracker, 1000u + 100u * 16u, paused));
        CHECK((paused.flags & cap::kNativeM2AnimSteadyRate) == 0u);
    }

    // Subsequent paused frames must be skipped.
    {
        cap::NativeM2AnimRecord paused2{};
        paused2.slotId   = 7u;
        paused2.seqIndex = 4u;
        paused2.timeMs   = 99u * 16u;
        paused2.flags    = cap::kNativeM2AnimUseCustomTime;
        CHECK_FALSE(nmd::FilterAnimRecord(tracker, 1000u + 101u * 16u, paused2));
    }

    // Sequence loop wrap (timeMs jumps back to 6 ms) must emit immediately without steady flag.
    {
        cap::NativeM2AnimRecord wrapped{};
        wrapped.slotId   = 7u;
        wrapped.seqIndex = 4u;
        wrapped.timeMs   = 6u;
        wrapped.flags    = cap::kNativeM2AnimUseCustomTime;
        REQUIRE(nmd::FilterAnimRecord(tracker, 1000u + 102u * 16u, wrapped));
        CHECK((wrapped.flags & cap::kNativeM2AnimSteadyRate) == 0u);
    }
}
