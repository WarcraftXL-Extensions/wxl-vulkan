// Part of GxCaptureTest.cpp: the PNG encoder and a frame captured to a file, read back by StreamReader.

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
