// Part of NativeSceneTest.cpp: files read by the engine and a volume shared between extensions, as inputs
// of native passes.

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
