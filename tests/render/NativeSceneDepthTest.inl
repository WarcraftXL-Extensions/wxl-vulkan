// Part of NativeSceneTest.cpp: the world's linear depth and its Hi-Z, and the frame before's depth and colour.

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
