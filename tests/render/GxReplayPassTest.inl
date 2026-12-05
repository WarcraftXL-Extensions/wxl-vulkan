// Part of GxReplayTest.cpp: native pixel and compute passes on a known image, and volumes kept from frame
// to frame.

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
