// Part of NativeVolumetricTest.cpp: the volumetric fog's native passes against their CPU twin.

TEST_CASE("native passes: wxl-modern-adt's volumetric fog, its plain wall, gives its CPU twin's pixels (fog/VolumetricFog.cpp)")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_gpu_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const Case cases[] = {
        { "200 yards inside the frontier, looking out at it, level", 0.0f, 0.0f, true },
        { "the same, turned 30 degrees and looking 12 degrees up", 0.5236f, 0.2094f, true },
        { "the same, turned -40 degrees and looking 15 degrees down", -0.698f, -0.2618f, true },
#ifdef WXL_HOST_VFOG_SOURCES
        { "a VFOG box, a VFOG ellipsoid and a liquid fog ahead, plain, with the wall", -0.2f, -0.1f, true, 2 },
        { "the same lit (ambient, the sun by retail's phase), turned 10 degrees, looking 6 degrees down", 0.1745f, -0.1047f, true, 1 },
        { "the same lit without the wall, looking 15 degrees down", -0.35f, -0.2618f, true, 1, false },
        { "the debug view (the wall red, a VFOG green, a liquid fog blue)", -0.2f, -0.1f, true, 3 },
#endif
    };
    const char* keep  = std::getenv("WXL_HOST_VFOG_SHOTS");
    int         index = 0;
    for (const Case& c : cases) {
        const Scene       sc   = Make(c, 128, 128);
        const std::string name = "vfog" + std::to_string(index++);
        const std::string path = (dir / (name + ".gxcap")).string();
        REQUIRE(WriteFile(path, Capture(128, 128, 4, sc, true)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        if (keep && *keep) {
            std::filesystem::create_directories(keep, ec);
            opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        }
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO(std::string(c.what), ": ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePasses == 4);
        CHECK(rep.nativePassesRun == 4);
        REQUIRE(rep.hasReference);
        MESSAGE(std::string(c.what), " (froxels ", sc.grid.x, " x ", sc.grid.y, " x ", sc.grid.z, "): ", rep.diffPixels,
                " pixels more than 2/255 apart, at most ", rep.maxChannelDiff, " on a channel; the wall moves ", g_moved,
                " of the 16384 pixels by more than 2/255");
        CHECK(g_moved > 2048);
        CHECK(rep.maxChannelDiff <= 2);
        CHECK(rep.diffPixels == 0);
    }

    // The cost on a frame of the game's size, the wall as shipped (its noise and light), 30 steady frames; then with the
    // other sources as shipped (their noise and light), and without the wall.
    struct Cost {
        bool plain;
        int  sources;
        bool wall;
        const char* look;
    };
    const Cost costs[] = {
        { false, 0, true, ", the wall as shipped:" },
        { true, 0, true, ", the plain wall:" },
#ifdef WXL_HOST_VFOG_SOURCES
        { false, 1, true, ", the wall and the other sources as shipped (2 VFOG, a liquid fog):" },
        { false, 1, false, ", the other sources as shipped without the wall:" },
        { false, 4, true, ", Quillgrave's town (its 16 nearest VFOG, 24 liquid fogs, the wall), as shipped:" },
#endif
    };
    int costIndex = 0;
    for (const Cost& k : costs) {
        Case c = { "1920x1080", 0.3f, 0.05f, k.plain };
        c.sources = k.sources, c.wall = k.wall, c.noise = true;
        const bool        plain = k.plain;
        const Scene       sc    = Make(c, 1920, 1080);
        const std::string path  = (dir / ("vfog-1080-" + std::to_string(costIndex++) + ".gxcap")).string();
        (void)plain;
        REQUIRE(WriteFile(path, Capture(1920, 1080, 40, sc, false)));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        opt.validation       = false;
        opt.repeat           = 30;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        REQUIRE(rep.ok);
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        MESSAGE("1920x1080, froxels ", sc.grid.x, " x ", sc.grid.y, " x ", sc.grid.z, std::string(k.look), notes);
    }
    std::filesystem::remove_all(dir, ec);
}

// The wall as the game sees it. The camera 100 yards inside the frontier on its east side, 7 yards above the ground there
// (165 yards above the sea), looking out at it level and 10 degrees up; the wall as shipped (its noise and light:
// RetailFogWallNative 1), over the sky alone and over the cells; alone, then (WXL_HOST_VFOG_SOURCES) with the 16 VFOG of 2863
// nearest the town as shipped (their noise and light). Their images go to WXL_HOST_VFOG_SHOTS (frontier<k>-vulkan.png): set
// one checkout's against another's. No twin here (lit, noised): the plain twin's share of the sky the wall hides, by rows of
// the image, is told for the same views.
TEST_CASE("native passes: the wall as the game sees it, 100 yards inside the frontier, with the VFOG and without")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_frontier_test";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const char* keep = std::getenv("WXL_HOST_VFOG_SHOTS");
    struct View {
        float pitch;
        bool  sky;
        bool  vfog;
    };
    const View views[] = { { 0.0f, true, false }, { 0.1745f, true, false }, { 0.0f, false, false },
#ifdef WXL_HOST_VFOG_SOURCES
                           { 0.0f, true, true },  { 0.1745f, true, true },  { 0.0f, false, true },
#endif
    };
    int index = 0;
    for (const View& view : views) {
        Case c = { "frontier", 0.0f, view.pitch, false };
        Scene sc = Make(c, 128, 128);
        sc.view.camera[0] = 3612.8f + 410.8f, sc.view.camera[1] = -104.6f, sc.view.camera[2] = 172.0f;
        uint32_t left = 0;
#ifdef WXL_HOST_VFOG_SOURCES
        if (view.vfog) {
            sc.sources = QuillgraveTown();
            sc.sources.liquids.clear();
            uint32_t out = 0;
            sc.params = vol::Make(sc.view, sc.look, sc.shape, sc.grid, left, &sc.sources, &out);
        } else
#endif
            sc.params = vol::Make(sc.view, sc.look, sc.shape, sc.grid, left);
        // The plain twin of the same view: the share of the sky hidden, row by row (every 16th row, the image's middle column).
        {
            Scene plain = sc;
            plain.look.noise = 0.0f, plain.look.light = 0.0f;
#ifdef WXL_HOST_VFOG_SOURCES
            if (view.vfog) {
                plain.sources.mode = 2;
                plain.sources.vfogNoise = 0.0f;
                uint32_t out = 0;
                plain.params = vol::Make(plain.view, plain.look, plain.shape, plain.grid, left, &plain.sources, &out);
            } else
#endif
                plain.params = vol::Make(plain.view, plain.look, plain.shape, plain.grid, left);
            const std::vector<float> volume = vol::PlainVolume(plain.params, plain.grid);
            std::string rows;
            for (uint32_t y = 0; y < 128; y += 16) {
                float fogged[4] = {};
                const bool any = vol::PlainPixel(plain.params, plain.grid, volume, 64.5f, y + 0.5f, 1.0f, fogged);
                char text[32];
                std::snprintf(text, sizeof text, " %u:%.2f", y, any ? fogged[3] : 0.0f);
                rows += text;
            }
            MESSAGE("frontier view ", index, " (pitch ", view.pitch, view.vfog ? ", with the VFOG" : ", the wall alone",
                    "): the plain twin's alpha over the sky by row (0 the top):", rows);
        }
        const std::string name = "frontier" + std::to_string(index++);
        const std::string path = (dir / (name + ".gxcap")).string();
        // Over the sky alone: every cell at the far plane.
        g_allSky = view.sky;
        std::vector<uint8_t> bytes = Capture(128, 128, 4, sc, false);
        g_allSky = false;
        REQUIRE(WriteFile(path, bytes));
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath = path;
        if (keep && *keep) {
            std::filesystem::create_directories(keep, ec);
            opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        }
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) {
            MESSAGE("No Vulkan 1.3 GPU on this machine");
            return;
        }
        INFO(name, ": ", rep.error);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
    }
    std::filesystem::remove_all(dir, ec);
}



#ifdef WXL_HOST_VFOG_HOOKS
// wxl.fog v3's hooks. Another extension's media all zeros, or a near layer that leaves everything, change nothing
// (<= 1/255); its media of 0.02 a yard thickens the fog everywhere; a red layer half over the scene turns it red.
TEST_CASE("native passes: wxl.fog v3's hooks, another extension's media in vfog_integrate_media and its near layer in vfog_apply")
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "wxl_host_native_volumetric_hooks_test";
    std::error_code             ec;
    std::filesystem::create_directories(dir, ec);
    const Case view = { "200 yards inside the frontier, looking out at it, level", 0.0f, 0.0f, true };
    const Scene sc = Make(view, 128, 128);
    std::vector<uint32_t> images[5];
    const char* keep = std::getenv("WXL_HOST_VFOG_SHOTS");
    for (int mode = 0; mode < 5; ++mode) {
        g_hook = mode;
        const std::string name = "hook" + std::to_string(mode);
        const std::string path = (dir / (name + ".gxcap")).string();
        REQUIRE(WriteFile(path, Capture(128, 128, 4, sc, false)));
        g_hook = 0;
        wxl::vulkan::render::GxReplayOptions opt;
        opt.capturePath      = path;
        if (keep && *keep) opt.outputPng = (std::filesystem::path(keep) / (name + "-vulkan.png")).string();
        opt.validation       = true;
        opt.halfPixelOffset  = false;
        opt.keepPixels       = true;
        opt.nativeExtensions = WXL_HOST_NATIVE_TEST_ROOT;
        const wxl::vulkan::render::GxReplayReport rep = wxl::vulkan::render::ReplayGxCapture(opt);
        if (!rep.ok && rep.error.find("no GPU") != std::string::npos) return;
        std::string notes;
        for (const std::string& note : rep.nativePassNotes) notes += "\n  " + note;
        INFO("hook mode ", mode, ": ", rep.error, notes);
        REQUIRE(rep.ok);
        CHECK(rep.validationMessages == 0);
        CHECK(rep.nativePassesRun == rep.nativePasses);
        CHECK(rep.nativePasses == (mode ? 5u : 4u));
        images[mode] = rep.pixels;
    }
    auto channel = [](uint32_t px, int c) { return static_cast<int>((px >> (8 * c)) & 0xFFu); };
    auto apart = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        int most = 0;
        for (size_t i = 0; i < a.size(); ++i)
            for (int c = 0; c < 3; ++c) most = std::max(most, std::abs(channel(a[i], c) - channel(b[i], c)));
        return most;
    };
    REQUIRE(images[0].size() == 128u * 128u);
    const int zeroMedia = apart(images[0], images[1]), noLayer = apart(images[0], images[3]);
    size_t thicker = 0, redder = 0;
    for (size_t i = 0; i < images[0].size(); ++i) {
        int moved = 0;
        for (int c = 0; c < 3; ++c) moved += std::abs(channel(images[2][i], c) - channel(images[0][i], c));
        thicker += moved > 6;
        redder += channel(images[4][i], 2) > channel(images[0][i], 2) + 20;
    }
    MESSAGE("hooks: media of zeros at most ", zeroMedia, " apart; a layer leaving all ", noLayer, " apart; media of 0.02 a yard moves ", thicker,
            " of the 16384 pixels; the red layer reddens ", redder);
    CHECK(zeroMedia <= 1);
    CHECK(noLayer <= 1);
    CHECK(thicker > 8192);
    CHECK(redder > 8192);
    std::filesystem::remove_all(dir, ec);
}
#endif
