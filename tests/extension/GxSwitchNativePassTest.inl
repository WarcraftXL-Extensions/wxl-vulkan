// SPDX-License-Identifier: GPL-3.0-or-later
// Part of GxSwitchTest.cpp: native passes from the terminal's capture through the stream to the engine, which runs
// the valid one, skips the missing program and refuses the malformed chunk.

// Native passes from end to end. The terminal's capture (its live mode, as the switch runs it, on a
// fake client device) writes a frame with a clear and two native passes into the stream; a malformed pass chunk goes
// in too. The real engine renders the frame: the pass whose program does not exist is skipped, the other
// (wxl-host/identity, tint 0.6, 1, 1) is run, the malformed chunk refused, none stops the stream; the image
// is the clear's tinted: (0x33 x 0.6, 0x66, 0xCC) = (30.6, 102, 204) -> 0x1F66CC; the engine's log says all three.
TEST_CASE("switch: native passes go from the terminal's capture through the stream to the engine, which runs them")
{
    namespace gxcap = wxl::vulkan::extension::gx::capture;
    constexpr uint32_t kWidth = 256, kHeight = 128;
    std::string        error;
    std::vector<uint32_t> image;
    {
        Run run;
        REQUIRE_MESSAGE(run.Launch(error), error);
        if (!run.display.Start(nullptr, kWidth, kHeight, error))
        {
            if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
            {
                MESSAGE("skipped: " << run.display.Gpu().line);
                return;
            }
            FAIL(error);
        }

        // The client's device as the capture reads it (offsets of capture/ClientLayout.hpp, as wxl-vulkan-gx-capture-x86's).
        std::vector<uint8_t> dev(0x3EA4, 0);
        auto write32 = [&](uint32_t off, uint32_t v) { std::memcpy(dev.data() + off, &v, 4); };
        auto writeF  = [&](uint32_t off, float v) { std::memcpy(dev.data() + off, &v, 4); };
        writeF(0x174 + 8, static_cast<float>(kHeight));
        writeF(0x174 + 12, static_cast<float>(kWidth));
        write32(0x1B4, 1);
        write32(0xF68, 7);
        writeF(0xF70 + 4, 1.0f);
        writeF(0xF70 + 12, 1.0f);
        writeF(0xF70 + 20, 1.0f);
        std::vector<uint8_t> rs(cap::kRenderStates * 0x18, 0);
        write32(0x28F0, cap::kRenderStates);
        write32(0x28F4, reinterpret_cast<uint32_t>(rs.data()));

        struct Live
        {
            sw::SwitchDisplay* display = nullptr;
            uint32_t           frame   = 0;
        } live{ &run.display };
        auto writeFn = [](void* u, const void* d, uint32_t n) -> bool { return static_cast<Live*>(u)->display->Write(d, n); };
        auto endFn   = [](void* u, uint32_t f, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t) {
            auto* l  = static_cast<Live*>(u);
            l->frame = f;
            l->display->Submitted(f);
        };
        static const uint32_t kZero[13] = {};
        gxcap::FormatTables   tables{ kZero, kZero, kZero };
        gxcap::SetFormatTables(&tables);
        gxcap::SetDirectMode(true);
        REQUIRE(gxcap::StartLiveMirror(writeFn, endFn, &live));

        // A malformed pass first (a record of another layout): the engine must refuse it and read on.
        {
            cap::NativePassRecord bad{};
            bad.abi       = cap::kNativePassAbi + 7;
            bad.nameBytes = 4;
            cap::Writer out;
            cap::WriteNativePass(out, bad, nullptr, nullptr, "oops");
            REQUIRE(run.display.Write(out.Bytes().data(), static_cast<uint32_t>(out.Bytes().size())));
        }
        gxcap::SceneBegin(dev.data());
        gxcap::Target(dev.data(), 0, nullptr, 0);
        gxcap::Clear(dev.data(), 1, 0xFF3366CCu);
        const uint32_t params[4] = { 1, 2, 3, 4 };
        const char*    why       = nullptr;
        CHECK_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-test/dummy", params, sizeof params, nullptr, 0, nullptr,
                                        nullptr, why),
                      (why ? why : ""));
        const float tint[4] = { 0.6f, 1.0f, 1.0f, 1.0f };
        CHECK_MESSAGE(gxcap::NativePass(dev.data(), cap::kNativePassReadsScene, "wxl-host/identity", tint, sizeof tint, nullptr, 0,
                                        nullptr, nullptr, why),
                      (why ? why : ""));
        gxcap::Present(dev.data(), 0);
        REQUIRE(live.frame > 0);
        REQUIRE_MESSAGE(run.display.ReadBack(live.frame, 0, image, error), error);
        gxcap::StopLiveMirror();
        gxcap::SetDirectMode(false);
        gxcap::SetFormatTables(nullptr);
        run.display.Stop();
    }  // the engine stopped: its log is whole

    // The missing program skipped, identity run: every pixel is the clear's tinted (at most 1 apart on a channel).
    REQUIRE(image.size() == static_cast<size_t>(kWidth) * kHeight);
    size_t tinted = 0;
    for (uint32_t px : image)
    {
        const int r = static_cast<int>((px >> 16) & 0xFF), g = static_cast<int>((px >> 8) & 0xFF), b = static_cast<int>(px & 0xFF);
        tinted += std::abs(r - 0x1F) <= 1 && std::abs(g - 0x66) <= 1 && std::abs(b - 0xCC) <= 1;
    }
    CHECK_MESSAGE(tinted == image.size(), "first pixel 0x" << std::hex << image.front());

    std::ifstream     in(std::filesystem::path(g_engineLog.empty() ? TempFile(L"wxl-host-gx-switch-test-engine.log") : g_engineLog));
    const std::string log((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(log.find("native pass wxl-test/dummy received") != std::string::npos);
    CHECK(log.find("native pass wxl-test/dummy skipped: its program is missing") != std::string::npos);
    CHECK(log.find("native pass wxl-host/identity received") != std::string::npos);
    CHECK(log.find("native pass refused (") != std::string::npos);
    CHECK(log.find("unknown record version (abi)") != std::string::npos);
    CHECK(log.find("native passes 2 (run 1, skipped 1; refused 1)") != std::string::npos);
    CHECK(log.find("native passes (Render.SwitchNativePasses): offered by the terminal") != std::string::npos);
    for (const char* key : { "native pass wxl-test/dummy skipped", "native pass wxl-host/identity received", "native pass refused (",
                             "native passes 2 (", "native shader 'wxl-host/identity'" })
    {
        const size_t at = log.find(key);
        if (at == std::string::npos) continue;
        const size_t lineStart = log.rfind('\n', at), lineEnd = log.find('\n', at);
        std::printf("engine: %s\n", log.substr(lineStart == std::string::npos ? 0 : lineStart + 1, lineEnd - lineStart - 1).c_str());
    }
}
