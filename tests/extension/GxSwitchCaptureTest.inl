// SPDX-License-Identifier: GPL-3.0-or-later
// Part of GxSwitchTest.cpp: reference captures written into the stream as the client's frames, rendered by the
// engine into the shared images and compared with their D3D9 shot, then a resize and a new start in a second
// session; the bench options (--settle, --again, --repeat) run here.

namespace
{
    /// Writes `c` as frame `frame` into image `slot`.
    bool SendFrame(sw::SwitchDisplay& d, Capture& c, uint32_t frame, uint32_t slot)
    {
        std::string error;
        if (!c.Walk(error, [&](const uint8_t* bytes, uint32_t size) { return d.Write(bytes, size); })) return false;
        const auto tail = FrameTail(frame, d.Width(), d.Height(), slot, c.end);
        if (!d.Write(tail.data(), static_cast<uint32_t>(tail.size()))) return false;
        d.Submitted(frame);
        return true;
    }

    /// A steady frame of the same capture: what changes from frame to frame goes again (state, registers, buffers,
    /// stream and dynamic pool data, targets, clears, draws), what the host keeps does not (textures, shaders, pools,
    /// static pool data). Bench only: as the switch's own frames after its first.
    bool SendSteadyFrame(sw::SwitchDisplay& d, Capture& c, uint32_t frame, uint32_t slot, std::map<uint64_t, uint32_t>& usage)
    {
        std::string error;
        const bool  ok = c.Walk(error, [&](const uint8_t* bytes, uint32_t size) {
            cap::ChunkHeader h{};
            std::memcpy(&h, bytes, sizeof h);
            const uint8_t* body = bytes + sizeof h;
            if (h.id == cap::kChunkPool)
            {
                cap::PoolRecord r{};
                std::memcpy(&r, body, sizeof r);
                usage[r.id] = r.usage;
                return true;
            }
            if (h.id == cap::kChunkTexture || h.id == cap::kChunkShader) return true;
            if (h.id == cap::kChunkData)
            {
                cap::DataRecord r{};
                std::memcpy(&r, body, sizeof r);
                if (usage[r.pool] == 0) return true;
            }
            return d.Write(bytes, size);
        });
        if (!ok) return false;
        const auto tail = FrameTail(frame, d.Width(), d.Height(), slot, c.end);
        if (!d.Write(tail.data(), static_cast<uint32_t>(tail.size()))) return false;
        d.Submitted(frame);
        return true;
    }

    std::string Base(const std::wstring& capture)
    {
        // ...\captures\<stamp>\frame-000.gxcap -> <stamp>
        const size_t slash = capture.find_last_of(L"\\/");
        const std::wstring folder = slash == std::wstring::npos ? L"." : capture.substr(0, slash);
        const size_t up = folder.find_last_of(L"\\/");
        return Narrow(up == std::wstring::npos ? folder : folder.substr(up + 1));
    }
}

TEST_CASE("switch: the engine renders reference captures into the shared images")
{
    if (g_captures.empty())
    {
        MESSAGE("no capture given (WXL_HOST_TEST_GXCAP or --capture): the parity part of the switch is not run");
        return;
    }
    for (const std::wstring& path : g_captures)
    {
        Capture     c;
        std::string error;
        REQUIRE_MESSAGE(c.Load(path, error), error);
        // A keyframe of the switch has no D3D9 shot: the parity line is then left out (benches).
        const bool hasShot = c.shot.size() == static_cast<size_t>(c.width) * c.height;
        std::printf("capture %s: %ux%u, %u chunks, %u draws, %.1f MiB in the stream\n", Narrow(path).c_str(), c.width, c.height, c.chunks,
                    c.draws, c.streamBytes / 1048576.0);

        std::vector<uint32_t> image;
        {
        Run run;
        REQUIRE_MESSAGE(run.Launch(error), error);
        if (!run.display.Start(nullptr, c.width, c.height, error))
        {
            if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
            {
                MESSAGE("skipped: " << run.display.Gpu().line);
                return;
            }
            FAIL(error);
        }
        std::printf("  start %.1f ms on %s (keyed mutex %d)\n", run.display.StartMs(), run.display.Gpu().line.c_str(),
                    run.display.KeyedMutex() ? 1 : 0);

        // Bench: the time a session has in game before its first world frame (the login screen), for the
        // engine's work done at the session's start (the pipelines' warm-up).
        if (g_settleMs) Sleep(g_settleMs);
        LARGE_INTEGER f, t0, t1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&t0);
        REQUIRE(SendFrame(run.display, c, 1, 0));
        REQUIRE_MESSAGE(run.display.ReadBack(1, 0, image, error), error);
        QueryPerformanceCounter(&t1);
        if (hasShot)
        {
            const Parity p = Compare(image, c.shot);
            std::printf("  frame 1: %.0f ms from the first byte to the image; parity with D3D9: %.4f%% pixels > 2/255 (%u / %zu), max "
                        "%u/255, mean %.3f/255\n",
                        1000.0 * (t1.QuadPart - t0.QuadPart) / f.QuadPart, p.percent, p.over, image.size(), p.max, p.mean);
        }
        else
            std::printf("  frame 1: %.0f ms from the first byte to the image (no D3D9 shot in this capture)\n",
                        1000.0 * (t1.QuadPart - t0.QuadPart) / f.QuadPart);
        if (!g_out.empty())
        {
            const std::string png = Narrow(g_out) + "\\" + Base(path) + "-switch.png";
            CHECK(cap::WritePngBgra(png, c.width, c.height, image.data()));
            std::printf("  image: %s\n", png.c_str());
        }
        for (uint32_t k = 0; k < g_again; ++k)
        {
            if (g_settleMs) Sleep(g_settleMs);
            LARGE_INTEGER a0, a1;
            QueryPerformanceCounter(&a0);
            REQUIRE(SendFrame(run.display, c, 2 + k, (k + 1) & 1));
            std::vector<uint32_t> ignored;
            REQUIRE_MESSAGE(run.display.ReadBack(2 + k, (k + 1) & 1, ignored, error), error);
            QueryPerformanceCounter(&a1);
            std::printf("  whole frame again %u: %.0f ms from the first byte to the image\n", 2 + k,
                        1000.0 * (a1.QuadPart - a0.QuadPart) / f.QuadPart);
        }
        if (g_again) return;  // the bench's engine log is the one to read
        if (g_repeat)
        {
            // Bench: steady frames shown one after the other, as the device's ScenePresent does (same frame).
            std::map<uint64_t, uint32_t> usage;
            std::vector<double>          waits;
            LARGE_INTEGER                b0, b1;
            QueryPerformanceCounter(&b0);
            for (uint32_t k = 2; k <= g_repeat + 1; ++k)
            {
                LARGE_INTEGER s0, s1;
                QueryPerformanceCounter(&s0);
                REQUIRE(SendSteadyFrame(run.display, c, k, k & 1, usage));
                std::vector<uint32_t> ignored;
                REQUIRE_MESSAGE(run.display.ReadBack(k, k & 1, ignored, error), error);
                QueryPerformanceCounter(&s1);
                waits.push_back(1000.0 * (s1.QuadPart - s0.QuadPart) / f.QuadPart);
            }
            QueryPerformanceCounter(&b1);
            std::sort(waits.begin(), waits.end());
            std::printf("  %u steady frames: %.1f ms each from the first byte to the image read back (p50 %.1f, max %.1f)\n", g_repeat,
                        1000.0 * (b1.QuadPart - b0.QuadPart) / f.QuadPart / g_repeat, waits[waits.size() / 2], waits.back());
            return;  // the bench's engine log is the one to read: no second engine after it
        }
        // Not black: the frame has something drawn.
        size_t lit = 0;
        for (uint32_t px : image) lit += (px & 0xFFFFFF) > 0x080808;
        CHECK(lit > image.size() / 4);

        // A resize: the engine keeps its caches; the same frame drawn again at the new size must not fail.
        REQUIRE_MESSAGE(run.display.Resize(c.width / 2, c.height / 2, error), error);
        // The deltas of a capture start from an empty state: a second frame in the same session would apply them on
        // the first one's. The resize is checked on a frame of its own session below.
        run.display.Stop();
        }  // one engine at a time: the link's names are the process'

        Run again;
        REQUIRE_MESSAGE(again.Launch(error), error);
        REQUIRE_MESSAGE(again.display.Start(nullptr, c.width, c.height, error), error);
        REQUIRE_MESSAGE(again.display.Resize(c.width / 2, c.height / 2, error), error);
        REQUIRE_MESSAGE(again.display.Resize(c.width, c.height, error), error);
        REQUIRE(SendFrame(again.display, c, 1, 1));
        std::vector<uint32_t> second;
        REQUIRE_MESSAGE(again.display.ReadBack(1, 1, second, error), error);
        const Parity same = Compare(second, image);
        std::printf("  after two resizes, image 1: %.4f%% pixels differ from the first run's (max %u/255)\n", same.percent, same.max);
        CHECK(same.percent < 0.01);
    }
}
