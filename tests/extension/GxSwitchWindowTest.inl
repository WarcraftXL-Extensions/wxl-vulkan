// SPDX-License-Identifier: GPL-3.0-or-later
// Part of GxSwitchTest.cpp: the display on a window, its swap chain, the frames shown, the address space the
// display device costs this process, and the window detached then attached again.

/// Free address space of this (x86) process, in MiB: what the display device costs Wow.exe (design section 4.3).
double FreeMiB()
{
    double         free = 0;
    MEMORY_BASIC_INFORMATION info{};
    for (uintptr_t at = 0x10000; VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == sizeof info;)
    {
        if (info.State == MEM_FREE) free += static_cast<double>(info.RegionSize);
        const uintptr_t next = reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
        if (next <= at) break;
        at = next;
    }
    return free / 1048576.0;
}

TEST_CASE("switch: a window, its swap chain, a frame shown")
{
    Window      window(1920, 1080);
    Run         run;
    std::string error;
    REQUIRE_MESSAGE(run.Launch(error), error);
    const double freeBefore = FreeMiB();
    if (!run.display.Start(window.hwnd, 1920, 1080, error))
    {
        if (!run.display.Gpu().floorMet && !run.display.Gpu().line.empty())
        {
            MESSAGE("skipped: " << run.display.Gpu().line);
            return;
        }
        FAIL(error);
    }
    const double freeAfter = FreeMiB();
    std::printf("display device at 1920x1080 (D3D11, swap chain, two shared images): %.1f MiB of this x86 process' address space "
                "(free %.1f -> %.1f MiB); start %.1f ms\n",
                freeBefore - freeAfter, freeBefore, freeAfter, run.display.StartMs());
    // A frame with a clear only: the engine's backbuffer cleared to a colour, shown, read back.
    std::vector<uint8_t> clear;
    auto put = [&](const void* p, size_t n) { clear.insert(clear.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    cap::ChunkHeader target{ cap::kChunkTarget, 16 };
    const uint32_t   backbuffer[4] = { 0, 0, 0, 0 };  // buffer 0 (colour), plane 0, texture 0: the back buffer
    put(&target, sizeof target);
    put(backbuffer, sizeof backbuffer);
    cap::ChunkHeader c{ cap::kChunkClear, 8 };
    const uint32_t   words[2] = { 0x1u, 0xFF3366CCu };
    put(&c, sizeof c);
    put(words, sizeof words);
    REQUIRE(run.display.Write(clear.data(), static_cast<uint32_t>(clear.size())));
    const auto tail = FrameTail(1, 1920, 1080, 0, cap::EndRecord{});
    REQUIRE(run.display.Write(tail.data(), static_cast<uint32_t>(tail.size())));
    sw::ShowTimes    times;
    sw::DisplayProbe probe;  // the published image and the back buffer once copied, sampled
    REQUIRE_MESSAGE(run.display.Show(1, 0, 0, times, error, nullptr, &probe), error);
    INFO(probe.error);
    REQUIRE(probe.shared.valid);
    REQUIRE(probe.back.valid);
    // The clear 0xFF3366CC everywhere: (0x33 + 0x66 + 0xCC) / 3 = 119 in every texel of both.
    CHECK(probe.shared.count == 48u * 48u);
    CHECK(probe.shared.lit == probe.shared.count);
    CHECK(probe.shared.max == 119u);
    CHECK(probe.shared.mean == doctest::Approx(119.0));
    CHECK(probe.back.lit == probe.back.count);
    CHECK(probe.back.mean == doctest::Approx(probe.shared.mean));
    sw::SwapChainState swapChain;
    REQUIRE(run.display.QuerySwapChain(swapChain, true));
    std::printf("display probe: the engine's image mean %.1f, the back buffer %.1f; DXGI presentation mode %u (media %d, hr 0x%08X), "
                "output %s; swap chain %s; presents %s\n",
                probe.shared.mean, probe.back.mean, swapChain.composition, swapChain.media ? 1 : 0, static_cast<uint32_t>(swapChain.mediaHr),
                swapChain.output.c_str(), run.display.SwapChainNote().c_str(), run.display.TakePresentResults().c_str());
    std::printf("show: host %.0f us, acquire %.0f us, copy %.0f us, present %.0f us (hr 0x%08X)\n", times.waitHostUs, times.acquireUs,
                times.copyUs, times.presentUs, static_cast<uint32_t>(times.present));
    // 240 more frames, the image slot alternating as the device's ScenePresent does: the main thread's share.
    std::vector<double> host, acquire, copy, present, total;
    for (uint32_t frame = 2; frame <= 241; ++frame)
    {
        REQUIRE(run.display.Write(clear.data(), static_cast<uint32_t>(clear.size())));
        const auto next = FrameTail(frame, 1920, 1080, frame & 1, cap::EndRecord{});
        REQUIRE(run.display.Write(next.data(), static_cast<uint32_t>(next.size())));
        REQUIRE_MESSAGE(run.display.Show(frame, frame & 1, 0, times, error), error);
        host.push_back(times.waitHostUs);
        acquire.push_back(times.acquireUs);
        copy.push_back(times.copyUs);
        present.push_back(times.presentUs);
        total.push_back(times.waitHostUs + times.acquireUs + times.copyUs + times.presentUs);
    }
    auto p50 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto p99 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[(v.size() * 99) / 100]; };
    std::printf("show at 1920x1080, 240 frames, us p50/p99: waiting for the host %.0f/%.0f, acquire %.0f/%.0f, copy %.0f/%.0f, present "
                "%.0f/%.0f, total %.0f/%.0f\n",
                p50(host), p99(host), p50(acquire), p99(acquire), p50(copy), p99(copy), p50(present), p99(present), p50(total), p99(total));
    // The window resized as WM_SIZE does it: the swap chain and the images follow.
    REQUIRE_MESSAGE(run.display.Resize(1600, 900, error), error);
    run.display.DetachWindow();
    REQUIRE_MESSAGE(run.display.AttachWindow(window.hwnd, 1920, 1080, error), error);
}
