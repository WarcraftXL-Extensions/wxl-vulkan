// The pieces of the switch test (GxSwitchTest.cpp) that do not start the engine: a window, a reference capture read chunk by
// chunk, the end of a live frame, and the parity line against the capture's own shot.

#pragma once

#include "wxl/host/capture/Format.hpp"

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace gxswitchrig
{
    namespace cap = wxl::host::capture;

    inline std::string Narrow(const std::wstring& w)
    {
        std::string s;
        for (wchar_t c : w) s += c < 128 ? static_cast<char>(c) : '?';
        return s;
    }

    struct Window
    {
        HWND hwnd = nullptr;
        Window(int width, int height)
        {
            WNDCLASSW wc{};
            wc.lpfnWndProc   = DefWindowProcW;
            wc.hInstance     = GetModuleHandleW(nullptr);
            wc.lpszClassName = L"wxl-host-gx-switch-test";
            RegisterClassW(&wc);
            RECT rc{ 0, 0, width, height };
            AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
            hwnd = CreateWindowExW(0, wc.lpszClassName, L"wxl-host-gx-switch-test", WS_OVERLAPPEDWINDOW, 0, 0, rc.right - rc.left,
                                   rc.bottom - rc.top, nullptr, nullptr, wc.hInstance, nullptr);
        }
        ~Window()
        {
            if (hwnd) DestroyWindow(hwnd);
        }
    };

    /// A capture read chunk by chunk (a frame of a crowded scene is 1.4 GiB: more than an x86 process holds at once):
    /// everything but the shot and the end goes into the stream, the shot is kept as the reference.
    struct Capture
    {
        std::wstring          path;
        uint32_t              width = 0, height = 0;
        uint64_t              streamBytes = 0;
        cap::EndRecord        end{};
        std::vector<uint32_t> shot;  ///< the client's back buffer (BGRA)
        uint32_t              chunks = 0, draws = 0;

        /// Walks the chunks; `forward` gets each one to write into the stream (header, body and padding).
        template <class Forward>
        bool Walk(std::string& error, Forward&& forward)
        {
            std::ifstream in(std::filesystem::path(path), std::ios::binary);
            if (!in) return error = "cannot open " + Narrow(path), false;
            cap::FileHeader header{};
            if (!in.read(reinterpret_cast<char*>(&header), sizeof header)) return error = "file shorter than its header", false;
            if (header.magic != cap::kMagic || header.headerSize < sizeof header) return error = "not a .gxcap", false;
            width  = header.width;
            height = header.height;
            in.seekg(header.headerSize);
            std::vector<uint8_t> chunk;
            for (;;)
            {
                cap::ChunkHeader h{};
                if (!in.read(reinterpret_cast<char*>(&h), sizeof h)) break;
                const size_t padded = (static_cast<size_t>(h.size) + 3u) & ~size_t(3);
                chunk.resize(sizeof h + padded);
                std::memcpy(chunk.data(), &h, sizeof h);
                if (padded && !in.read(reinterpret_cast<char*>(chunk.data() + sizeof h), static_cast<std::streamsize>(padded)))
                    return error = "chunk cut short", false;
                const uint8_t* body = chunk.data() + sizeof h;
                if (h.id == cap::kChunkShot)
                {
                    uint32_t w = 0, hh = 0;
                    std::memcpy(&w, body, 4);
                    std::memcpy(&hh, body + 4, 4);
                    shot.resize(static_cast<size_t>(w) * hh);
                    std::memcpy(shot.data(), body + 8, shot.size() * 4);
                    continue;
                }
                if (h.id == cap::kChunkEnd)
                {
                    std::memcpy(&end, body, (std::min)(sizeof end, static_cast<size_t>(h.size)));
                    break;
                }
                if (!forward(chunk.data(), static_cast<uint32_t>(chunk.size()))) return error = "stream write failed", false;
            }
            return true;
        }

        bool Load(const std::wstring& file, std::string& error)
        {
            path = file;
            return Walk(error, [this](const uint8_t* bytes, uint32_t size) {
                ++chunks;
                streamBytes += size;
                cap::ChunkHeader h{};
                std::memcpy(&h, bytes, sizeof h);
                draws += h.id == cap::kChunkDraw;
                return true;
            });
        }
    };

    /// The end of a frame as the terminal's GxCapture writes it in live mode: kChunkMirrorFrame, then kChunkEnd.
    inline std::vector<uint8_t> FrameTail(uint32_t frame, uint32_t width, uint32_t height, uint32_t slot, const cap::EndRecord& end)
    {
        std::vector<uint8_t> out;
        auto put = [&](const void* p, size_t n) { out.insert(out.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
        cap::ChunkHeader mf{ cap::kChunkMirrorFrame, 24 };
        put(&mf, sizeof mf);
        LARGE_INTEGER qpc;
        QueryPerformanceCounter(&qpc);
        const uint32_t words[4] = { frame, width, height, slot };
        put(words, sizeof words);
        put(&qpc.QuadPart, 8);
        cap::ChunkHeader e{ cap::kChunkEnd, static_cast<uint32_t>(sizeof end) };
        put(&e, sizeof e);
        put(&end, sizeof end);
        return out;
    }

    /// wxl-vulkan-gx-replay's parity line: pixels with a channel more than 2/255 away, the largest, the mean.
    struct Parity
    {
        double   percent = 100.0;
        uint32_t over = 0, max = 0;
        double   mean = 0;
    };

    inline Parity Compare(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
    {
        Parity p;
        if (a.size() != b.size() || a.empty()) return p;
        uint64_t sum = 0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            uint32_t worst = 0;
            for (int c = 0; c < 3; ++c)
            {
                const int d = std::abs(static_cast<int>((a[i] >> (8 * c)) & 0xFF) - static_cast<int>((b[i] >> (8 * c)) & 0xFF));
                worst       = (std::max)(worst, static_cast<uint32_t>(d));
                sum += static_cast<uint32_t>(d);
            }
            p.over += worst > 2;
            p.max = (std::max)(p.max, worst);
        }
        p.percent = 100.0 * p.over / a.size();
        p.mean    = static_cast<double>(sum) / (a.size() * 3.0);
        return p;
    }
}
