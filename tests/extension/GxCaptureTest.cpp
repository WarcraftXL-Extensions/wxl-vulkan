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

// A texture callback that counts its calls and gives 4x4 texels, and the host's book of the textures it receives.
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

// The test cases by subject. doctest runs them sorted by file name then line: the file names keep the order
// of the cases.
#include "GxCaptureFileTest.inl"
#include "GxCaptureLiveMirrorTest.inl"
#include "GxCaptureRenderTargetTest.inl"
#include "GxCaptureStateDeltaTest.inl"
#include "GxCaptureStreamTest.inl"
#include "NativeM2DeltaFilterTest.inl"
