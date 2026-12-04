// A frame's bytes into the live stream and the keyframe's file (FrameStream.hpp), and the frame's reset. The prefix
// (shaders, pools and textures the frame needs) goes first, once, then what the writer holds; the keyframe's bytes
// are written to its file as they are sent. It writes no chunk of its own.

#include "gx/capture/FrameStream.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    /// The keyframe's file opened in its folder with a header to fill at its end (WriteKeyframe).
    void KeyOpen()
    {
        if (s_keyFile) std::fclose(s_keyFile);
        s_keyFile      = nullptr;
        s_keyFileBytes = 0;
        const std::string path = s_folder + "\\frame-000.gxcap";
        s_keyFileOk    = fopen_s(&s_keyFile, path.c_str(), "wb") == 0 && s_keyFile;
        if (s_keyFileOk)
        {
            const cap::FileHeader blank = {};
            s_keyFileOk = std::fwrite(&blank, sizeof(blank), 1, s_keyFile) == 1;
        }
    }

    /// A keyframe's bytes, to its file as they go into the stream.
    void KeyWrite(const void* data, size_t size)
    {
        if (!size) return;
        if (s_keyFile && s_keyFileOk) s_keyFileOk = std::fwrite(data, 1, size, s_keyFile) == size;
        s_keyFileBytes += size;
    }

    /// A keyframe the frame did not finish (the stream stopped): its file closed as it is.
    void KeyAbandon()
    {
        if (s_keyFile) std::fclose(s_keyFile);
        s_keyFile  = nullptr;
        s_keyFrame = false;
    }

    /// The switch: what the frame has so far goes into the stream once it passes 64 KiB, so the engine records it
    /// while the client goes on with its frame, rather than starting on the whole frame only at Present (the main
    /// thread would wait for the whole recording, then the GPU, each frame).
    bool LiveStreaming() { return s_state == State::LiveMirror && g_directMode && s_inFrame && s_liveWriteFn; }

    /// The frame's prefix (once) then what the writer holds, into the stream; the chunks of the first @p tallyBytes of the
    /// writer counted by kind (the rest belongs to a texture chunk counted whole when it was begun).
    void StreamOut(size_t tallyBytes)
    {
        if (!s_prefixSent)
        {
            const auto& pfx = s_prefixOut.Bytes();
            if (!pfx.empty())
            {
                s_liveWriteFn(s_liveUser, pfx.data(), static_cast<uint32_t>(pfx.size()));
                TallyChunks(pfx.data(), pfx.size());
                if (s_keyFrame) KeyWrite(pfx.data(), pfx.size());
                s_frameSentBytes += pfx.size();
            }
            s_prefixOut  = cap::Writer{};
            s_prefixSent = true;
        }
        const auto& out = s_out.Bytes();
        if (out.empty()) return;
        s_liveWriteFn(s_liveUser, out.data(), static_cast<uint32_t>(out.size()));
        TallyChunks(out.data(), (std::min)(tallyBytes, out.size()));
        if (s_keyFrame) KeyWrite(out.data(), out.size());
        s_frameSentBytes += out.size();
        s_out.Clear();
    }

    /// Bytes into the stream from where they are (a texture's block), the writer emptied before.
    void StreamDirect(const void* data, size_t size)
    {
        if (!size) return;
        s_liveWriteFn(s_liveUser, data, static_cast<uint32_t>(size));
        if (s_keyFrame) KeyWrite(data, size);
        s_frameSentBytes += size;
    }

    void FlushLivePartial()
    {
        if (!LiveStreaming()) return;
        if (s_out.Bytes().size() < kLiveFlushBytes) return;
        CpuTimer cpuTimer(kCostStream);
        StreamOut(s_out.Bytes().size());
    }

    void ResetFrame(bool keepLiveCaches)
    {
        for (auto& p : s_pendingDefaultTex)
        {
            if (p.base) p.base->Release();
        }
        s_pendingDefaultTex.clear();
        s_prefixOut    = cap::Writer{};
        s_texOut       = cap::Writer{};
        s_out          = cap::Writer{};
        if (!keepLiveCaches)
        {
            s_lastState.clear();
            s_lastStates.clear();
            Unknown(s_shaders);
            Unknown(s_pools);
            Unknown(s_poolsWhole);
            Unknown(s_bufs);
            Unknown(s_texturesKnown);
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_directTextures.clear();
        }
        s_shot.clear();
        s_stats        = {};
        s_deferredDraw = {};
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
