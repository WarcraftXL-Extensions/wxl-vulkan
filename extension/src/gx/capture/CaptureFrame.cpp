// The capture's public API, the frame: SceneBegin (a frame begins: the live header, the dead objects, the registers),
// Clear, ContinueFrame and Present (the frame ends: the stream flushed, the file or the engine's frame written, the next
// frame armed). It does not write a draw (CaptureDraws.cpp).

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/FrameStream.hpp"
#include "gx/capture/Readback.hpp"
#include "gx/capture/SessionFiles.hpp"
#include "gx/capture/StateDeltas.hpp"
#include "gx/capture/Resources.hpp"
#include "gx/capture/Textures.hpp"

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    void ContinueFrame(void* device)
    {
        SceneBegin(device);
        for (uint32_t i = 0; i < 2; i++)
        {
            const uint8_t* tgt     = PtrAt(device, off::kTextureTarget + i * 0xC);
            void*          texture = At<void*>(tgt, 0x0);
            if (texture) Target(device, i, texture, At<uint32_t>(tgt, 0x4));
        }
    }


    void SceneBegin(void* device)
    {
        if (!device || s_state == State::Idle) return;
        const bool isLive = (s_state == State::LiveMirror);
        if (isLive && s_inFrame)
        {
            // The scene begun again with no present between. The client's start calls DeviceSetFormat twice (a new
            // window each time), and the switch's DeviceSetFormat ends with SceneBegin. The frame goes on: calling
            // ResetFrame here would drop what the first scene had written (the whole device state, the render states,
            // the register file) while the capture's copies of the host's state took it as sent. The fields the login
            // never changes would then never be sent: the host would draw the whole login black until the world's
            // entry changed them, or a keyframe sent everything again (wxl-host-gx-capture-bench-x86 --double-start
            // on a login keyframe: mean 0.0 against 96.3).
            ++s_scenesBegunAgain;
            if (s_scenesBegunAgain == 1)
                LogLine("gx capture: a scene begun again before its present (DeviceSetFormat called twice): the frame goes on with "
                        "what it holds (dropping those bytes would draw the login black)");
            Sync(device);
            return;
        }
        if (isLive) s_frameCpuQpc = 0;
        CpuTimer cpuTimer;

        if (s_state == State::Armed)
        {
            s_folder = MakeSessionFolder();
            s_state  = State::Recording;
            LogLine("gx capture: session %s (%u frame(s))", s_folder.c_str(), s_sessionFrames);
        }

        ResetFrame(isLive);
        s_prefixSent     = false;
        s_frameSentBytes = 0;
        if (s_keyFrame) KeyAbandon();  // the keyframe before had no Present
        if (isLive && s_keyArmed)
        {
            // A keyframe: everything the frame uses goes again (state in full, shaders, pools whole, buffers,
            // textures), so its chunks alone make a .gxcap wxl-vulkan-gx-replay reads, and the host, which keeps what it has,
            // takes them as updates. The CPU mirrors of the pools and the switch's texel cache stay.
            s_keyArmed = false;
            s_keyFrame = true;
            s_folder   = MakeSessionFolder();
            KeyOpen();
            s_lastState.clear();
            s_lastStates.clear();
            Unknown(s_shaders);
            Unknown(s_pools);
            Unknown(s_poolsWhole);
            Unknown(s_bufs);
            Unknown(s_texturesKnown);
            s_liveHeaderSent = false;
            LogLine("gx capture: keyframe of the live stream armed into %s", s_folder.c_str());
        }
        s_inFrame = true;
        s_prefixOut.Reserve(64u << 10);
        s_out.Reserve(isLive ? (1u << 20) : (4u << 20));

        if (isLive)
        {
            std::vector<uint64_t>    deadPools;
            std::vector<uint64_t>    deadTex;
            std::vector<const void*> dirtyPools;
            std::vector<const void*> updatedTex;
            {
                std::lock_guard<std::mutex> lock(s_stateMutex);
                deadPools.swap(s_liveDestroyedPools);
                deadTex.swap(s_liveDestroyedTex);
                dirtyPools.swap(s_livePreFrameDirtyPools);
                updatedTex.swap(s_livePreFrameUpdatedTex);
            }
            for (const void* p : dirtyPools) Unknown(s_poolsWhole, p);
            for (const void* t : updatedTex) Unknown(s_texturesKnown, t);
            for (uint64_t id : deadPools)
            {
                const void* p = reinterpret_cast<const void*>(static_cast<uintptr_t>(id));
                Unknown(s_pools, p);
                Unknown(s_poolsWhole, p);
                ForgetPoolBuffers(id);
                const size_t st = s_out.Begin(cap::kChunkDestroyPool);
                s_out.Put64(id);
                s_out.End(st);
            }
            for (uint64_t id : deadTex)
            {
                const void* t = reinterpret_cast<const void*>(static_cast<uintptr_t>(id));
                Unknown(s_texturesKnown, t);
                const size_t st = s_out.Begin(cap::kChunkDestroyTex);
                s_out.Put64(id);
                s_out.End(st);
            }
        }

        float win[4] = {};
        std::memcpy(win, PtrAt(device, off::kCurWindowRect), sizeof(win));

        if (!isLive)
        {
            cap::FileHeader header = {};
            header.magic           = cap::kMagic;
            header.version         = cap::kVersion;
            header.headerSize      = sizeof(header);
            header.api             = At<uint32_t>(device, off::kApi);
            header.width           = static_cast<uint32_t>(win[3] > win[1] ? win[3] - win[1] : win[3]);
            header.height          = static_cast<uint32_t>(win[2] > win[0] ? win[2] - win[0] : win[2]);
            header.engineFrame     = At<uint32_t>(device, off::kFrameCount);
            header.sessionFrame    = s_sessionFrame;
            header.sessionFrames   = s_sessionFrames;
            header.mirror          = g_mirror ? 1u : 0u;
            s_prefixOut.PutRecord(header);
        }

        if (!isLive || !s_liveHeaderSent || s_gammaDirty)
        {
            s_gammaDirty = false;
            size_t start = s_prefixOut.Begin(cap::kChunkGamma);
            s_prefixOut.Put(PtrAt(device, off::kGammaRamp), 3 * 256 * sizeof(uint16_t));
            s_prefixOut.End(start);
        }

        if (!isLive || !s_liveHeaderSent)
        {
            if (!g_customTables)
            {
                // Complete s_registers from CGxDevice::s_shadowConstants[2] (0=PS, 1=VS, stride 0x1008).
                for (uint32_t stage = 0; stage < 2; stage++)
                {
                    const uint8_t* shadowBase = reinterpret_cast<const uint8_t*>(off::kShadowConstants) + (stage == 0 ? 0x1008u : 0u);
                    const float*   rows       = reinterpret_cast<const float*>(shadowBase);
                    for (uint32_t r = 0; r < cap::kRegisterRows; r++)
                    {
                        if (s_registersKnown[stage][r]) continue;
                        uint32_t w0 = 0;
                        std::memcpy(&w0, rows + r * 4, 4);
                        if (w0 != 0x7F7FFFFFu)
                        {
                            std::memcpy(s_registers[stage][r], rows + r * 4, 16);
                            s_registersKnown[stage][r] = 1;
                        }
                    }
                }
            }

            const size_t start = s_prefixOut.Begin(cap::kChunkRegisters);
            for (uint32_t stage = 0; stage < 2; stage++)
            {
                static cap::RegisterFile file;
                std::memcpy(file.rows, s_registers[stage], sizeof(file.rows));
                std::memcpy(file.known, s_registersKnown[stage], sizeof(file.known));
                for (uint32_t r = 0; r < cap::kRegisterRows; r++)
                {
                    s_stats.registersUnknown[stage] += file.known[r] ? 0u : 1u;
                }
                s_prefixOut.PutRecord(file);
            }
            s_prefixOut.End(start);
            s_liveHeaderSent = true;
        }
        Sync(device);
    }

    void Clear(void* device, uint32_t mask, uint32_t argb)
    {
        if (!s_inFrame || !device) return;
        CpuTimer cpuTimer;
        Sync(device);
        const size_t start = s_out.Begin(cap::kChunkClear);
        s_out.Put32(mask);
        s_out.Put32(argb);
        s_out.End(start);
        s_stats.clears++;
    }


    void Present(void* device, uint32_t slot)
    {
        if (!s_inFrame || !device) return;
        IDirect3DDevice9* d3d = g_directMode ? nullptr : At<IDirect3DDevice9*>(device, off::kD3dDevice);

        if (s_state == State::LiveMirror)
        {
            const uint64_t tPresent0 = QpcNow();
            float win[4] = {};
            std::memcpy(win, PtrAt(device, off::kCurWindowRect), sizeof(win));
            const uint32_t w = static_cast<uint32_t>(win[3] > win[1] ? win[3] - win[1] : win[3]);
            const uint32_t h = static_cast<uint32_t>(win[2] > win[0] ? win[2] - win[0] : win[2]);
            const uint32_t liveFrame = ++s_liveFrameCounter;

            uint64_t             totalBytes = s_frameSentBytes;
            bool                 writeOk    = (s_liveWriteFn != nullptr);
            if (!s_prefixSent)
            {
                const auto& pfx = s_prefixOut.Bytes();
                if (!pfx.empty() && writeOk)
                {
                    if (!s_liveWriteFn(s_liveUser, pfx.data(), static_cast<uint32_t>(pfx.size()))) writeOk = false;
                }
                TallyChunks(pfx.data(), pfx.size());
                totalBytes += pfx.size();
                if (s_keyFrame) KeyWrite(pfx.data(), pfx.size());
                s_prefixOut = cap::Writer{};
            }

            if (d3d) ResolvePendingDefaultTextures(d3d, nullptr, totalBytes, writeOk, s_liveWriteFn, s_liveUser);

            const uint64_t requestQpc = QpcNow();
            const size_t   mf         = s_out.Begin(cap::kChunkMirrorFrame);
            s_out.Put32(liveFrame);
            s_out.Put32(w);
            s_out.Put32(h);
            s_out.Put32(slot);
            s_out.Put64(requestQpc);
            s_out.End(mf);

            const size_t end = s_out.Begin(cap::kChunkEnd);
            s_out.PutRecord(s_stats);
            s_out.End(end);

            {
                const auto& tail = s_out.Bytes();
                if (!tail.empty() && writeOk)
                {
                    if (!s_liveWriteFn(s_liveUser, tail.data(), static_cast<uint32_t>(tail.size()))) writeOk = false;
                }
                TallyChunks(tail.data(), tail.size());
                totalBytes += tail.size();
            }

            if (s_keyFrame)
            {
                s_keyFrame = false;
                KeyWrite(s_out.Bytes().data(), s_out.Bytes().size());
                WriteKeyframe(device, liveFrame, w, h);
            }

            FoldSampledCosts();
            s_frameCpuQpc += QpcNow() - tPresent0;
            s_costQpc[kCostOther] += QpcNow() - tPresent0;
            const uint64_t captureMicros = (s_frameCpuQpc * 1000000ULL) / s_qpcFreq;
            if (writeOk && s_liveEndFn)
            {
                s_liveEndFn(s_liveUser, liveFrame, w, h, requestQpc, captureMicros, totalBytes);
            }

            s_inFrame = false;
            ResetFrame(true);
            return;
        }

        const bool        shot = Shot(d3d);

        char name[32];
        std::snprintf(name, sizeof(name), "\\frame-%03u", s_sessionFrame);
        const std::string base    = s_folder + name;
        const std::string capPath = base + ".gxcap";
        const std::string pngPath = base + "-d3d9.png";
        const bool        pngOk   = shot && cap::WritePngBgra(pngPath, s_shotWidth, s_shotHeight, s_shot.data());

        FILE*    outFile    = nullptr;
        bool     written    = fopen_s(&outFile, capPath.c_str(), "wb") == 0 && outFile != nullptr;
        uint64_t totalBytes = 0;

        if (written)
        {
            const auto& pfx = s_prefixOut.Bytes();
            if (!pfx.empty() && std::fwrite(pfx.data(), 1, pfx.size(), outFile) != pfx.size()) written = false;
            totalBytes += pfx.size();
            s_prefixOut = cap::Writer{};
        }

        ResolvePendingDefaultTextures(d3d, outFile, totalBytes, written);

        if (shot)
        {
            const size_t start = s_out.Begin(cap::kChunkShot);
            s_out.Put32(s_shotWidth);
            s_out.Put32(s_shotHeight);
            s_out.Put(s_shot.data(), s_shot.size() * 4);
            s_out.End(start);
            std::vector<uint32_t>{}.swap(s_shot);
        }

        const size_t end = s_out.Begin(cap::kChunkEnd);
        s_out.PutRecord(s_stats);
        s_out.End(end);

        if (outFile)
        {
            const auto& tail = s_out.Bytes();
            if (written && !tail.empty() && std::fwrite(tail.data(), 1, tail.size(), outFile) != tail.size()) written = false;
            totalBytes += tail.size();
            std::fclose(outFile);
        }

        LogLine("gx capture: frame %u/%u (engine %d): %u draws, %u shaders, %u textures, %.1f MiB -> %s%s",
                s_sessionFrame + 1, s_sessionFrames, At<int32_t>(device, off::kFrameCount), s_stats.draws,
                s_stats.shaders, s_stats.textures, static_cast<double>(totalBytes) / (1024.0 * 1024.0),
                capPath.c_str(), pngOk ? " (+ d3d9.png)" : " (without the back buffer PNG)");

        if (written)
        {
            s_lastFolder      = s_folder;
            s_lastCaptureFile = capPath;
            s_completedFrames++;
        }
        if (pngOk) s_lastPngFile = pngPath;

        s_inFrame = false;
        s_sessionFrame++;
        ResetFrame();
        if (s_sessionFrame >= s_sessionFrames) Stop();
    }
} // namespace wxl::vulkan::extension::gx::capture
