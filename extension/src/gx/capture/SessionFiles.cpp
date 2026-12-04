// The session's files (SessionFiles.hpp): MakeSessionFolder (Logs\captures\<stamp>), Shot (the D3D9 back buffer as a
// PNG, with the multisample resolved) and WriteKeyframe (the header of the keyframe's file, whose chunks were written as
// they were sent). It writes no chunk of a frame.

#include "gx/capture/SessionFiles.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    bool Shot(IDirect3DDevice9* d3d)
    {
        IDirect3DSurface9* back = nullptr;
        if (!d3d || FAILED(d3d->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &back))) return false;

        D3DSURFACE_DESC desc;
        back->GetDesc(&desc);
        IDirect3DSurface9* source   = back;
        IDirect3DSurface9* resolved = nullptr;
        if (desc.MultiSampleType != D3DMULTISAMPLE_NONE)
        {
            if (SUCCEEDED(d3d->CreateRenderTarget(desc.Width, desc.Height, desc.Format, D3DMULTISAMPLE_NONE, 0, FALSE, &resolved, nullptr)) &&
                SUCCEEDED(d3d->StretchRect(back, nullptr, resolved, nullptr, D3DTEXF_NONE)))
            {
                source = resolved;
            }
        }

        IDirect3DSurface9* copy = nullptr;
        bool               ok   = SUCCEEDED(d3d->CreateOffscreenPlainSurface(desc.Width, desc.Height, desc.Format, D3DPOOL_SYSTEMMEM, &copy, nullptr)) &&
                                  SUCCEEDED(d3d->GetRenderTargetData(source, copy));
        D3DLOCKED_RECT locked;
        if (ok && SUCCEEDED(copy->LockRect(&locked, nullptr, D3DLOCK_READONLY)))
        {
            s_shotWidth  = desc.Width;
            s_shotHeight = desc.Height;
            s_shot.resize(static_cast<size_t>(desc.Width) * desc.Height);
            for (uint32_t y = 0; y < desc.Height; y++)
            {
                const uint8_t* row = static_cast<const uint8_t*>(locked.pBits) + static_cast<size_t>(y) * locked.Pitch;
                for (uint32_t x = 0; x < desc.Width; x++)
                {
                    uint32_t pixel = 0;
                    if (desc.Format == D3DFMT_R5G6B5)
                    {
                        const uint16_t v = reinterpret_cast<const uint16_t*>(row)[x];
                        const uint32_t r = ((v >> 11) & 31) * 255 / 31;
                        const uint32_t g = ((v >> 5) & 63) * 255 / 63;
                        const uint32_t b = (v & 31) * 255 / 31;
                        pixel            = 0xFF000000u | (r << 16) | (g << 8) | b;
                    }
                    else if (desc.Format == D3DFMT_A2R10G10B10)
                    {
                        const uint32_t v = reinterpret_cast<const uint32_t*>(row)[x];
                        pixel            = 0xFF000000u | ((((v >> 20) & 1023) >> 2) << 16) | ((((v >> 10) & 1023) >> 2) << 8) | ((v & 1023) >> 2);
                    }
                    else
                    {
                        pixel = reinterpret_cast<const uint32_t*>(row)[x];
                        if (desc.Format == D3DFMT_X8R8G8B8) pixel |= 0xFF000000u;
                    }
                    s_shot[static_cast<size_t>(y) * desc.Width + x] = pixel;
                }
            }
            copy->UnlockRect();
        }
        else
        {
            ok = false;
        }
        if (copy) copy->Release();
        if (resolved) resolved->Release();
        back->Release();
        return ok;
    }

    std::string MakeSessionFolder()
    {
        std::filesystem::path base;
        if (!g_rootFolder.empty())
        {
            base = std::filesystem::path(g_rootFolder);
        }
        else
        {
            wchar_t exe[MAX_PATH] = {};
            GetModuleFileNameW(nullptr, exe, MAX_PATH);
            base = std::filesystem::path(exe).parent_path() / L"Logs" / L"captures";
        }
        const std::time_t now = std::time(nullptr);
        std::tm           tmNow{};
        localtime_s(&tmNow, &now);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tmNow);
        const std::filesystem::path dir = base / stamp;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::u8string u8 = dir.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    }

    /// The keyframe's file finished (its chunks are already in it, KeyWrite): its header, then closed.
    void WriteKeyframe(const void* device, uint32_t liveFrame, uint32_t w, uint32_t h)
    {
        const std::string path = s_folder + "\\frame-000.gxcap";
        cap::FileHeader   header = {};
        header.magic         = cap::kMagic;
        header.version       = cap::kVersion;
        header.headerSize    = sizeof(header);
        header.api           = At<uint32_t>(device, off::kApi);
        header.width         = w;
        header.height        = h;
        header.engineFrame   = At<uint32_t>(device, off::kFrameCount);
        header.sessionFrame  = 0;
        header.sessionFrames = 1;
        header.mirror        = 1;
        bool ok = s_keyFile && s_keyFileOk && std::fseek(s_keyFile, 0, SEEK_SET) == 0 &&
                  std::fwrite(&header, sizeof(header), 1, s_keyFile) == 1;
        if (s_keyFile) ok = std::fclose(s_keyFile) == 0 && ok;
        s_keyFile = nullptr;
        LogLine("gx capture: keyframe of live frame %u (engine %u): %u draws, %u shaders, %u textures, %.1f MiB -> %s%s (written as sent)",
                liveFrame, header.engineFrame, s_stats.draws, s_stats.shaders, s_stats.textures,
                static_cast<double>(s_keyFileBytes) / (1024.0 * 1024.0), path.c_str(), ok ? "" : " (NOT written)");
        if (ok)
        {
            s_lastFolder      = s_folder;
            s_lastCaptureFile = path;
            s_keyWritten      = liveFrame;
        }
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
