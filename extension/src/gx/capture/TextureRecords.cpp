// A texture's TEX chunk into the stream: the record, and its levels from the block read through the
// callback, from the extension's copy of an atlas, or read back from D3D9 (the capture's own mode). Live, a level of
// 32 KiB or more goes from its block straight into the stream. It does not read the client's texels (TexelLevels.cpp).

#include "gx/capture/Textures.hpp"
#include "gx/capture/Readback.hpp"
#include "gx/capture/FrameStream.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    /// A level's texels at least this large go from their block straight into the stream, after what the writer
    /// holds; smaller ones go through the writer, as a write into the stream costs an event to the host (a guess, not
    /// measured).
    constexpr uint32_t kDirectTexelBytes = 32u << 10;

    /// The TEX chunk of @p record with the levels of @p block. Live, a large level goes into the stream from the
    /// block itself: the chunk's size is set before the writer's bytes go, and what of the chunk is left (headers, small
    /// levels, padding) goes before anything else is written. The bytes are those of the chunk written whole.
    void EmitTextureBlock(const cap::TextureRecord& record, const TexBlock& block)
    {
        const uint64_t sendStart = QpcNow();
        const bool     live      = LiveStreaming();
        const size_t   start     = s_out.Begin(cap::kChunkTexture);
        s_out.PutRecord(record);
        const size_t payload = sizeof(record) + block.size;
        bool         direct  = false;
        size_t       at      = 0;
        for (uint32_t i = 0; i < block.levels && at + sizeof(cap::TextureLevel) <= block.size; ++i)
        {
            cap::TextureLevel header;
            std::memcpy(&header, block.bytes.get() + at, sizeof header);
            const uint8_t* texels = block.bytes.get() + at + sizeof header;
            s_out.PutRecord(header);
            if (live && header.size >= kDirectTexelBytes)
            {
                if (!direct)
                {
                    s_out.Patch32(start - sizeof(uint32_t), static_cast<uint32_t>(payload));
                    StreamOut(start - sizeof(cap::ChunkHeader));  // the chunks before this one counted, not this one
                    s_bytes[kBytesTexture] += sizeof(cap::ChunkHeader) + ((payload + 3u) & ~size_t(3));
                    direct = true;
                }
                else
                {
                    StreamOut(0);
                }
                StreamDirect(texels, header.size);
                s_texDirectBytes += header.size;
            }
            else
            {
                s_out.Put(texels, header.size);
            }
            at += sizeof header + header.size;
        }
        if (!direct)
        {
            s_out.End(start);
        }
        else
        {
            // The writer holds the chunk's tail only: its padding, then out before the next chunk.
            static const uint8_t kZeros[4] = {};
            s_out.Put(kZeros, (4u - payload % 4u) % 4u);
            StreamOut(0);
        }
        s_texSentBytes += block.texels;
        s_texSentQpc += QpcNow() - sendStart;
    }

    void Texture(const void* device, const void* texture)
    {
        if (!texture || !s_texturesKnown.insert(texture).second) return;

        struct Level
        {
            uint32_t             face;
            uint32_t             mip;
            uint32_t             width;
            uint32_t             height;
            std::vector<uint8_t> bytes;
        };

        std::vector<Level> levels;
        const uint32_t     format        = At<uint32_t>(texture, off::kTexFormat);
        const uint32_t     dataFormat    = At<uint32_t>(texture, off::kTexDataFormat);
        const uint32_t     target        = At<uint32_t>(texture, off::kTexTarget);
        const bool         depth         = (format == off::kGxTexD24X8);
        const uint8_t      needsCreation = At<uint8_t>(texture, off::kTexNeedsCreation);
        void*              apiData       = At<void*>(texture, off::kTexApiData);
        IDirect3DDevice9*  d3d           = g_directMode ? nullptr : At<IDirect3DDevice9*>(device, off::kD3dDevice);

        uint32_t emitFormat = format;
        TexBlock block;  // the switch's levels (direct mode), as they are sent
        if (g_directMode)
        {
            {
                std::lock_guard<std::mutex> lock(s_stateMutex);
                auto it = s_directTextures.find(texture);
                if (it != s_directTextures.end())
                {
                    block = std::move(it->second);
                    s_directTextures.erase(it);
                }
            }
            if (!block.levels && !depth && At<uintptr_t>(texture, off::kTexUserFunc) != 0)
            {
                CaptureLevelsFromUserFunc(const_cast<void*>(device), const_cast<void*>(texture), block);
            }
            if (block.levels) emitFormat = block.format ? block.format : format;
        }
        else if (!needsCreation && apiData && !depth && d3d)
        {
            auto*          base  = static_cast<IDirect3DBaseTexture9*>(apiData);
            const uint32_t count = base->GetLevelCount();
            const uint32_t faces = (target == off::kGxTexCubeMap) ? 6u : 1u;
            bool           isDefaultPool = false;

            for (uint32_t face = 0; face < faces; face++)
            {
                for (uint32_t mip = 0; mip < count; mip++)
                {
                    IDirect3DSurface9* surface = nullptr;
                    const HRESULT res = (target == off::kGxTexCubeMap)
                                            ? static_cast<IDirect3DCubeTexture9*>(base)->GetCubeMapSurface(
                                                  static_cast<D3DCUBEMAP_FACES>(face), mip, &surface)
                                            : static_cast<IDirect3DTexture9*>(base)->GetSurfaceLevel(mip, &surface);
                    if (FAILED(res) || !surface) continue;

                    if (face == 0 && mip == 0)
                    {
                        D3DSURFACE_DESC sdesc;
                        if (SUCCEEDED(surface->GetDesc(&sdesc)) && sdesc.Pool == D3DPOOL_DEFAULT &&
                            !(sdesc.Usage & D3DUSAGE_RENDERTARGET))
                        {
                            isDefaultPool = true;
                        }
                    }

                    if (!isDefaultPool)
                    {
                        Level level;
                        level.face = face;
                        level.mip  = mip;
                        if (ReadSurface(d3d, surface, format, level.bytes, level.width, level.height))
                        {
                            levels.push_back(std::move(level));
                        }
                    }
                    surface->Release();
                    if (isDefaultPool) break;
                }
                if (isDefaultPool) break;
            }

            if (isDefaultPool)
            {
                cap::TextureRecord record = {};
                record.id         = Id(texture);
                record.target     = target;
                record.width      = At<uint32_t>(texture, off::kTexWidth);
                record.height     = At<uint32_t>(texture, off::kTexHeight);
                record.depth      = At<uint32_t>(texture, off::kTexDepth);
                record.format     = format;
                record.dataFormat = At<uint32_t>(texture, off::kTexDataFormat);
                record.flags      = At<uint32_t>(texture, off::kTexFlags);
                base->AddRef();
                s_pendingDefaultTex.push_back({ record, base });
                return;
            }
        }

        cap::TextureRecord record = {};
        record.id         = Id(texture);
        record.target     = target;
        record.width      = At<uint32_t>(texture, off::kTexWidth);
        record.height     = At<uint32_t>(texture, off::kTexHeight);
        record.depth      = At<uint32_t>(texture, off::kTexDepth);
        record.format     = emitFormat;
        record.dataFormat = dataFormat;
        record.flags      = At<uint32_t>(texture, off::kTexFlags);
        record.levels     = g_directMode ? block.levels : static_cast<uint32_t>(levels.size());
        // A render target the client gave a callback (the glue scene's and the glow's targets) must not be sent as
        // unreadable: the host would make no image for it, skip every draw into it and sample it as white.
        const bool rtOrDepth = g_directMode && (depth || IsRenderTarget(texture) || At<uintptr_t>(texture, off::kTexUserFunc) == 0);
        record.unreadable = (record.levels == 0 && !rtOrDepth) ? 1u : 0u;

        if (g_directMode)
        {
            EmitTextureBlock(record, block);
            ReleaseBlock(std::move(block));
            s_stats.textures++;
            return;
        }
        const size_t start = s_out.Begin(cap::kChunkTexture);
        s_out.PutRecord(record);
        for (const Level& level : levels)
        {
            cap::TextureLevel header = {};
            header.face   = level.face;
            header.mip    = level.mip;
            header.width  = level.width;
            header.height = level.height;
            header.pitch  = Pitch(emitFormat, level.width);
            header.format = emitFormat;
            header.size   = static_cast<uint32_t>(level.bytes.size());
            s_out.PutRecord(header);
            s_out.Put(level.bytes.data(), level.bytes.size());
        }
        s_out.End(start);
        s_stats.textures++;
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
