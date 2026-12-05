// A texture's texels read through the client's callback: the format tables (pitch and rows of a level),
// the extension's copy of an atlas's levels (a tile the client latched is placed in it), and CaptureLevelsFromUserFunc, which
// reads each level into a TexBlock. It sends nothing into the stream itself and keeps no record of what the host has; a
// render target's callback, latched at its update as D3D9 does, draws into it through the device.

#include "gx/capture/Textures.hpp"
#include "gx/capture/StateDeltas.hpp"
#include "gx/capture/CaptureCosts.hpp"

#include <wxl/m2/SkinSheetRecipe.hpp>

#include <unordered_map>

namespace wxl::vulkan::extension::gx::capture_internal
{
    const uint32_t* BitDepthTable()
    {
        return g_customTables && g_customTables->texBitDepth ? g_customTables->texBitDepth
                                                             : reinterpret_cast<const uint32_t*>(off::kTexFormatBitDepth);
    }

    const uint32_t* BlockSizeTable()
    {
        return g_customTables && g_customTables->texBlockSize ? g_customTables->texBlockSize
                                                              : reinterpret_cast<const uint32_t*>(off::kTexFormatBlockSize);
    }

    const uint32_t* BytesPerBlockTable()
    {
        return g_customTables && g_customTables->texBytesPerBlock ? g_customTables->texBytesPerBlock
                                                                  : reinterpret_cast<const uint32_t*>(off::kTexFormatBytesPerBlock);
    }

    uint32_t Pitch(uint32_t format, uint32_t width)
    {
        if (format >= off::kTexFormatsLast) return 0;
        const uint32_t block = BlockSizeTable()[format];
        if (block > 1) return ((width + block - 1) / block) * BytesPerBlockTable()[format];
        return (width * BitDepthTable()[format] + 7) / 8;
    }

    uint32_t Rows(uint32_t format, uint32_t height)
    {
        const uint32_t block = format < off::kTexFormatsLast ? BlockSizeTable()[format] : 1;
        return block > 1 ? (height + block - 1) / block : height;
    }

    /// Copies the tile a texture callback latched into the extension's copy of the whole level, at CGxTex::m_updateRect
    /// (+0x0: minY, minX, maxY, maxX) shifted to the mip, aligned to 4 for block formats, as CGxDeviceD3d::ITexUpload
    /// 0x006A2D80 places it. Nothing is written for a latch without texels or with a stride of 0.
    void TileInto(const void* texture, uint32_t face, uint32_t level, uint32_t mw, uint32_t mh, uint32_t format, uint32_t pitch,
                  const void* texels, uint32_t mip)
    {
        const uint32_t levelPitch = Pitch(format, mw);
        const uint32_t levelRows  = Rows(format, mh);
        if (!levelPitch || !levelRows) return;
        std::lock_guard<std::mutex> lock(s_stateMutex);
        std::vector<DirectTexLevel>& levels = s_tileMirror[texture];
        DirectTexLevel* target = nullptr;
        for (auto& l : levels)
            if (l.face == face && l.mip == level) target = &l;
        if (!target)
        {
            DirectTexLevel fresh;
            fresh.face   = face;
            fresh.mip    = level;
            fresh.width  = mw;
            fresh.height = mh;
            fresh.format = format;
            fresh.bytes.assign(static_cast<size_t>(levelPitch) * levelRows, 0);
            levels.push_back(std::move(fresh));
            target = &levels.back();
        }
        if (!texels || !pitch) return;

        const int32_t* rect   = static_cast<const int32_t*>(texture);  // minY, minX, maxY, maxX
        const bool     blocks = format < off::kTexFormatsLast && BlockSizeTable()[format] > 1;
        uint32_t       top    = static_cast<uint32_t>((std::max)(rect[0], 0)) >> mip;
        uint32_t       left   = static_cast<uint32_t>((std::max)(rect[1], 0)) >> mip;
        uint32_t       bottom = (std::max)(top + 1, static_cast<uint32_t>((std::max)(rect[2], 0)) >> mip);
        uint32_t       right  = (std::max)(left + 1, static_cast<uint32_t>((std::max)(rect[3], 0)) >> mip);
        if (blocks)
        {
            left &= ~3u;
            top &= ~3u;
            right  = (right + 3u) & ~3u;
            bottom = (bottom + 3u) & ~3u;
        }
        right  = (std::min)(right, mw);
        bottom = (std::min)(bottom, mh);
        if (left >= right || top >= bottom) return;

        const uint32_t rowBytes = Pitch(format, right - left);
        const uint32_t rows     = Rows(format, bottom - top);
        const uint32_t xBytes   = Pitch(format, left);
        const uint32_t yRow     = blocks ? top / 4 : top;
        const auto*    src      = static_cast<const uint8_t*>(texels);
        for (uint32_t r = 0; r < rows && yRow + r < levelRows; ++r)
        {
            const size_t at = static_cast<size_t>(yRow + r) * levelPitch + xBytes;
            if (at + rowBytes > target->bytes.size()) break;
            std::memcpy(target->bytes.data() + at, src + static_cast<size_t>(r) * pitch, (std::min)(rowBytes, pitch));
        }
    }

    /// A level's header and room for its @p size texels at the end of @p out (null when the block has no room).
    uint8_t* PutLevel(TexBlock& out, uint32_t face, uint32_t mip, uint32_t width, uint32_t height, uint32_t format, uint32_t size)
    {
        if (out.capacity - out.size < sizeof(cap::TextureLevel) + static_cast<size_t>(size)) return nullptr;
        cap::TextureLevel header = {};
        header.face   = face;
        header.mip    = mip;
        header.width  = width;
        header.height = height;
        header.pitch  = Pitch(format, width);
        header.format = format;
        header.size   = size;
        std::memcpy(out.bytes.get() + out.size, &header, sizeof header);
        uint8_t* texels = out.bytes.get() + out.size + sizeof header;
        out.size += sizeof header + static_cast<size_t>(size);
        if (!out.levels) out.format = format;
        ++out.levels;
        out.texels += size;
        return texels;
    }

    /// The extension's copy of an atlas into @p out, its levels in the GX format of its first (as the record is sent).
    void BlockFromMirror(const std::vector<DirectTexLevel>& levels, TexBlock& out)
    {
        size_t need = 0;
        for (const auto& l : levels) need += sizeof(cap::TextureLevel) + l.bytes.size();
        ReserveBlock(out, need);
        const uint32_t format = levels.empty() ? 0u : levels[0].format;
        for (const auto& l : levels)
        {
            uint8_t* texels = PutLevel(out, l.face, l.mip, l.width, l.height, format, static_cast<uint32_t>(l.bytes.size()));
            if (texels && !l.bytes.empty()) std::memcpy(texels, l.bytes.data(), l.bytes.size());
        }
    }

    namespace
    {
        /// The render targets whose callback was latched at their update, by callback (the first is logged).
        std::unordered_map<uintptr_t, uint32_t> s_targetLatches;
        const void*                             s_latchingTarget = nullptr;  ///< the target whose callback runs now
    }

    /// A render target's update, as CGxDeviceD3d::ITexUpload 0x006A2D80 does it for one: Lock, Latch for each level
    /// of ITexWHDStartEnd 0x006A5EF0 (each face), Unlock, nothing copied (`texels && !m_renderTarget`). The callback
    /// is the client's way of drawing into the target when it asked for it (GxTexUpdate, last argument 0), at the
    /// RsSet that binds it: CGxDevice::RsSet 0x00685F50 calls slot 0 for a texture state given a render target that
    /// needs an update (0x00685F94: flags & 0x80, +0x5A), outside any draw. CGMinimapFrame::MinimapTextureCallback
    /// 0x00581CD0 binds the minimap's indoor target (created by CGMinimapFrame::EnterWorld 0x005831C0, 256x256),
    /// clears it to (0, 0, 0, the first minimap frame's alpha) and draws the indoor tiles into it
    /// (RenderInsideTexture 0x00581290); the switch never latched it, so the host sampled an image nothing had
    /// written (purple and green noise in the minimap inside a building).
    void LatchRenderTarget(void* device, void* texture, uintptr_t fnAddr)
    {
        if (s_latchingTarget == texture) return;  // bound again by its own callback: its update is under way
        using TexUserFn = void(__cdecl*)(uint32_t cmd, uint32_t w, uint32_t h, uint32_t face, uint32_t mip, void* userArg,
                                           uint32_t* outPitch, const void** outTexels);
        using WhdFn = void(__fastcall*)(void* dev, void* edx, void* tex, uint32_t* w, uint32_t* h, uint32_t* baseMip, uint32_t* mipEnd);
        auto*          userFunc = reinterpret_cast<TexUserFn>(fnAddr);
        void*          userArg  = At<void*>(texture, off::kTexUserArg);
        const uint32_t texW     = At<uint32_t>(texture, off::kTexWidth);
        const uint32_t texH     = At<uint32_t>(texture, off::kTexHeight);
        const uint32_t faces    = (At<uint32_t>(texture, off::kTexTarget) == off::kGxTexCubeMap) ? 6u : 1u;
        uint32_t       w = texW, h = texH, baseMip = 0, mipEnd = 1;
        if (g_customTables && g_customTables->mipRange)
            g_customTables->mipRange(texture, &w, &h, &baseMip, &mipEnd);
        else if (!g_customTables && device)
            reinterpret_cast<WhdFn>(off::kITexWHDStartEnd)(device, nullptr, texture, &w, &h, &baseMip, &mipEnd);

        const void* previous = s_latchingTarget;
        s_latchingTarget     = texture;
        uint32_t    pitch    = 0;
        const void* texels   = nullptr;
        userFunc(0 /*Lock*/, texW, texH, 0, 0, userArg, &pitch, &texels);
        for (uint32_t face = 0; face < faces; face++)
        {
            uint32_t mw = w ? w : 1u;
            uint32_t mh = h ? h : 1u;
            for (uint32_t mip = baseMip; mip < mipEnd; mip++)
            {
                texels = nullptr;
                userFunc(1 /*Latch*/, mw, mh, face, mip, userArg, &pitch, &texels);
                mw = mw > 1u ? (mw >> 1) : 1u;
                mh = mh > 1u ? (mh >> 1) : 1u;
            }
        }
        texels = nullptr;
        userFunc(2 /*Unlock*/, texW, texH, 0, 0, userArg, &pitch, &texels);
        s_latchingTarget = previous;

        if (s_targetLatches[fnAddr]++ == 0)
        {
            LogLine("gx switch: render target %ux%u (GX format %u, flags 0x%X) drawn by its callback 0x%08X at its update, as "
                    "CGxDeviceD3d::ITexUpload 0x006A2D80 latches it (without it the switch never latched a target's "
                    "callback and the host sampled an image nothing had written, the indoor minimap's noise)",
                    texW, texH, At<uint32_t>(texture, off::kTexFormat), At<uint32_t>(texture, off::kTexFlags),
                    static_cast<uint32_t>(fnAddr));
        }
    }

    /// The texture's levels read through its callback into @p out, as they go into its TEX chunk (written once,
    /// straight from the client's texels). @p updating: called by the client's update of the texture (slot 0), not to
    /// send it at a bind.
    void CaptureLevelsFromUserFunc(void* device, void* texture, TexBlock& out, bool updating)
    {
        out.size   = 0;
        out.levels = 0;
        out.format = 0;
        out.texels = 0;
        if (!texture) return;
        const uintptr_t fnAddr = At<uintptr_t>(texture, off::kTexUserFunc);
        if (!fnAddr) return;
        // A render target has no texels to send: CGxDeviceD3d::ITexUpload 0x006A2D80 latches it but copies nothing
        // (`texels && !m_renderTarget`); the host makes it as a target. Its callback is latched at its update all the
        // same, as there, never at a bind.
        if (IsRenderTarget(texture))
        {
            if (updating) LatchRenderTarget(device, texture, fnAddr);
            return;
        }

        using TexUserFn = void(__cdecl*)(uint32_t cmd, uint32_t w, uint32_t h, uint32_t face, uint32_t mip, void* userArg,
                                           uint32_t* outPitch, const void** outTexels);
        using WhdFn = void(__fastcall*)(void* dev, void* edx, void* tex, uint32_t* w, uint32_t* h, uint32_t* baseMip, uint32_t* mipEnd);

        const uint64_t readStart   = QpcNow();
        uint64_t       callbackQpc = 0;
        auto*       userFunc  = reinterpret_cast<TexUserFn>(fnAddr);
        void*       userArg   = At<void*>(texture, off::kTexUserArg);
        const uint32_t texW   = At<uint32_t>(texture, off::kTexWidth);
        const uint32_t texH   = At<uint32_t>(texture, off::kTexHeight);
        const uint32_t target = At<uint32_t>(texture, off::kTexTarget);
        const uint32_t format = At<uint32_t>(texture, off::kTexFormat);
        const uint32_t dFmt   = At<uint32_t>(texture, off::kTexDataFormat);
        const uint32_t srcFmt = dFmt ? dFmt : format;
        const bool     tiled  = (At<uint32_t>(texture, off::kTexFlags) & 0x8000u) != 0;  // CGxTexFlags::m_bit15
        if (tiled && !updating)
        {
            // An atlas sent at a bind: the extension's copy, without latching its callback outside an update (which
            // would mark the atlas dirty and make the client reload all its tiles).
            std::lock_guard<std::mutex> lock(s_stateMutex);
            auto it = s_tileMirror.find(texture);
            if (it != s_tileMirror.end())
            {
                BlockFromMirror(it->second, out);
                return;
            }
        }

        uint32_t    pitch  = 0;
        const void* texels = nullptr;
        {
            const uint64_t c0 = QpcNow();
            userFunc(0 /*Lock*/, texW, texH, 0, 0, userArg, &pitch, &texels);
            callbackQpc += QpcNow() - c0;
        }
        // A skin-sheet recipe handed on Lock (wxl/m2/SkinSheetRecipe.hpp): the pitch's high byte announces it, its low
        // three bytes give its size; the level carries it with the recipe's magic as its format.
        if (!tiled && texels && (pitch & 0xFF000000u) == wxl::m2::skinsheet::kRecipePitchMask)
        {
            const uint32_t recipeBytes = pitch & 0x00FFFFFFu;
            if (recipeBytes > 0 && recipeBytes <= (4u << 20))
            {
                ReserveBlock(out, sizeof(cap::TextureLevel) + recipeBytes);
                uint8_t* dst = PutLevel(out, 0, 0, texW, texH, wxl::m2::skinsheet::kRecipeMagic, recipeBytes);
                if (dst) std::memcpy(dst, texels, recipeBytes);
                out.format = srcFmt;
            }
            {
                const uint64_t c0 = QpcNow();
                userFunc(2 /*Unlock*/, texW, texH, 0, 0, userArg, &pitch, &texels);
                callbackQpc += QpcNow() - c0;
            }
            auto* base = static_cast<uint8_t*>(texture);
            *reinterpret_cast<uint8_t*>(base + off::kTexNeedsCreation) = 0;
            *reinterpret_cast<uint8_t*>(base + off::kTexNeedsUpdate)   = 0;
            *reinterpret_cast<void**>(base + off::kTexApiData)         = reinterpret_cast<void*>(1);
            return;
        }

        uint32_t w = texW, h = texH, baseMip = 0, mipEnd = 1;
        if (g_customTables && g_customTables->mipRange)
        {
            g_customTables->mipRange(texture, &w, &h, &baseMip, &mipEnd);
        }
        else if (!g_customTables && device)
        {
            reinterpret_cast<WhdFn>(off::kITexWHDStartEnd)(device, nullptr, texture, &w, &h, &baseMip, &mipEnd);
        }
        const uint32_t faces = (target == off::kGxTexCubeMap) ? 6u : 1u;
        if (!tiled)
        {
            // Room for every level the callback may give, so the texels are written once, where they are sent from.
            size_t need = 0;
            for (uint32_t face = 0; face < faces; face++)
            {
                uint32_t mw = w ? w : 1u;
                uint32_t mh = h ? h : 1u;
                for (uint32_t mip = baseMip; mip < mipEnd; mip++)
                {
                    need += sizeof(cap::TextureLevel) + static_cast<size_t>(Pitch(srcFmt, mw)) * Rows(srcFmt, mh);
                    mw = mw > 1u ? (mw >> 1) : 1u;
                    mh = mh > 1u ? (mh >> 1) : 1u;
                }
            }
            ReserveBlock(out, need);
        }
        for (uint32_t face = 0; face < faces; face++)
        {
            uint32_t mw = w ? w : 1u;
            uint32_t mh = h ? h : 1u;
            for (uint32_t mip = baseMip; mip < mipEnd; mip++)
            {
                pitch  = 0;
                texels = nullptr;
                {
                    const uint64_t c0 = QpcNow();
                    userFunc(1 /*Latch*/, mw, mh, face, mip, userArg, &pitch, &texels);
                    callbackQpc += QpcNow() - c0;
                }
                if (tiled)
                {
                    // An atlas of the client's small textures (CTextureAtlas, CGxTexFlags::m_bit15): its callback
                    // ResolveMipLevel 0x004B5930 gives the one tile being updated, at the update rectangle, with the
                    // tile's own stride (ITexUpload does not offset the source for m_bit15), and outside an update a
                    // stride of 0 on a single texel. The tile goes into the extension's copy of the atlas, which is
                    // what is sent (reading the whole level from the tile's pointer gives barcode icons).
                    TileInto(texture, face, mip - baseMip, mw, mh, srcFmt, pitch, texels, mip);
                }
                else if (texels)
                {
                    const uint32_t packedPitch = Pitch(srcFmt, mw);
                    const uint32_t rows        = Rows(srcFmt, mh);
                    const uint32_t srcPitch    = pitch ? pitch : packedPitch;
                    uint8_t* dst = (packedPitch && rows)
                                       ? PutLevel(out, face, mip - baseMip, mw, mh, srcFmt, packedPitch * rows)
                                       : nullptr;
                    if (dst)
                    {
                        const auto* src = static_cast<const uint8_t*>(texels);
                        if (srcPitch == packedPitch)
                        {
                            std::memcpy(dst, src, static_cast<size_t>(packedPitch) * rows);
                        }
                        else
                        {
                            for (uint32_t r = 0; r < rows; r++)
                            {
                                std::memcpy(dst + static_cast<size_t>(r) * packedPitch, src + static_cast<size_t>(r) * srcPitch,
                                            packedPitch);
                            }
                        }
                    }
                }
                mw = mw > 1u ? (mw >> 1) : 1u;
                mh = mh > 1u ? (mh >> 1) : 1u;
            }
        }
        {
            const uint64_t c0 = QpcNow();
            userFunc(2 /*Unlock*/, texW, texH, 0, 0, userArg, &pitch, &texels);
            callbackQpc += QpcNow() - c0;
        }
        if (tiled)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            auto it = s_tileMirror.find(texture);
            if (it != s_tileMirror.end()) BlockFromMirror(it->second, out);
        }
        {
            const uint64_t total = QpcNow() - readStart;
            const uint64_t bytes = out.texels;
            ++s_reads;
            s_readBytesTotal += bytes;
            s_readQpcTotal += total;
            s_readCallbackQpcTotal += callbackQpc;
            s_frameReadBytes += bytes;
            s_frameReadQpc += total;
            if (total > s_slowestRead.totalQpc)
                s_slowestRead = { fnAddr, texW, texH, srcFmt, out.levels, bytes, total, callbackQpc, updating };
        }

        auto* base = static_cast<uint8_t*>(texture);
        *reinterpret_cast<uint8_t*>(base + off::kTexNeedsCreation) = 0;
        *reinterpret_cast<uint8_t*>(base + off::kTexNeedsUpdate)   = 0;
        *reinterpret_cast<void**>(base + off::kTexApiData)         = reinterpret_cast<void*>(1);
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
