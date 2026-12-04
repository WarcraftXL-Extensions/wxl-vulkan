// What the capture does with the client's textures: their format tables (TexelLevels.cpp), the blocks their texels are
// written into once and sent from (TexelBlocks.cpp), the levels read through the client's callbacks
// (TexelLevels.cpp), and the TEX chunk of a texture sent at its bind (TextureRecords.cpp). It does not read a render
// target back (Readback.hpp) and does not decide when a texture is sent: Draw and the client's upload events do.

#pragma once

#include "gx/capture/CaptureState.hpp"
#include "gx/capture/CaptureCosts.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    // TexelBlocks.cpp
    TexBlock AcquireBlock(size_t need);
    void ReleaseBlock(TexBlock&& block);
    void TrimBlockPool();
    void ReserveBlock(TexBlock& block, size_t need);

    // TexelLevels.cpp
    uint32_t Pitch(uint32_t format, uint32_t width);
    uint32_t Rows(uint32_t format, uint32_t height);

    /// CGxTexFlags::m_renderTarget, bit 7 of CGxTex::m_flags (+0x2C) (client Engine/Source/Gx/CGxTexFlags.h).
    inline bool IsRenderTarget(const void* texture) { return (At<uint32_t>(texture, off::kTexFlags) & 0x80u) != 0; }

    uint8_t* PutLevel(TexBlock& out, uint32_t face, uint32_t mip, uint32_t width, uint32_t height, uint32_t format, uint32_t size);
    void BlockFromMirror(const std::vector<DirectTexLevel>& levels, TexBlock& out);
    void CaptureLevelsFromUserFunc(void* device, void* texture, TexBlock& out, bool updating = false);

    // TextureRecords.cpp
    void EmitTextureBlock(const cap::TextureRecord& record, const TexBlock& block);
    void Texture(const void* device, const void* texture);
} // namespace wxl::vulkan::extension::gx::capture_internal
