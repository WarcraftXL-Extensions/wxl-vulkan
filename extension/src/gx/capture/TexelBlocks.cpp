// The blocks a texture's levels are written into: a texture's TEX chunk body (level headers then packed
// texels) written once from the client's callback, and a pool of the blocks already sent so the next textures reuse
// their memory. It reads no texel itself and does not send a block: TexelLevels.cpp fills them, TextureRecords.cpp
// sends them.

#include "gx/capture/Textures.hpp"

namespace wxl::vulkan::extension::gx::capture_internal
{
    /// What the pool of sent blocks keeps (estimated, not measured: a world's entry updates then binds its textures
    /// one after the other, the largest about 11 MiB). Only blocks of 64 KiB or more are kept: the heap hands a block
    /// of 512 KiB or more out of VirtualAlloc, and each first write to its pages is a fault; the small ones come warm from the heap anyway.
    constexpr size_t   kBlockPoolBytes = 16u << 20;
    constexpr size_t   kBlockPoolCount = 32;
    constexpr size_t   kBlockPoolMin   = 64u << 10;
    size_t             s_blockPoolBytes = 0;

    /// A block of at least @p need bytes, empty: one of the pool's when one fits without wasting more than its size again.
    TexBlock AcquireBlock(size_t need)
    {
        TexBlock block;
        {
            std::lock_guard<std::mutex> lock(s_blockMutex);
            size_t best = s_blockPool.size();
            for (size_t i = 0; i < s_blockPool.size(); ++i)
            {
                const size_t cap = s_blockPool[i].capacity;
                if (cap >= need && cap <= 2 * need + kBlockPoolMin && (best == s_blockPool.size() || cap < s_blockPool[best].capacity))
                    best = i;
            }
            if (best != s_blockPool.size())
            {
                block = std::move(s_blockPool[best]);
                s_blockPool[best] = std::move(s_blockPool.back());
                s_blockPool.pop_back();
                s_blockPoolBytes -= block.capacity;
            }
        }
        if (!block.bytes && need)
        {
            block.bytes.reset(new (std::nothrow) uint8_t[need]);  // not value-initialised: no zero fill
            block.capacity = block.bytes ? need : 0;
        }
        block.size = 0;
        block.levels = 0;
        block.format = 0;
        block.texels = 0;
        return block;
    }

    /// A block sent (or no longer needed): kept for the next texture while the pool has room, else freed.
    void ReleaseBlock(TexBlock&& block)
    {
        if (!block.bytes || block.capacity < kBlockPoolMin) return;
        std::lock_guard<std::mutex> lock(s_blockMutex);
        if (s_blockPool.size() >= kBlockPoolCount || s_blockPoolBytes + block.capacity > kBlockPoolBytes) return;
        s_blockPoolBytes += block.capacity;
        s_blockPool.push_back(std::move(block));
    }

    /// The pool emptied (the stream stopped).
    void TrimBlockPool()
    {
        std::lock_guard<std::mutex> lock(s_blockMutex);
        s_blockPool.clear();
        s_blockPoolBytes = 0;
    }

    /// @p block emptied with room for @p need bytes (a block from the pool when it has none).
    void ReserveBlock(TexBlock& block, size_t need)
    {
        if (block.capacity < need)
        {
            ReleaseBlock(std::move(block));
            block = AcquireBlock(need);
        }
        block.size = 0;
        block.levels = 0;
        block.format = 0;
        block.texels = 0;
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
