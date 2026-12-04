// The capture's public API, what the client does to its objects between draws: pools created or resized, textures
// updated or destroyed, buffers locked and written, pools released, the gamma changed. Each one keeps the capture's caches
// and the extension's copies right; none writes a draw.

#include "gx/GxCapture.hpp"
#include "gx/capture/CaptureCosts.hpp"
#include "gx/capture/FrameStream.hpp"
#include "gx/capture/Resources.hpp"
#include "gx/capture/Textures.hpp"

namespace wxl::vulkan::extension::gx::capture
{
    using namespace wxl::vulkan::extension::gx::capture_internal;

    void PoolCreatedOrResized(void* pool, uint32_t size)
    {
        if (!pool) return;
        const bool knownToHost = s_pools.contains(pool);
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            if (size > 0)
            {
                PoolMirror& m = s_mirror[pool];
                m.bytes.assign(size, 0);
                m.known.clear();
            }
            else
            {
                s_mirror.erase(pool);
            }
            std::erase(s_livePreFrameDirtyPools, pool);
        }
        // A pool the host never received needs no destroy: it is sent whole at its first draw, at its new size.
        ForgetPool(pool, knownToHost);
    }

    void TexUploadDirect(void* device, void* texture)
    {
        if (!texture) return;
        CpuTimer cpuTimer(kCostUpload);
        ++s_frameUploads;
        ++s_uploadsByCallback[At<uintptr_t>(texture, off::kTexUserFunc)];
        TexBlock block;
        CaptureLevelsFromUserFunc(device, texture, block, true);
        if (block.levels)
        {
            // Updated again before its bind: the earlier texels give their block back.
            std::lock_guard<std::mutex> lock(s_stateMutex);
            std::swap(s_directTextures[texture], block);
        }
        ReleaseBlock(std::move(block));
        // Sent again from these texels at its next bind. Not put on the list of textures to send again at the next
        // frame's start (the D3D9 mirror's way, which reads the texture back then): with the texels already taken
        // here, that list made the next bind latch the callback a second time, outside the update (an atlas
        // latched outside an update marks itself dirty, ResolveMipLevel 0x004B5930, and TextureGetGxTex reloads its
        // 64 tiles: 214 009 atlas uploads in 60 s in a city, the loop running at every frame).
        Unknown(s_texturesKnown, texture);
    }

    void GammaUpdated() { s_gammaDirty = true; }


    void Locked(void* buf, const char* data)
    {
        if (!buf || !data) return;
        std::lock_guard<std::mutex> lock(s_stateMutex);
        s_locked[buf] = data;
    }

    void Unlocking(void* buf)
    {
        if (!buf) return;
        const char* data = nullptr;
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            auto found = s_locked.find(buf);
            if (found == s_locked.end()) return;
            data = found->second;
            s_locked.erase(found);
        }

        const void*    pool  = At<const void*>(buf, off::kBufPool);
        const uint32_t index = At<uint32_t>(buf, off::kBufIndex);
        const uint32_t size  = At<uint32_t>(buf, off::kBufSize);

        bool patched = false;
        if (s_inFrame)
        {
            CpuTimer cpuTimer(kCostData);
            Pool(pool);
            PoolBytes(pool);
            patched = PatchWritten(pool, index, size, data);
            if (!patched) Data(pool, index, size, cap::kDataWritten, data);
        }
        else if (s_state == State::LiveMirror)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_livePreFrameDirtyPools.push_back(pool);
        }
        if ((g_mirror || g_directMode) && !patched) MirrorRange(pool, index, size, data);
    }

    void BufData(void* buf, const void* data, uint32_t size, uint32_t offset)
    {
        if (!buf || !data || !size) return;
        const void*    pool  = At<const void*>(buf, off::kBufPool);
        const uint32_t index = At<uint32_t>(buf, off::kBufIndex) + offset;
        bool patched = false;
        if (s_inFrame)
        {
            CpuTimer cpuTimer(kCostData);
            Pool(pool);
            PoolBytes(pool);
            patched = PatchWritten(pool, index, size, static_cast<const char*>(data));
            if (!patched) Data(pool, index, size, cap::kDataWritten, data);
        }
        else if (s_state == State::LiveMirror)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_livePreFrameDirtyPools.push_back(pool);
        }
        if ((g_mirror || g_directMode) && !patched) MirrorRange(pool, index, size, static_cast<const char*>(data));
    }

    bool BufferOfPool(const void* buf, const void* pool)
    {
        if (!buf || !pool) return false;
        const auto it = s_bufs.find(buf);
        if (it == s_bufs.end() || it->second.size() != sizeof(cap::BufferRecord)) return false;
        cap::BufferRecord record = {};
        std::memcpy(&record, it->second.data(), sizeof(record));
        return record.pool == Id(pool);
    }

    void PoolReleased(void* pool)
    {
        if (!pool) return;
        const bool knownToHost = s_pools.contains(pool);
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_mirror.erase(pool);
            std::erase(s_livePreFrameDirtyPools, pool);
        }
        ForgetPool(pool, knownToHost);
    }

    void TexUpdated(void* texture)
    {
        if (!texture) return;
        if (s_inFrame)
        {
            Unknown(s_texturesKnown, texture);
        }
        else if (s_state == State::LiveMirror)
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_livePreFrameUpdatedTex.push_back(texture);
        }
    }

    void TexDestroyed(void* texture)
    {
        if (!texture) return;
        Unknown(s_texturesKnown, texture);
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_directTextures.erase(texture);
            s_tileMirror.erase(texture);
            std::erase(s_livePreFrameUpdatedTex, texture);
        }
        // Told even when the capture had already marked it to be sent again: the host ignores an id it does not hold.
        if (s_state != State::LiveMirror) return;
        // As ForgetPool: inside a frame the destroy goes in at this point of the stream, so a texture the client
        // makes next at the same address (CGxTex are reused) is not dropped by a destroy told after it.
        if (s_inFrame)
        {
            const size_t st = s_out.Begin(cap::kChunkDestroyTex);
            s_out.Put64(Id(texture));
            s_out.End(st);
        }
        else
        {
            std::lock_guard<std::mutex> lock(s_stateMutex);
            s_liveDestroyedTex.push_back(Id(texture));
        }
    }
} // namespace wxl::vulkan::extension::gx::capture
