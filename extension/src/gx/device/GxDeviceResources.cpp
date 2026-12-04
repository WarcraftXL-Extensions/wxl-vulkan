// Pools, buffers, textures, shaders and shadow constants of the client's CGxDevice without D3D9.
//
// Extracted from GxDeviceVk.cpp so resource management and vtable/display lifecycle stay in separate modules.

#include "gx/device/GxDeviceInternal.hpp"

namespace wxl::vulkan::extension::gx::vkdevice::internal
{
    namespace
    {
        struct ShadowConstants
        {
            float    constants[256 * 4];
            uint32_t dirtyMax;
            uint32_t dirtyMin;
        };
        static_assert(sizeof(ShadowConstants) == 0x1008);

        ShadowConstants& ShadowOf(uint32_t target) { return reinterpret_cast<ShadowConstants*>(kShadowConstants)[target ? 0 : 1]; }
    }

    void FlushShadowConstants()
    {
        for (uint32_t stage : { 0u, 1u })  // 0 vertex, 1 pixel
        {
            ShadowConstants& s = ShadowOf(stage);
            if (s.dirtyMin <= s.dirtyMax && s.dirtyMax < 256)
                cap::Registers(stage, s.dirtyMin, s.dirtyMax - s.dirtyMin + 1, &s.constants[s.dirtyMin * 4]);
            s.dirtyMin = 255;
            s.dirtyMax = 0;
        }
    }

    uint8_t* Backing(void* pool, uint32_t& size)
    {
        size = 0;
        if (!pool) return nullptr;
        const int32_t want = gxd::Field<int32_t>(pool, off::CGxPool::fields::m_size);
        if (want <= 0) return nullptr;
        void*& api = gxd::Field<void*>(pool, off::CGxPool::fields::m_apiSpecific);
        void*& mem = gxd::Field<void*>(pool, off::CGxPool::fields::m_mem);
        auto   it  = B().backings.find(pool);
        if (!api || it == B().backings.end() || it->second.size() != static_cast<size_t>(want))
        {
            std::vector<uint8_t>& bytes = B().backings[pool];
            bytes.assign(static_cast<size_t>(want), 0);
            api = bytes.data();
            mem = bytes.data();
            if (!B().tearingDown) cap::PoolCreatedOrResized(pool, static_cast<uint32_t>(want));
            size = static_cast<uint32_t>(want);
            return bytes.data();
        }
        mem  = it->second.data();
        size = static_cast<uint32_t>(it->second.size());
        return it->second.data();
    }

    void __fastcall VkITexMarkAsUpdated(void* self, void*, void* tex)
    {
        if (!tex || !gxd::Field<uint8_t>(tex, off::CGxTex::fields::m_needsUpdate)) return;
        if (!B().tearingDown) cap::TexUploadDirect(self, tex);
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(kBaseTexMarkAsUpdated)(self, nullptr, tex);
    }

    void CreateDeviceObjects(void* self, const void* format)
    {
        reinterpret_cast<void(__fastcall*)(void*, void*, const void*)>(kBaseICursorCreate)(self, nullptr, format);
        auto** vertex = reinterpret_cast<void**>(kUiVertexShaders);
        auto** pixel  = reinterpret_cast<void**>(kUiPixelShader);
        if (!vertex[0] && !vertex[1]) VkShaderCreate(self, nullptr, vertex, kShaderVertex, "Shaders\\Vertex", "UI", 2);
        if (!*pixel) VkShaderCreate(self, nullptr, pixel, kShaderPixel, "Shaders\\Pixel", "UI", 1);
    }

    void DestroyDeviceObjects(void* self)
    {
        auto** vertex = reinterpret_cast<void**>(kUiVertexShaders);
        for (int i = 0; i < 2; ++i)
            if (vertex[i]) VkShaderDestroy(self, nullptr, &vertex[i]);
        auto** pixel = reinterpret_cast<void**>(kUiPixelShader);
        if (*pixel) VkShaderDestroy(self, nullptr, pixel);
        reinterpret_cast<void(__fastcall*)(void*, void*)>(kBaseICursorDestroy)(self, nullptr);
    }

    int32_t __fastcall VkPoolSizeSet(void*, void*, void* pool, uint32_t size)
    {
        if (!pool) return 0;
        gxd::Field<int32_t>(pool, off::CGxPool::fields::m_size) = static_cast<int32_t>(size);
        uint32_t made = 0;
        if (size) Backing(pool, made);
        else
        {
            B().backings.erase(pool);
            gxd::Field<void*>(pool, off::CGxPool::fields::m_apiSpecific) = nullptr;
            gxd::Field<void*>(pool, off::CGxPool::fields::m_mem)         = nullptr;
            if (!B().tearingDown) cap::PoolCreatedOrResized(pool, 0);
        }
        return 1;
    }

    void __fastcall VkPoolDestroy(void* self, void*, void* pool)
    {
        if (!pool) return;
        if (self)
        {
            for (uint32_t i = 0; i < 14; ++i)
            {
                void*& attrib = gxd::Field<void*>(self, off::CGxDevice::fields::m_primVertexFormatBuf + i * sizeof(void*));
                if (cap::BufferOfPool(attrib, pool)) attrib = nullptr;
            }
            for (size_t field : { off::CGxDevice::fields::m_primVertexBuf, off::CGxDevice::fields::m_primIndexBuf })
            {
                void*& buf = gxd::Field<void*>(self, field);
                if (cap::BufferOfPool(buf, pool)) buf = nullptr;
            }
        }
        if (!B().tearingDown) cap::PoolReleased(pool);
        B().backings.erase(pool);
        gxd::Field<void*>(pool, off::CGxPool::fields::m_mem)         = nullptr;
        gxd::Field<void*>(pool, off::CGxPool::fields::m_apiSpecific) = nullptr;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(kBasePoolDestroy)(self, nullptr, pool);
    }

    namespace
    {
        // Advance a kPoolUsageStream pool's write cursor (wrapping to 0 on overflow), matching CGxDeviceD3d::BufLock.
        // Used by both VkBufLock and VkBufData (at offset 0) so stream index/vertex updates via BufData (e.g.
        // DayNight::RenderSky's sky/cloud domes) never reuse a stale m_index near poolSize and overflow the pool.
        void AllocateStreamSlot(void* pool, void* buf, uint32_t poolSize, uint32_t minSize)
        {
            const uint32_t bufSize  = gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_size);
            const uint32_t size     = bufSize >= minSize ? bufSize : minSize;
            const uint32_t itemSize = gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_itemSize);
            if (!itemSize || gxd::Field<uint32_t>(pool, off::CGxPool::fields::m_usage) != kPoolUsageStream) return;
            int32_t&       poolOffset = gxd::Field<int32_t>(pool, off::CGxPool::fields::m_offset);
            const uint32_t curOffset  = poolOffset > 0 ? static_cast<uint32_t>(poolOffset) : 0u;
            const uint32_t from       = itemSize + curOffset - 1u;
            const uint32_t index      = from - from % itemSize;
            if (index + size > poolSize)
            {
                gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_hasData) = 0;
                gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_index)  = 0;
                poolOffset                                               = static_cast<int32_t>(size);
            }
            else
            {
                gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_index) = index;
                poolOffset                                              = static_cast<int32_t>(index + size);
            }
        }
    }

    char* __fastcall VkBufLock(void* self, void*, void* buf)
    {
        if (!buf) return nullptr;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(kBaseBufLock)(self, nullptr, buf);
        void*          pool     = gxd::Field<void*>(buf, off::CGxBuf::fields::m_pool);
        const uint32_t size     = gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_size);
        uint32_t       poolSize = 0;
        uint8_t*       bytes    = Backing(pool, poolSize);

        if (bytes) AllocateStreamSlot(pool, buf, poolSize, size);

        const uint32_t index = gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_index);
        char*          ptr   = nullptr;
        if (bytes && index <= poolSize && size <= poolSize - index)
            ptr = reinterpret_cast<char*>(bytes + index);
        else
        {
            auto& emergency = B().emergency;
            if (emergency.size() < size) emergency.resize(size ? size : 64);
            ptr = reinterpret_cast<char*>(emergency.data());
        }
        cap::Locked(buf, ptr);
        return ptr;
    }

    int32_t __fastcall VkBufUnlock(void* self, void*, void* buf, uint32_t size)
    {
        if (!buf) return 1;
        reinterpret_cast<int32_t(__fastcall*)(void*, void*, void*, uint32_t)>(kBaseBufUnlock)(self, nullptr, buf, size);
        cap::Unlocking(buf);
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_hasData) = 1;
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_valid)   = 1;
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_dirty)   = 0;
        return 1;
    }

    void __fastcall VkBufData(void* self, void*, void* buf, const void* data, uint32_t size, uint32_t offset)
    {
        if (!buf) return;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*, const void*, uint32_t, uint32_t)>(kBaseBufData)(self, nullptr, buf, data, size,
                                                                                                                 offset);
        if (data && size)
        {
            void*    pool     = gxd::Field<void*>(buf, off::CGxBuf::fields::m_pool);
            uint32_t poolSize = 0;
            uint8_t* bytes    = Backing(pool, poolSize);
            if (bytes && offset == 0) AllocateStreamSlot(pool, buf, poolSize, size);
            const uint32_t index = gxd::Field<uint32_t>(buf, off::CGxBuf::fields::m_index);
            if (bytes && index + offset <= poolSize && size <= poolSize - (index + offset)) std::memcpy(bytes + index + offset, data, size);
            cap::BufData(buf, data, size, offset);
        }
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_hasData) = 1;
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_valid)   = 1;
        gxd::Field<uint8_t>(buf, off::CGxBuf::fields::m_dirty)   = 0;
    }

    void __fastcall VkTexDestroy(void* self, void*, void* tex)
    {
        if (!tex) return;
        if (!B().tearingDown) cap::TexDestroyed(tex);
        gxd::Field<void*>(tex, off::CGxTex::fields::m_apiSpecificData)  = nullptr;
        gxd::Field<void*>(tex, off::CGxTex::fields::m_apiSpecificData2) = nullptr;
        reinterpret_cast<void(__fastcall*)(void*, void*, void*)>(kBaseTexDestroy)(self, nullptr, tex);
    }

    int32_t __fastcall VkTexCopy(void* self, void*, void* dest, const int32_t* destPos, const int32_t* srcPos, const int32_t* size,
                                 uint32_t level, uint32_t plane)
    {
        cap::Copy(self, dest, destPos, srcPos, size, level, plane);
        return 1;
    }

    int32_t __fastcall VkTexStretch(void* self, void*, void* dest, const int32_t* destRect, const int32_t* srcRect, uint32_t level,
                                    uint32_t face)
    {
        cap::Stretch(self, dest, destRect, srcRect, level, face);
        return 1;
    }

    void __fastcall VkIShaderCreate(void* self, void*, void* shader)
    {
        if (!shader) return;
        gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_valid) = 0;
        if (!gxd::HasContext(self)) return;
        gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_loaded) = 1;
        if (gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_code_m_count) && gxd::Field<void*>(shader, off::CGxShader::fields::m_code_m_data))
        {
            gxd::Field<void*>(shader, off::CGxShader::fields::m_apiSpecific) = reinterpret_cast<void*>(1);
            gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_valid)    = 1;
        }
    }

    void __fastcall VkShaderCreate(void* self, void*, void** shaders, int32_t target, const char* path, const char* name, uint32_t perms)
    {
        reinterpret_cast<void(__fastcall*)(void*, void*, void**, int32_t, const char*, const char*, uint32_t)>(kBaseShaderCreate)(
            self, nullptr, shaders, target, path, name, perms);
        if (perms == 1 && shaders && shaders[0] && !gxd::Field<uint32_t>(shaders[0], off::CGxShader::fields::m_loaded) &&
            (target == kShaderVertex || target == kShaderPixel))
            VkIShaderCreate(self, nullptr, shaders[0]);
    }

    void __fastcall VkShaderDestroy(void* self, void*, void** shaderRef)
    {
        if (shaderRef && *shaderRef)
        {
            void*         shader = *shaderRef;
            const int32_t target = gxd::Field<int32_t>(shader, off::CGxShader::fields::m_target);
            if ((target == kShaderVertex || target == kShaderPixel) && gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_refCount) == 1)
            {
                gxd::Field<void*>(shader, off::CGxShader::fields::m_apiSpecific) = nullptr;
                gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_loaded)   = 0;
            }
        }
        reinterpret_cast<void(__fastcall*)(void*, void*, void**)>(kBaseShaderDestroy)(self, nullptr, shaderRef);
    }

    int32_t __fastcall VkIShaderReload(void* self, void*, void* shader, uint32_t a, uint32_t b)
    {
        if (!shader) return 0;
        const int32_t target = gxd::Field<int32_t>(shader, off::CGxShader::fields::m_target);
        if ((target == kShaderVertex || target == kShaderPixel) && gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_refCount) == 1)
        {
            gxd::Field<void*>(shader, off::CGxShader::fields::m_apiSpecific) = nullptr;
            gxd::Field<uint32_t>(shader, off::CGxShader::fields::m_loaded)   = 0;
        }
        reinterpret_cast<void(__fastcall*)(void*, void*, void**, int32_t, uint32_t, uint32_t, uint32_t)>(kBaseShaderLoad)(self, nullptr, &shader,
                                                                                                                         target, a, b, 1);
        VkIShaderCreate(self, nullptr, shader);
        return 1;
    }

    void __fastcall VkShaderConstantsSet(void* self, void*, int32_t target, uint32_t index, const float* constants, uint32_t count)
    {
        reinterpret_cast<void(__fastcall*)(void*, void*, int32_t, uint32_t, const float*, uint32_t)>(kBaseShaderConstSet)(
            self, nullptr, target, index, constants, count);
    }
}
