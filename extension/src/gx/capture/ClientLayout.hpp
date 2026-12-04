// Where the capture reads the client's structures (CGxDevice, CGxDeviceD3d, CGxBuf, CGxPool, CGxTex, CGxShader): the
// offsets checked against WoW 3.3.5 (12340), and the three readers that fetch a field at an offset.
// It holds no state and does not call the client: a bench or a test that fakes the structures reads them the same way.
// Offsets come from wxl-sdk/include/wxl/offsets/CGx*.hpp.

#pragma once

#include <cstdint>
#include <cstring>

namespace wxl::vulkan::extension::gx::capture_internal
{
    // Offsets checked against WoW 3.3.5 (12340), in wxl-sdk/include/wxl/offsets/CGx*.hpp.
    namespace off
    {
        // Static texture format tables (CGxDevice.hpp)
        constexpr uintptr_t kTexFormatBitDepth      = 0x00A2DAF8;
        constexpr uintptr_t kTexFormatBlockSize     = 0x00A2DB2C;
        constexpr uintptr_t kTexFormatBytesPerBlock = 0x00A2DB60;
        constexpr uint32_t  kTexFormatsLast         = 13;
        constexpr uint32_t  kGxTexCubeMap           = 1;
        constexpr uint32_t  kGxTexD24X8             = 12;
        constexpr uint32_t  kPoolUsageStatic        = 0;
        constexpr uint32_t  kPoolTargetVertex       = 0;

        // CGxDevice
        constexpr uint32_t kCurWindowRect      = 0x174; // float[4] minY,minX,maxY,maxX
        constexpr uintptr_t kShadowConstants   = 0x00C5DFE0; // ShadowConstants[2] (0=PS, 1=VS)
        constexpr uint32_t kApi                = 0x1B4; // uint32
        constexpr uint32_t kMultisampleCount   = 0x1BC + 0x20; // CGxFormat::m_multisampleCount
        constexpr uint32_t kGammaRamp          = 0x354; // 3 * 256 uint16
        constexpr uint32_t kFrameCount         = 0xF68; // int32
        constexpr uint32_t kViewport           = 0xF70; // float[6]
        constexpr uint32_t kProjection         = 0xF88; // float[16]
        constexpr uint32_t kProjNative         = 0xFC8; // float[16]
        constexpr uint32_t kXforms             = 0x1008; // 11 * 0x118
        constexpr uint32_t kTexGen             = 0x1C10; // 8 * 0x118
        constexpr uint32_t kMatrixStackStride  = 0x118; // m_level +0x0, m_mtx +0x8
        constexpr uint32_t kClipPlaneMask      = 0x24D0;
        constexpr uint32_t kClipPlane          = 0x24D4; // 6 * 16 bytes
        constexpr uint32_t kScissorRect        = 0x2538; // float[4]
        constexpr uint32_t kLights             = 0x2548; // 4 * 0x48
        constexpr uint32_t kLightStride        = 0x48;
        constexpr uint32_t kAppMasterEnables   = 0x2758;
        constexpr uint32_t kHwMasterEnables    = 0x275C;
        constexpr uint32_t kPrimAttrib         = 0x2790; // 14 * 0x10
        constexpr uint32_t kPrimAttribBuf      = 0x2870; // 14 * 4
        constexpr uint32_t kPrimVertexMask     = 0x28A8;
        constexpr uint32_t kPrimVertexFormat   = 0x28B0;
        constexpr uint32_t kPrimVertexBuf      = 0x28B4;
        constexpr uint32_t kPrimVertexSize     = 0x28B8;
        constexpr uint32_t kPrimIndexBuf       = 0x28BC;
        constexpr uint32_t kAppRsCount         = 0x28F0;
        constexpr uint32_t kAppRsData          = 0x28F4; // stride 0x18
        constexpr uint32_t kAppRsStride        = 0x18;
        constexpr uint32_t kTextureTarget      = 0x2910; // 2 * 0xC

        // CGxDeviceD3d
        constexpr uint32_t kD3dDevice          = 0x397C;

        // CGxBuf
        constexpr uint32_t kBufPool            = 0x08;
        constexpr uint32_t kBufItemSize        = 0x0C;
        constexpr uint32_t kBufItemCount       = 0x10;
        constexpr uint32_t kBufSize            = 0x14;
        constexpr uint32_t kBufIndex           = 0x18;

        // CGxPool
        constexpr uint32_t kPoolTarget         = 0x08;
        constexpr uint32_t kPoolUsage          = 0x0C;
        constexpr uint32_t kPoolSize           = 0x10;
        constexpr uint32_t kPoolApiSpecific    = 0x14;
        constexpr uint32_t kPoolHint           = 0x2C;

        // CGxTex
        constexpr uint32_t kTexWidth           = 0x14;
        constexpr uint32_t kTexHeight          = 0x18;
        constexpr uint32_t kTexDepth           = 0x1C;
        constexpr uint32_t kTexTarget          = 0x20;
        constexpr uint32_t kTexFormat          = 0x24;
        constexpr uint32_t kTexDataFormat      = 0x28;
        constexpr uint32_t kTexFlags           = 0x2C;
        constexpr uint32_t kTexUserArg         = 0x30;
        constexpr uint32_t kTexUserFunc        = 0x34;
        constexpr uint32_t kTexApiData         = 0x38;
        constexpr uint32_t kTexNeedsUpdate     = 0x5A;
        constexpr uint32_t kTexNeedsCreation   = 0x5B;
        constexpr uintptr_t kITexWHDStartEnd   = 0x006A5EF0;

        // CGxShader
        constexpr uint32_t kShaderKeyStr       = 0x18;
        constexpr uint32_t kShaderApiSpecific  = 0x20;
        constexpr uint32_t kShaderTarget       = 0x24;
        constexpr uint32_t kShaderUnk3C        = 0x3C;
        constexpr uint32_t kShaderUnk40        = 0x40;
        constexpr uint32_t kShaderUnk44        = 0x44;
        constexpr uint32_t kShaderUnk46        = 0x46;
        constexpr uint32_t kShaderCodeCount    = 0x4C;
        constexpr uint32_t kShaderCodeData     = 0x50;
    } // namespace off

    template <class T>
    T At(const void* base, uint32_t offset)
    {
        T value;
        std::memcpy(&value, static_cast<const uint8_t*>(base) + offset, sizeof(T));
        return value;
    }

    inline const uint8_t* PtrAt(const void* base, uint32_t offset)
    {
        return static_cast<const uint8_t*>(base) + offset;
    }

    inline uint64_t Id(const void* ptr)
    {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    }
} // namespace wxl::vulkan::extension::gx::capture_internal
