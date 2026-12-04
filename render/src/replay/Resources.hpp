// What the executor keeps of the stream's resources: the translated programs, the pools (with the bytes the host
// holds and the stream pools' spans in the frame's staging ring) and the textures. Used by the live switch session and
// by wxl-vulkan-gx-replay alike.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "wxl/host/capture/Format.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/legacy/Dx9Translate.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::replay {

    struct TranslatedShader {
        int32_t                target = 0;
        bool                   valid = false;
        legacy::Dx9Translation translation;
        uint64_t               codeKey = 0;  ///< Pipelines::CodeKey of the SPIR-V, once
        uint64_t               dx9Hash = 0;  ///< the bytecode's hash, its key in the shader pack (Dx9KeyOf)
        uint32_t               dx9Size = 0;  ///< the bytecode's size
        /// A pixel program that writes oC0: the same module without the alpha test, for the draws whose key has the
        /// test off (Dx9TranslateOptions::alphaTest). Empty otherwise.
        legacy::Dx9Translation noAlphaTest;
        uint64_t               noAlphaTestKey = 0;
        std::string            name;
        std::string            error;
    };

    /// Bytes of a stream pool written this frame, read by the draws where they lie in the frame's staging ring.
    struct HostSpan {
        uint32_t     offset = 0;  ///< in the pool
        uint32_t     size   = 0;
        VkBuffer     buffer = VK_NULL_HANDLE;
        VkDeviceSize at     = 0;  ///< in buffer
    };

    struct GpuPool {
        cap::PoolRecord      record = {};
        rhi::Buffer          gpuBuffer;
        std::vector<uint8_t> cpuMirror;
        std::vector<HostSpan> spans;       ///< stream pools: this frame's writes (spansSerial)
        uint64_t             spansSerial = 0;
        bool                 gpuStale    = false;  ///< bytes written to cpuMirror the GPU buffer does not hold
    };

    struct GpuTexture {
        cap::TextureRecord record = {};
        rhi::Image         image;
        VkImageView        sampledView = VK_NULL_HANDLE;
        VkImageView        rtView = VK_NULL_HANDLE;
        uint32_t           bindlessSlot = core::kNoSlot;
        uint32_t           samplerSlot = core::kNoSlot;
        VkImageLayout      layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool               isDepth = false;
        uint32_t           mipCount = 1;
        uint32_t           layerCount = 1;
    };

} // namespace wxl::vulkan::render::replay
