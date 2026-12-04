// Data structures owned by ReplayExecutor across its replay, native-pass, and profiling translation units.

#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "wxl/host/capture/Format.hpp"
#include "wxl/vulkan/render/GxSession.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "wxl/vulkan/render/legacy/Dx9Interface.h"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::replay {

    struct SteadyCpu {
        uint32_t draws = 0;
        double   us    = 0;
        double   stepUs[GxSessionTimes::kDrawSteps] = {};
    };

    struct BoundStream {
        VkBuffer     buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        uint32_t     stride = 0;
    };

    struct GpuPool;

    struct BufferPoolCacheEntry {
        uint64_t                 version = 0;
        uint64_t                 bufId   = 0;
        const cap::BufferRecord* buf     = nullptr;
        GpuPool*                 pool    = nullptr;
    };

    struct BoundState {
        uint64_t         begun       = 0;
        VkPipeline       pipeline    = VK_NULL_HANDLE;
        bool             descriptors = false;
        bool             pushValid   = false;
        shaders::Dx9Push push        = {};
        bool             viewportValid = false, scissorValid = false;
        VkViewport       viewport = {};
        VkRect2D         scissor  = {};
        int64_t          cull = -1, front = -1, topology = -1, depthTest = -1, depthWrite = -1, depthCompare = -1;
        int64_t          depthBiasEnable = -1, depthBias = -1, blendFactor = -1;
        bool             stencilDefaultsSet = false;
        int64_t          stencilEnable = -1, stencilRef = -1;
        uint32_t         vertexCount = UINT32_MAX;
        VkBuffer         vertexBuffers[core::kMaxVertexBindings] = {};
        VkDeviceSize     vertexOffsets[core::kMaxVertexBindings] = {};
        VkBuffer         indexBuffer = VK_NULL_HANDLE;
        VkDeviceSize     indexOffset = 0;
        int64_t          indexType   = -1;
    };

    struct ProfDraw {
        double      us      = 0;
        uint32_t    count   = 0;
        uint32_t    gapBits = 0;
        std::string vs, ps, pass, what;
    };

    struct FrameGpuStats {
        uint32_t frame = 0, draws = 0, passes = 0, layoutChanges = 0, bufferBarriers = 0, targets = 0;
        uint64_t textureBytes = 0, poolCopyBytes = 0;
    };

    struct PassInfo {
        uint32_t draws = 0, width = 0, height = 0;
        bool     backbuffer = false;
        uint32_t shape      = 0;
    };

    struct FileClose {
        void operator()(FILE* file) const { std::fclose(file); }
    };

    struct NativeRun {
        cap::NativePassRecord record                             = {};
        cap::NativePassInput  inputs[cap::kNativePassMaxInputs]  = {};
        std::vector<uint8_t>  params;
        std::string           name;
        std::string           strings[cap::kNativePassMaxInputs];
    };

    struct NativeStampSlot {
        const void*           slot  = nullptr;
        std::vector<uint32_t> names;
        bool                  reset = true;
    };

    struct NativeVolume {
        std::string            extension;
        cap::NativeVolumeShape shape;
        rhi::Buffer            buffer;
        rhi::Image             image;
        VkImageView            view    = VK_NULL_HANDLE;
        uint32_t               slot    = core::kNoSlot;
        VkImageLayout          layout  = VK_IMAGE_LAYOUT_UNDEFINED;
        bool                   written = true;
        uint64_t               bytes   = 0;
    };

    struct NativeImage {
        rhi::Image                 image;
        VkImageView                view = VK_NULL_HANDLE;
        uint32_t                   slot = core::kNoSlot;
        std::vector<VkImageView>   levelViews;
        std::vector<uint32_t>      levelSlots;
        std::vector<VkImageLayout> layouts;
        uint32_t                   width = 0, height = 0, depth = 1, levels = 0;
        VkFormat                   format = VK_FORMAT_UNDEFINED;
        uint64_t                   bytes  = 0;
    };

    struct NativeFile {
        NativeImage image;
        bool        ok = false;
        std::string why;
    };

} // namespace wxl::vulkan::render::replay
