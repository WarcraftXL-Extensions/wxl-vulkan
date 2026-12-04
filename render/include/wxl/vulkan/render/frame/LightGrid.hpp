// Clustered Forward+ 3D Light Grid:
// divides the view frustum into a 3D froxel grid (tilesX x tilesY x slicesZ) with logarithmic Z slicing,
// builds view-space cluster AABBs and culls point/spot lights in Vulkan 1.3 SM 6.6 compute shaders,
// and exposes compacted light index lists via Buffer Device Addresses (BDA) for native shading passes.

#ifndef WXL_VULKAN_RENDER_FRAME_LIGHTGRID_HPP
#define WXL_VULKAN_RENDER_FRAME_LIGHTGRID_HPP

#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/frame/FrameGraph.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"

namespace wxl::vulkan::render::frame {

    /// Hard upper bound on lights stored per cluster (matches kMaxLocalLights in LightGrid.hlsl).
    constexpr uint32_t kMaxLightsPerClusterLimit = 128u;

    /// Point/spot light record uploaded to the GPU light buffer (48 bytes, matches ECS PointLight + _lgt.wdt lamps).
    struct alignas(16) GpuPointLight {
        float position[3] = { 0.0f, 0.0f, 0.0f }; ///< World-space position (yards).
        float radius = 0.0f;                       ///< Influence radius (yards; <= 0 disables the light).
        float color[3] = { 1.0f, 1.0f, 1.0f };    ///< Linear RGB color.
        float intensity = 1.0f;                    ///< Luminous intensity multiplier.
        uint32_t flags = 0u;                       ///< Light type and behavior flags.
        uint32_t pad[3] = { 0u, 0u, 0u };         ///< Reserved / spot cone parameters.
    };
    static_assert(sizeof(GpuPointLight) == 48, "GpuPointLight must be 48 bytes to match LightGrid.hlsl");
    static_assert(alignof(GpuPointLight) == 16, "GpuPointLight must be 16-byte aligned");

    /// Per-cluster slice into the compacted light index buffer (8 bytes).
    struct LightClusterHeader {
        uint32_t offset = 0u; ///< Starting index in lightIndices.
        uint32_t count = 0u;  ///< Number of lights intersecting this cluster.
    };
    static_assert(sizeof(LightClusterHeader) == 8, "LightClusterHeader must be 8 bytes to match LightGrid.hlsl");

    /// View-space axis-aligned bounding box for one froxel cluster (32 bytes).
    struct alignas(16) LightClusterAabb {
        float minView[3] = { 0.0f, 0.0f, 0.0f };
        float pad0 = 0.0f;
        float maxView[3] = { 0.0f, 0.0f, 0.0f };
        float pad1 = 0.0f;
    };
    static_assert(sizeof(LightClusterAabb) == 32, "LightClusterAabb must be 32 bytes to match LightGrid.hlsl");
    static_assert(alignof(LightClusterAabb) == 16, "LightClusterAabb must be 16-byte aligned");

    /// Dimensions and capacities of the 3D clustered forward+ light grid.
    struct LightGridConfig {
        uint32_t tilesX = 16u;
        uint32_t tilesY = 9u;
        uint32_t slicesZ = 24u;
        uint32_t maxLightsPerCluster = 64u;
        uint32_t maxLights = 2048u;

        constexpr uint32_t ClusterCount() const {
            return tilesX * tilesY * slicesZ;
        }

        constexpr uint32_t IndexCapacity() const {
            return ClusterCount() * maxLightsPerCluster;
        }
    };

    /// Camera view & inverse projection parameters (row-major, matching NativeInterface.h:
    /// mul(rowVec, view) and mul(ndc, invProjection) with Direct3D [0, 1] depth).
    struct LightGridView {
        float view[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float invProjection[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        float nearZ = 0.2f;
        float farZ = 1000.0f;
        uint32_t screenWidth = 1920u;
        uint32_t screenHeight = 1080u;
    };

    /// Precomputed logarithmic Z-slice lookup constants for 3-ALU shading pass evaluation:
    ///   slice = clamp(floor(log2(linearDepth) * scale + bias), 0, slicesZ - 1).
    struct SliceParams {
        float scale = 0.0f;
        float bias = 0.0f;
    };

    /// Computes logarithmic Z-slice parameters matching LightGrid.hlsl.
    inline SliceParams ComputeSliceParams(float nearZ, float farZ, uint32_t slicesZ) {
        if (slicesZ == 0u || nearZ <= 0.0f || farZ <= nearZ) {
            return {};
        }
        const float logRatio = std::log2(farZ / nearZ);
        const float scale = static_cast<float>(slicesZ) / logRatio;
        const float bias = -scale * std::log2(nearZ);
        return { scale, bias };
    }

    /// Maps a view-space linear depth to its logarithmic Z slice index in [0, slicesZ - 1].
    inline uint32_t DepthToSlice(float linearDepth, const SliceParams& params, uint32_t slicesZ) {
        if (slicesZ <= 1u) {
            return 0u;
        }
        if (std::isnan(linearDepth) || linearDepth <= 0.0f) {
            return 0u;
        }
        if (!std::isfinite(linearDepth)) {
            return slicesZ - 1u;
        }
        const float sliceF = std::log2(linearDepth) * params.scale + params.bias;
        if (sliceF <= 0.0f) {
            return 0u;
        }
        const uint32_t maxSlice = slicesZ - 1u;
        if (sliceF >= static_cast<float>(maxSlice)) {
            return maxSlice;
        }
        return static_cast<uint32_t>(sliceF);
    }

    /// Computes the view-space depth of slice boundary @p slice in [0, slicesZ] -> [nearZ, farZ].
    inline float SliceDepth(uint32_t slice, float nearZ, float farZ, uint32_t slicesZ) {
        if (slicesZ == 0u || nearZ <= 0.0f || farZ <= nearZ || slice == 0u) {
            return nearZ;
        }
        if (slice >= slicesZ) {
            return farZ;
        }
        return nearZ * std::pow(farZ / nearZ, static_cast<float>(slice) / static_cast<float>(slicesZ));
    }

    /// Linear cluster index matching LightGrid.hlsl: x + y * tilesX + z * tilesX * tilesY.
    constexpr uint32_t ClusterIndex(uint32_t tileX, uint32_t tileY, uint32_t sliceZ, const LightGridConfig& config) {
        return tileX + tileY * config.tilesX + sliceZ * config.tilesX * config.tilesY;
    }

    /// Owns Vulkan 1.3 compute pipelines and VMA GPU buffers for Clustered Forward+ 3D light culling.
    class LightGrid {
        public:
        static Result<std::unique_ptr<LightGrid>> Create(rhi::Device& device,
                                                         rhi::Allocator& allocator,
                                                         const LightGridConfig& config = {});
        ~LightGrid();

        LightGrid(const LightGrid&) = delete;
        LightGrid& operator=(const LightGrid&) = delete;

        /// Uploads active point lights for the upcoming frame (clamped to Config().maxLights).
        /// Returns the number of lights uploaded.
        uint32_t UploadLights(std::span<const GpuPointLight> lights);

        /// Appends CsBuildClusters and CsCullLights compute passes with Vulkan 1.3 synchronization2 barriers
        /// to @p graph. Returns the number of passes added (2).
        Result<uint32_t> AddPasses(FrameGraph& graph, const LightGridView& view);

        const LightGridConfig& Config() const {
            return m_config;
        }

        uint32_t ClusterCount() const {
            return m_config.ClusterCount();
        }

        uint32_t IndexCapacity() const {
            return m_config.IndexCapacity();
        }

        uint32_t ActiveLightCount() const {
            return m_activeLightCount;
        }

        /// Buffer Device Addresses (BDA) for direct consumption by native shading passes.
        VkDeviceAddress LightsAddress() const {
            return m_lightBuffer.address;
        }

        VkDeviceAddress HeadersAddress() const {
            return m_clusterHeaders.address;
        }

        VkDeviceAddress IndicesAddress() const {
            return m_lightIndices.address;
        }

        VkDeviceAddress AabbsAddress() const {
            return m_clusterAabbs.address;
        }

        /// Underlying GPU buffers (for GPU readback, diagnostics, and transfer barriers).
        const rhi::Buffer& LightsBuffer() const {
            return m_lightBuffer;
        }

        const rhi::Buffer& HeadersBuffer() const {
            return m_clusterHeaders;
        }

        const rhi::Buffer& IndicesBuffer() const {
            return m_lightIndices;
        }

        const rhi::Buffer& AabbsBuffer() const {
            return m_clusterAabbs;
        }

        const rhi::Buffer& AtomicCounterBuffer() const {
            return m_atomicCounter;
        }

        private:
        LightGrid() = default;

        Result<VkShaderModule> CreateShaderModule(const uint32_t* words, size_t bytes, const char* label);
        Result<VkPipeline> CreateComputePipeline(VkShaderModule mod, const char* entry, const char* label);

        rhi::Device* m_device = nullptr;
        rhi::Allocator* m_allocator = nullptr;
        LightGridConfig m_config;
        uint32_t m_activeLightCount = 0u;

        VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
        VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
        VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;
        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkPipeline m_buildClustersPipeline = VK_NULL_HANDLE;
        VkPipeline m_cullLightsPipeline = VK_NULL_HANDLE;

        rhi::Buffer m_paramsBuffer;
        rhi::Buffer m_clusterAabbs;
        rhi::Buffer m_lightBuffer;
        rhi::Buffer m_clusterHeaders;
        rhi::Buffer m_lightIndices;
        rhi::Buffer m_atomicCounter;
    };

} // namespace wxl::vulkan::render::frame

#endif
