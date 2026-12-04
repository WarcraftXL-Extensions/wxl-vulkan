// Clustered Forward+ 3D Light Grid implementation.

#include "wxl/vulkan/render/frame/LightGrid.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <limits>

#include "kLightGridBuildClustersCs.hpp"
#include "kLightGridCullLightsCs.hpp"

namespace wxl::vulkan::render::frame {

    namespace {
        struct LightGridPush {
            uint64_t paramsAddress = 0;
            uint64_t aabbsAddress = 0;
            uint64_t lightsAddress = 0;
            uint64_t headersAddress = 0;
            uint64_t indicesAddress = 0;
            uint32_t activeLightCount = 0;
            uint32_t pad0 = 0;
        };
        static_assert(sizeof(LightGridPush) == 48, "LightGridPush must match LightGrid.hlsl");
        static_assert(sizeof(LightGridPush) <= 128, "LightGridPush must fit within Vulkan 128-byte push constant floor");

        struct LightGridGpuParams {
            float view[16] = {};
            float invProjection[16] = {};
            float depthParams[4] = {}; // nearZ, farZ, sliceScale, sliceBias
            uint32_t gridDims[4] = {}; // tilesX, tilesY, slicesZ, maxLightsPerCluster
            uint32_t limits[4] = {};   // clusterCount, totalIndexCapacity, screenWidth, screenHeight
            uint32_t reserved[4] = {};
        };
        static_assert(sizeof(LightGridGpuParams) == 192, "LightGridGpuParams must be 192 bytes to match LightGrid.hlsl");
        static_assert((sizeof(LightGridGpuParams) % 16) == 0, "LightGridGpuParams must be 16-byte aligned");

        constexpr uint32_t kBuildGroupSize = 4u;
        constexpr uint32_t kCullGroupSize = 64u;

        uint32_t DivUp(uint32_t value, uint32_t divisor) {
            return (value + divisor - 1u) / divisor;
        }
    } // namespace

    Result<VkShaderModule> LightGrid::CreateShaderModule(const uint32_t* words, size_t bytes, const char* label) {
        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = bytes;
        info.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("LightGrid: vkCreateShaderModule({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return mod;
    }

    Result<VkPipeline> LightGrid::CreateComputePipeline(VkShaderModule mod, const char* entry, const char* label) {
        VkComputePipelineCreateInfo info = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        info.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = mod;
        info.stage.pName = entry;
        info.layout = m_pipelineLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateComputePipelines(
            m_device->Handle(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        if (vr != VK_SUCCESS || !pipeline) {
            return Error(std::format("LightGrid: vkCreateComputePipelines({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    Result<std::unique_ptr<LightGrid>> LightGrid::Create(rhi::Device& device,
                                                         rhi::Allocator& allocator,
                                                         const LightGridConfig& config) {
        if (config.tilesX == 0u || config.tilesY == 0u || config.slicesZ == 0u ||
            config.maxLightsPerCluster == 0u || config.maxLights == 0u) {
            return Error("LightGrid::Create: grid dimensions, maxLightsPerCluster, and maxLights must be non-zero");
        }
        if (config.maxLightsPerCluster > kMaxLightsPerClusterLimit) {
            return Error(std::format("LightGrid::Create: maxLightsPerCluster ({}) exceeds limit ({})",
                                     config.maxLightsPerCluster, kMaxLightsPerClusterLimit));
        }

        const uint64_t clusterCount64 =
            static_cast<uint64_t>(config.tilesX) * config.tilesY * config.slicesZ;
        const uint64_t indexCapacity64 = clusterCount64 * config.maxLightsPerCluster;
        if (clusterCount64 == 0u || clusterCount64 > (std::numeric_limits<uint32_t>::max)() ||
            indexCapacity64 > (std::numeric_limits<uint32_t>::max)()) {
            return Error("LightGrid::Create: cluster count or index capacity overflows uint32_t");
        }

        std::unique_ptr<LightGrid> grid(new LightGrid());
        grid->m_device = &device;
        grid->m_allocator = &allocator;
        grid->m_config = config;

        const VolkDeviceTable& vk = device.Vk();
        VkDevice dev = device.Handle();

        // 1. Allocate GPU buffers via VMA.
        auto makeBuffer = [&](rhi::Buffer& dst, uint64_t size, VkBufferUsageFlags usage,
                              rhi::MemoryUse memUse, const char* name) -> Result<bool> {
            rhi::BufferDesc desc;
            desc.size = size;
            desc.usage = usage;
            desc.use = memUse;
            desc.name = name;
            auto res = allocator.CreateBuffer(desc);
            if (!res) {
                return res.Failure();
            }
            dst = res.Value();
            return true;
        };

        if (auto r = makeBuffer(grid->m_paramsBuffer, sizeof(LightGridGpuParams),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                rhi::MemoryUse::GpuOnly, "light-grid-params"); !r) {
            return r.Failure();
        }
        if (auto r = makeBuffer(grid->m_clusterAabbs, clusterCount64 * sizeof(LightClusterAabb),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                rhi::MemoryUse::GpuOnly, "light-grid-aabbs"); !r) {
            return r.Failure();
        }
        if (auto r = makeBuffer(grid->m_lightBuffer, static_cast<uint64_t>(config.maxLights) * sizeof(GpuPointLight),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                rhi::MemoryUse::CpuToGpu, "light-grid-lights"); !r) {
            return r.Failure();
        }
        if (auto r = makeBuffer(grid->m_clusterHeaders, clusterCount64 * sizeof(LightClusterHeader),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                rhi::MemoryUse::GpuOnly, "light-grid-headers"); !r) {
            return r.Failure();
        }
        if (auto r = makeBuffer(grid->m_lightIndices, indexCapacity64 * sizeof(uint32_t),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                rhi::MemoryUse::GpuOnly, "light-grid-indices"); !r) {
            return r.Failure();
        }
        if (auto r = makeBuffer(grid->m_atomicCounter, 16u,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                rhi::MemoryUse::GpuOnly, "light-grid-atomic-counter"); !r) {
            return r.Failure();
        }

        // 2. Private 1-binding descriptor set for the global atomic counter (storage buffer at set 0, binding 0).
        VkDescriptorSetLayoutBinding binding = {};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dslInfo.bindingCount = 1;
        dslInfo.pBindings = &binding;
        VkResult vr = vk.vkCreateDescriptorSetLayout(dev, &dslInfo, nullptr, &grid->m_descriptorSetLayout);
        if (vr != VK_SUCCESS || !grid->m_descriptorSetLayout) {
            return Error(std::format("LightGrid::Create: vkCreateDescriptorSetLayout failed ({})", static_cast<int>(vr)), vr);
        }

        VkDescriptorPoolSize poolSize = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
        VkDescriptorPoolCreateInfo poolInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        vr = vk.vkCreateDescriptorPool(dev, &poolInfo, nullptr, &grid->m_descriptorPool);
        if (vr != VK_SUCCESS || !grid->m_descriptorPool) {
            return Error(std::format("LightGrid::Create: vkCreateDescriptorPool failed ({})", static_cast<int>(vr)), vr);
        }

        VkDescriptorSetAllocateInfo allocInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocInfo.descriptorPool = grid->m_descriptorPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &grid->m_descriptorSetLayout;
        vr = vk.vkAllocateDescriptorSets(dev, &allocInfo, &grid->m_descriptorSet);
        if (vr != VK_SUCCESS || !grid->m_descriptorSet) {
            return Error(std::format("LightGrid::Create: vkAllocateDescriptorSets failed ({})", static_cast<int>(vr)), vr);
        }

        VkDescriptorBufferInfo counterInfo = {};
        counterInfo.buffer = grid->m_atomicCounter.handle;
        counterInfo.offset = 0;
        counterInfo.range = sizeof(uint32_t);

        VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = grid->m_descriptorSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &counterInfo;
        vk.vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);

        // 3. Pipeline layout (set 0 = atomicCounter, push constants = LightGridPush).
        const VkPushConstantRange pushRange = {
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            static_cast<uint32_t>(sizeof(LightGridPush)),
        };
        VkPipelineLayoutCreateInfo plInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &grid->m_descriptorSetLayout;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pushRange;
        vr = vk.vkCreatePipelineLayout(dev, &plInfo, nullptr, &grid->m_pipelineLayout);
        if (vr != VK_SUCCESS || !grid->m_pipelineLayout) {
            return Error(std::format("LightGrid::Create: vkCreatePipelineLayout failed ({})", static_cast<int>(vr)), vr);
        }

        // 4. Compile embedded SPIR-V compute pipelines (CsBuildClusters + CsCullLights).
        auto buildModRes = grid->CreateShaderModule(
            kLightGridBuildClustersCs, sizeof(kLightGridBuildClustersCs), "CsBuildClusters");
        if (!buildModRes) {
            return buildModRes.Failure();
        }
        VkShaderModule buildMod = buildModRes.Value();

        auto cullModRes = grid->CreateShaderModule(
            kLightGridCullLightsCs, sizeof(kLightGridCullLightsCs), "CsCullLights");
        if (!cullModRes) {
            vk.vkDestroyShaderModule(dev, buildMod, nullptr);
            return cullModRes.Failure();
        }
        VkShaderModule cullMod = cullModRes.Value();

        auto buildPipeRes = grid->CreateComputePipeline(buildMod, "CsBuildClusters", "light-grid-build-clusters");
        auto cullPipeRes = grid->CreateComputePipeline(cullMod, "CsCullLights", "light-grid-cull-lights");

        vk.vkDestroyShaderModule(dev, buildMod, nullptr);
        vk.vkDestroyShaderModule(dev, cullMod, nullptr);

        if (!buildPipeRes) {
            if (cullPipeRes) {
                grid->m_cullLightsPipeline = cullPipeRes.Value();
            }
            return buildPipeRes.Failure();
        }
        if (!cullPipeRes) {
            grid->m_buildClustersPipeline = buildPipeRes.Value();
            return cullPipeRes.Failure();
        }

        grid->m_buildClustersPipeline = buildPipeRes.Value();
        grid->m_cullLightsPipeline = cullPipeRes.Value();

        return grid;
    }

    LightGrid::~LightGrid() {
        if (m_device) {
            const VolkDeviceTable& vk = m_device->Vk();
            VkDevice dev = m_device->Handle();
            if (m_buildClustersPipeline) {
                vk.vkDestroyPipeline(dev, m_buildClustersPipeline, nullptr);
            }
            if (m_cullLightsPipeline) {
                vk.vkDestroyPipeline(dev, m_cullLightsPipeline, nullptr);
            }
            if (m_pipelineLayout) {
                vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
            }
            if (m_descriptorPool) {
                vk.vkDestroyDescriptorPool(dev, m_descriptorPool, nullptr);
            }
            if (m_descriptorSetLayout) {
                vk.vkDestroyDescriptorSetLayout(dev, m_descriptorSetLayout, nullptr);
            }
        }
        if (m_allocator) {
            m_allocator->Destroy(m_atomicCounter);
            m_allocator->Destroy(m_lightIndices);
            m_allocator->Destroy(m_clusterHeaders);
            m_allocator->Destroy(m_lightBuffer);
            m_allocator->Destroy(m_clusterAabbs);
            m_allocator->Destroy(m_paramsBuffer);
        }
    }

    uint32_t LightGrid::UploadLights(std::span<const GpuPointLight> lights) {
        const uint32_t count = static_cast<uint32_t>((std::min)(
            lights.size(), static_cast<size_t>(m_config.maxLights)));
        if (count > 0u && m_lightBuffer.mapped) {
            std::memcpy(m_lightBuffer.mapped, lights.data(), static_cast<size_t>(count) * sizeof(GpuPointLight));
            m_allocator->Flush(m_lightBuffer);
        }
        m_activeLightCount = count;
        return count;
    }

    Result<uint32_t> LightGrid::AddPasses(FrameGraph& graph, const LightGridView& view) {
        if (!m_device || !m_buildClustersPipeline || !m_cullLightsPipeline) {
            return Error("LightGrid::AddPasses: LightGrid is not initialized");
        }
        if (!(view.nearZ > 0.0f) || !(view.farZ > view.nearZ)) {
            return Error(std::format("LightGrid::AddPasses: invalid depth range nearZ={} farZ={}", view.nearZ, view.farZ));
        }
        if (view.screenWidth == 0u || view.screenHeight == 0u) {
            return Error("LightGrid::AddPasses: screenWidth and screenHeight must be non-zero");
        }

        const SliceParams sliceParams = ComputeSliceParams(view.nearZ, view.farZ, m_config.slicesZ);
        const uint32_t clusterCount = m_config.ClusterCount();
        const uint32_t indexCapacity = m_config.IndexCapacity();

        LightGridGpuParams gpuParams;
        std::memcpy(gpuParams.view, view.view, sizeof(gpuParams.view));
        std::memcpy(gpuParams.invProjection, view.invProjection, sizeof(gpuParams.invProjection));
        gpuParams.depthParams[0] = view.nearZ;
        gpuParams.depthParams[1] = view.farZ;
        gpuParams.depthParams[2] = sliceParams.scale;
        gpuParams.depthParams[3] = sliceParams.bias;
        gpuParams.gridDims[0] = m_config.tilesX;
        gpuParams.gridDims[1] = m_config.tilesY;
        gpuParams.gridDims[2] = m_config.slicesZ;
        gpuParams.gridDims[3] = m_config.maxLightsPerCluster;
        gpuParams.limits[0] = clusterCount;
        gpuParams.limits[1] = indexCapacity;
        gpuParams.limits[2] = view.screenWidth;
        gpuParams.limits[3] = view.screenHeight;

        LightGridPush push;
        push.paramsAddress = m_paramsBuffer.address;
        push.aabbsAddress = m_clusterAabbs.address;
        push.lightsAddress = m_lightBuffer.address;
        push.headersAddress = m_clusterHeaders.address;
        push.indicesAddress = m_lightIndices.address;
        push.activeLightCount = m_activeLightCount;
        push.pad0 = 0u;

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet descSet = m_descriptorSet;
        const VkPipeline buildPipe = m_buildClustersPipeline;
        const VkPipeline cullPipe = m_cullLightsPipeline;
        const VkBuffer paramsBuf = m_paramsBuffer.handle;
        const VkBuffer counterBuf = m_atomicCounter.handle;

        const uint32_t buildGroupsX = DivUp(m_config.tilesX, kBuildGroupSize);
        const uint32_t buildGroupsY = DivUp(m_config.tilesY, kBuildGroupSize);
        const uint32_t buildGroupsZ = DivUp(m_config.slicesZ, kBuildGroupSize);
        const uint32_t cullGroupsX = DivUp(clusterCount, kCullGroupSize);

        // Pass 1: upload view/grid params + zero atomic counter + dispatch CsBuildClusters + compute-to-compute barrier.
        graph.AddPass({
            "light-grid-build-clusters",
            {},
            [&vk, layout, buildPipe, paramsBuf, counterBuf, gpuParams, push,
             buildGroupsX, buildGroupsY, buildGroupsZ](const FrameContext& fc) {
                if (!fc.commands) {
                    return;
                }

                // Ensure any previous frame's reads/writes on params/counter/aabbs complete before updating them.
                VkMemoryBarrier2 preTransfer[2] = {};
                preTransfer[0] = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                preTransfer[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preTransfer[0].srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preTransfer[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                preTransfer[0].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;

                preTransfer[1] = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                preTransfer[1].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                preTransfer[1].srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                preTransfer[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                preTransfer[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;

                VkDependencyInfo preDep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                preDep.memoryBarrierCount = 2;
                preDep.pMemoryBarriers = preTransfer;
                vk.vkCmdPipelineBarrier2(fc.commands, &preDep);

                vk.vkCmdUpdateBuffer(fc.commands, paramsBuf, 0, sizeof(gpuParams), &gpuParams);
                vk.vkCmdFillBuffer(fc.commands, counterBuf, 0, sizeof(uint32_t), 0u);

                // Make transfer writes (params + zeroed atomic counter) visible to CsBuildClusters & CsCullLights.
                VkMemoryBarrier2 postTransfer = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                postTransfer.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                postTransfer.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                postTransfer.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                postTransfer.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

                VkDependencyInfo postDep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                postDep.memoryBarrierCount = 1;
                postDep.pMemoryBarriers = &postTransfer;
                vk.vkCmdPipelineBarrier2(fc.commands, &postDep);

                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, buildPipe);
                vk.vkCmdPushConstants(fc.commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                vk.vkCmdDispatch(fc.commands, buildGroupsX, buildGroupsY, buildGroupsZ);

                // Compute-to-compute barrier: CsBuildClusters writes to clusterAabbs -> CsCullLights reads them.
                VkMemoryBarrier2 buildToCull = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                buildToCull.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                buildToCull.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                buildToCull.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                buildToCull.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

                VkDependencyInfo c2cDep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                c2cDep.memoryBarrierCount = 1;
                c2cDep.pMemoryBarriers = &buildToCull;
                vk.vkCmdPipelineBarrier2(fc.commands, &c2cDep);
            },
        });

        // Pass 2: dispatch CsCullLights + compute-to-fragment/compute/transfer read barrier.
        graph.AddPass({
            "light-grid-cull-lights",
            {},
            [&vk, layout, descSet, cullPipe, push, cullGroupsX](const FrameContext& fc) {
                if (!fc.commands) {
                    return;
                }

                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipe);
                vk.vkCmdBindDescriptorSets(
                    fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descSet, 0, nullptr);
                vk.vkCmdPushConstants(fc.commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                vk.vkCmdDispatch(fc.commands, cullGroupsX, 1u, 1u);

                // Compute-to-fragment/compute/transfer barrier so downstream shading passes and readback copies
                // see the finalized clusterHeaders, lightIndices, and atomicCounter.
                VkMemoryBarrier2 cullToRead = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                cullToRead.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                cullToRead.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                cullToRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                          VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                cullToRead.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;

                VkDependencyInfo readDep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                readDep.memoryBarrierCount = 1;
                readDep.pMemoryBarriers = &cullToRead;
                vk.vkCmdPipelineBarrier2(fc.commands, &readDep);
            },
        });

        return 2u;
    }

} // namespace wxl::vulkan::render::frame
