// Adaptive Auto-Exposure compute pipeline implementation.

#include "wxl/vulkan/render/frame/AutoExposure.hpp"

#include <format>

#include "kAutoExposureAverageCs.hpp"
#include "kAutoExposureHistogramCs.hpp"

namespace wxl::vulkan::render::frame {

    namespace {
        struct AutoExposurePush {
            uint64_t exposureStateAddress = 0;
            uint32_t srcSlot = core::kNoSlot;
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t resetAdaptation = 0;
            float minLogLum = -8.0f;
            float maxLogLum = 6.0f;
            float lowPercentile = 0.10f;
            float highPercentile = 0.90f;
            float minEv100 = -2.0f;
            float maxEv100 = 8.0f;
            float speedUp = 3.0f;
            float speedDown = 1.5f;
            float deltaSeconds = 0.016f;
            float exposureCompensation = 0.0f;
        };
        static_assert(sizeof(AutoExposurePush) == 64 && sizeof(AutoExposurePush) <= core::kPushBytes,
                      "AutoExposurePush layout must match AutoExposure.hlsl and fit within kPushBytes");

        constexpr uint64_t kHistogramBytes = static_cast<uint64_t>(kAutoExposureHistogramBins) * sizeof(uint32_t);
    } // namespace

    Result<VkPipeline> AutoExposure::CreateComputePipeline(const uint32_t* words, size_t bytes, const char* entry, const char* label) {
        const VolkDeviceTable& vk = m_device->Vk();
        VkShaderModuleCreateInfo smInfo = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        smInfo.codeSize = bytes;
        smInfo.pCode = words;

        VkShaderModule mod = VK_NULL_HANDLE;
        VkResult vr = vk.vkCreateShaderModule(m_device->Handle(), &smInfo, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("AutoExposure: vkCreateShaderModule({}) failed ({})", label, static_cast<int>(vr)), vr);
        }

        VkComputePipelineCreateInfo pipeInfo = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipeInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeInfo.stage.module = mod;
        pipeInfo.stage.pName = entry;
        pipeInfo.layout = m_pipelineLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        vr = vk.vkCreateComputePipelines(m_device->Handle(), VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline);
        vk.vkDestroyShaderModule(m_device->Handle(), mod, nullptr);
        if (vr != VK_SUCCESS || !pipeline) {
            return Error(std::format("AutoExposure: vkCreateComputePipelines({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    Result<std::unique_ptr<AutoExposure>> AutoExposure::Create(rhi::Device& device,
                                                               rhi::Allocator& allocator,
                                                               core::Bindless& bindless) {
        std::unique_ptr<AutoExposure> ae(new AutoExposure());
        ae->m_device = &device;
        ae->m_allocator = &allocator;
        ae->m_bindless = &bindless;
        const VolkDeviceTable& vk = device.Vk();

        // 1. Allocate 256-bin histogram SSBO and persistent ExposureState GPU buffer (accessible via BDA).
        rhi::BufferDesc histDesc;
        histDesc.size = kHistogramBytes;
        histDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        histDesc.use = rhi::MemoryUse::GpuOnly;
        histDesc.name = "autoexp-histogram";
        auto histRes = allocator.CreateBuffer(histDesc);
        if (!histRes) {
            return histRes.Failure();
        }
        ae->m_histogramBuffer = histRes.Value();

        rhi::BufferDesc expDesc;
        expDesc.size = sizeof(ExposureState);
        expDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        expDesc.use = rhi::MemoryUse::GpuOnly;
        expDesc.name = "autoexp-state";
        auto expRes = allocator.CreateBuffer(expDesc);
        if (!expRes) {
            return expRes.Failure();
        }
        ae->m_exposureBuffer = expRes.Value();

        // 2. Private descriptor set (set = 1, binding = 0) for atomic histogram SSBO updates.
        VkDescriptorSetLayoutBinding histBinding = {};
        histBinding.binding = 0;
        histBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        histBinding.descriptorCount = 1;
        histBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dslInfo.bindingCount = 1;
        dslInfo.pBindings = &histBinding;
        VkResult vr = vk.vkCreateDescriptorSetLayout(device.Handle(), &dslInfo, nullptr, &ae->m_histSetLayout);
        if (vr != VK_SUCCESS || !ae->m_histSetLayout) {
            return Error(std::format("AutoExposure::Create: vkCreateDescriptorSetLayout failed ({})", static_cast<int>(vr)), vr);
        }

        const VkDescriptorPoolSize poolSize = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
        VkDescriptorPoolCreateInfo poolInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        vr = vk.vkCreateDescriptorPool(device.Handle(), &poolInfo, nullptr, &ae->m_histPool);
        if (vr != VK_SUCCESS || !ae->m_histPool) {
            return Error(std::format("AutoExposure::Create: vkCreateDescriptorPool failed ({})", static_cast<int>(vr)), vr);
        }

        VkDescriptorSetAllocateInfo allocInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocInfo.descriptorPool = ae->m_histPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &ae->m_histSetLayout;
        vr = vk.vkAllocateDescriptorSets(device.Handle(), &allocInfo, &ae->m_histSet);
        if (vr != VK_SUCCESS || !ae->m_histSet) {
            return Error(std::format("AutoExposure::Create: vkAllocateDescriptorSets failed ({})", static_cast<int>(vr)), vr);
        }

        VkDescriptorBufferInfo bufInfo = {};
        bufInfo.buffer = ae->m_histogramBuffer.handle;
        bufInfo.offset = 0;
        bufInfo.range = kHistogramBytes;

        VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = ae->m_histSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &bufInfo;
        vk.vkUpdateDescriptorSets(device.Handle(), 1, &write, 0, nullptr);

        // 3. Pipeline layout: set 0 = bindless sampled textures, set 1 = histogram SSBO, push constants.
        const VkDescriptorSetLayout setLayouts[2] = { bindless.Layout(), ae->m_histSetLayout };
        const VkPushConstantRange pushRange = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AutoExposurePush) };
        VkPipelineLayoutCreateInfo plInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plInfo.setLayoutCount = 2;
        plInfo.pSetLayouts = setLayouts;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pushRange;
        vr = vk.vkCreatePipelineLayout(device.Handle(), &plInfo, nullptr, &ae->m_pipelineLayout);
        if (vr != VK_SUCCESS || !ae->m_pipelineLayout) {
            return Error(std::format("AutoExposure::Create: vkCreatePipelineLayout failed ({})", static_cast<int>(vr)), vr);
        }

        // 4. Compute pipelines.
        auto histPipeRes = ae->CreateComputePipeline(
            kAutoExposureHistogramCs, sizeof(kAutoExposureHistogramCs), "CsHistogramBuild", "autoexp-histogram");
        if (!histPipeRes) {
            return histPipeRes.Failure();
        }
        ae->m_histogramPipeline = histPipeRes.Value();

        auto avgPipeRes = ae->CreateComputePipeline(
            kAutoExposureAverageCs, sizeof(kAutoExposureAverageCs), "CsExposureAverage", "autoexp-average");
        if (!avgPipeRes) {
            return avgPipeRes.Failure();
        }
        ae->m_averagePipeline = avgPipeRes.Value();

        return ae;
    }

    AutoExposure::~AutoExposure() {
        if (m_device) {
            const VolkDeviceTable& vk = m_device->Vk();
            VkDevice dev = m_device->Handle();
            if (m_averagePipeline) {
                vk.vkDestroyPipeline(dev, m_averagePipeline, nullptr);
            }
            if (m_histogramPipeline) {
                vk.vkDestroyPipeline(dev, m_histogramPipeline, nullptr);
            }
            if (m_pipelineLayout) {
                vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
            }
            if (m_histPool) {
                vk.vkDestroyDescriptorPool(dev, m_histPool, nullptr);
            }
            if (m_histSetLayout) {
                vk.vkDestroyDescriptorSetLayout(dev, m_histSetLayout, nullptr);
            }
        }
        if (m_allocator) {
            m_allocator->Destroy(m_exposureBuffer);
            m_allocator->Destroy(m_histogramBuffer);
        }
    }

    uint32_t AutoExposure::AddPasses(FrameGraph& graph,
                                     TargetHandle hdrColor,
                                     const AutoExposureParams& params,
                                     float deltaSeconds) {
        if (hdrColor == kInvalidTarget || !m_device || !m_bindless || !m_histogramPipeline || !m_averagePipeline) {
            return 0u;
        }

        const bool snapAdaptation = params.resetAdaptation || !m_initialized;
        m_initialized = true;

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const VkDescriptorSet histSet = m_histSet;
        const VkPipeline histPipe = m_histogramPipeline;
        const VkPipeline avgPipe = m_averagePipeline;
        const VkBuffer histBuf = m_histogramBuffer.handle;
        const VkBuffer expBuf = m_exposureBuffer.handle;
        const uint64_t expAddr = m_exposureBuffer.address;

        // Pass 1: Clear 256-bin histogram buffer and build log2-luminance histogram from hdrColor.
        graph.AddPass({
            "autoexp-histogram",
            {
                { hdrColor, ResourceUse::ReadSampledCompute },
            },
            [&vk, layout, bindlessSet, histSet, histPipe, histBuf, expAddr, hdrColor, params, deltaSeconds,
             snapAdaptation](const FrameContext& fc) {
                const Target* src = fc.targets ? fc.targets->Get(hdrColor) : nullptr;
                if (!src || src->bindlessSlot == core::kNoSlot || !fc.commands) {
                    return;
                }

                // Protect histogram buffer from prior frame's compute read before clearing.
                VkBufferMemoryBarrier2 preClear = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                preClear.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preClear.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preClear.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                preClear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                preClear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preClear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preClear.buffer = histBuf;
                preClear.offset = 0;
                preClear.size = kHistogramBytes;
                VkDependencyInfo dep0 = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep0.bufferMemoryBarrierCount = 1;
                dep0.pBufferMemoryBarriers = &preClear;
                vk.vkCmdPipelineBarrier2(fc.commands, &dep0);

                vk.vkCmdFillBuffer(fc.commands, histBuf, 0, kHistogramBytes, 0u);

                // Make cleared zeros visible to CsHistogramBuild atomic adds.
                VkBufferMemoryBarrier2 postClear = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                postClear.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                postClear.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                postClear.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                postClear.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                postClear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postClear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postClear.buffer = histBuf;
                postClear.offset = 0;
                postClear.size = kHistogramBytes;
                VkDependencyInfo dep1 = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep1.bufferMemoryBarrierCount = 1;
                dep1.pBufferMemoryBarriers = &postClear;
                vk.vkCmdPipelineBarrier2(fc.commands, &dep1);

                AutoExposurePush push;
                push.exposureStateAddress = expAddr;
                push.srcSlot = src->bindlessSlot;
                push.width = src->desc.width;
                push.height = src->desc.height;
                push.resetAdaptation = snapAdaptation ? 1u : 0u;
                push.minLogLum = params.minLogLuminance;
                push.maxLogLum = params.maxLogLuminance;
                push.lowPercentile = params.lowPercentile;
                push.highPercentile = params.highPercentile;
                push.minEv100 = params.minEv100;
                push.maxEv100 = params.maxEv100;
                push.speedUp = params.speedUp;
                push.speedDown = params.speedDown;
                push.deltaSeconds = deltaSeconds;
                push.exposureCompensation = params.exposureCompensation;

                const VkDescriptorSet sets[2] = { bindlessSet, histSet };
                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, histPipe);
                vk.vkCmdBindDescriptorSets(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
                vk.vkCmdPushConstants(fc.commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);

                const uint32_t groupsX = (src->desc.width + 15u) / 16u;
                const uint32_t groupsY = (src->desc.height + 15u) / 16u;
                vk.vkCmdDispatch(fc.commands, groupsX, groupsY, 1u);
            },
        });

        // Pass 2: Trimmed-mean log-luminance reduction & exponential temporal EV100 adaptation.
        graph.AddPass({
            "autoexp-average",
            {},
            [&vk, layout, bindlessSet, histSet, avgPipe, histBuf, expBuf, expAddr, hdrColor, params, deltaSeconds,
             snapAdaptation](const FrameContext& fc) {
                const Target* src = fc.targets ? fc.targets->Get(hdrColor) : nullptr;
                if (!src || !fc.commands) {
                    return;
                }

                // Wait for CsHistogramBuild writes to histogram buffer and any prior frame reads of ExposureState.
                VkBufferMemoryBarrier2 preAvg[2] = {};
                preAvg[0] = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                preAvg[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preAvg[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preAvg[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preAvg[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                preAvg[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preAvg[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preAvg[0].buffer = histBuf;
                preAvg[0].offset = 0;
                preAvg[0].size = kHistogramBytes;

                preAvg[1] = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                preAvg[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                preAvg[1].srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                preAvg[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                preAvg[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                preAvg[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preAvg[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                preAvg[1].buffer = expBuf;
                preAvg[1].offset = 0;
                preAvg[1].size = sizeof(ExposureState);

                VkDependencyInfo depIn = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                depIn.bufferMemoryBarrierCount = 2;
                depIn.pBufferMemoryBarriers = preAvg;
                vk.vkCmdPipelineBarrier2(fc.commands, &depIn);

                AutoExposurePush push;
                push.exposureStateAddress = expAddr;
                push.srcSlot = src->bindlessSlot;
                push.width = src->desc.width;
                push.height = src->desc.height;
                push.resetAdaptation = snapAdaptation ? 1u : 0u;
                push.minLogLum = params.minLogLuminance;
                push.maxLogLum = params.maxLogLuminance;
                push.lowPercentile = params.lowPercentile;
                push.highPercentile = params.highPercentile;
                push.minEv100 = params.minEv100;
                push.maxEv100 = params.maxEv100;
                push.speedUp = params.speedUp;
                push.speedDown = params.speedDown;
                push.deltaSeconds = deltaSeconds;
                push.exposureCompensation = params.exposureCompensation;

                const VkDescriptorSet sets[2] = { bindlessSet, histSet };
                vk.vkCmdBindPipeline(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, avgPipe);
                vk.vkCmdBindDescriptorSets(fc.commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
                vk.vkCmdPushConstants(fc.commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                vk.vkCmdDispatch(fc.commands, 1u, 1u, 1u);

                // Make updated ExposureState visible to fragment shaders (PostProcess) and transfer readback.
                VkBufferMemoryBarrier2 postAvg = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                postAvg.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                postAvg.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                postAvg.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                postAvg.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                        VK_ACCESS_2_TRANSFER_READ_BIT;
                postAvg.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postAvg.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                postAvg.buffer = expBuf;
                postAvg.offset = 0;
                postAvg.size = sizeof(ExposureState);

                VkDependencyInfo depOut = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                depOut.bufferMemoryBarrierCount = 1;
                depOut.pBufferMemoryBarriers = &postAvg;
                vk.vkCmdPipelineBarrier2(fc.commands, &depOut);
            },
        });

        return PassCount();
    }

} // namespace wxl::vulkan::render::frame
