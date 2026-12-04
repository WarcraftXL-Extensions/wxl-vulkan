// Shared Vulkan 1.3 frame utility passes & STBN generator implementation.

#include "wxl/vulkan/render/frame/FrameTools.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

#include "kFrameToolsBilateralUpsamplePs.hpp"
#include "kFrameToolsColorPyramidDownsamplePs.hpp"
#include "kFrameToolsHalfResDepthPs.hpp"
#include "kFrameToolsVs.hpp"

namespace wxl::vulkan::render::frame {

    namespace {
        struct FrameToolsPush {
            uint32_t srcSlot = core::kNoSlot;
            uint32_t halfDepthSlot = core::kNoSlot;
            uint32_t fullDepthSlot = core::kNoSlot;
            uint32_t normalSlot = core::kNoSlot;
            uint32_t stencilSlot = core::kNoSlot;
            uint32_t samplerSlot = core::kNoSlot;
            uint32_t srcWidth = 1u;
            uint32_t srcHeight = 1u;
            uint32_t dstWidth = 1u;
            uint32_t dstHeight = 1u;
            uint32_t stencilMask = 0xFFu;
            uint32_t flags = 0u;
            float invSrcSize[2] = { 1.0f, 1.0f };
            float invDstSize[2] = { 1.0f, 1.0f };
            float depthWeight = 32.0f;
            float normalPower = 16.0f;
            float pad0 = 0.0f;
            float pad1 = 0.0f;
        };
        static_assert(sizeof(FrameToolsPush) == 80 && sizeof(FrameToolsPush) <= core::kPushBytes,
                      "FrameToolsPush layout must match FrameTools.hlsl and fit within kPushBytes");

        constexpr const char* kScenePyramidTargetNames[kMaxScenePyramidMips] = {
            "scene-pyramid-mip-0",
            "scene-pyramid-mip-1",
            "scene-pyramid-mip-2",
            "scene-pyramid-mip-3",
            "scene-pyramid-mip-4",
        };

        constexpr const char* kScenePyramidPassNames[kMaxScenePyramidMips] = {
            "scene-pyramid-down-0",
            "scene-pyramid-down-1",
            "scene-pyramid-down-2",
            "scene-pyramid-down-3",
            "scene-pyramid-down-4",
        };

        // Deterministic SplitMix64 PRNG for seeding Void-and-Cluster tiles.
        struct SplitMix64 {
            uint64_t state = 0;

            explicit SplitMix64(uint64_t s) : state(s) {}

            uint64_t Next() {
                uint64_t z = (state += 0x9E3779B97F4A7C15ull);
                z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
                return z ^ (z >> 31u);
            }
        };

        // Generates a single tileable size x size blue-noise tile via Ulichney's Void-and-Cluster algorithm
        // with per-row min/max caching so a 64x64 tile runs in < 1 ms in Release.
        void GenerateVoidAndClusterTile(uint8_t* dst, uint32_t size, uint64_t seed) {
            const uint32_t n = size * size;
            if (n == 0u) {
                return;
            }
            if (size == 1u) {
                dst[0] = 128u;
                return;
            }

            const int w = static_cast<int>(size);
            const int radius = (std::min)(5, w / 2);
            const int kSpan = 2 * radius + 1;
            constexpr float kSigma = 1.5f;
            constexpr float kInvTwoSigma2 = 1.0f / (2.0f * kSigma * kSigma);

            std::vector<float> kernel(static_cast<size_t>(kSpan) * static_cast<size_t>(kSpan));
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    const float d2 = static_cast<float>(dx * dx + dy * dy);
                    kernel[static_cast<size_t>((dy + radius) * kSpan + (dx + radius))] = std::exp(-d2 * kInvTwoSigma2);
                }
            }

            const bool pow2 = (size & (size - 1u)) == 0u;
            const int mask = w - 1;
            auto wrap = [w, pow2, mask](int v) -> int {
                if (pow2) {
                    return v & mask;
                }
                int r = v % w;
                return r < 0 ? r + w : r;
            };

            std::vector<uint8_t> binary(n, 0u);
            std::vector<float> energy(n, 0.0f);
            std::vector<float> rowMaxOne(size, -std::numeric_limits<float>::infinity());
            std::vector<int> rowMaxOneIdx(size, -1);
            std::vector<float> rowMinZero(size, std::numeric_limits<float>::infinity());
            std::vector<int> rowMinZeroIdx(size, -1);

            auto recomputeRowBoth = [&](int y) {
                const int rowBase = y * w;
                float bestOne = -std::numeric_limits<float>::infinity();
                int bestOneIdx = -1;
                float bestZero = std::numeric_limits<float>::infinity();
                int bestZeroIdx = -1;
                const float* eRow = energy.data() + static_cast<size_t>(rowBase);
                const uint8_t* bRow = binary.data() + static_cast<size_t>(rowBase);
                for (int x = 0; x < w; ++x) {
                    const float e = eRow[x];
                    if (bRow[x] != 0u) {
                        if (e > bestOne) {
                            bestOne = e;
                            bestOneIdx = rowBase + x;
                        }
                    } else {
                        if (e < bestZero) {
                            bestZero = e;
                            bestZeroIdx = rowBase + x;
                        }
                    }
                }
                rowMaxOne[static_cast<size_t>(y)] = bestOne;
                rowMaxOneIdx[static_cast<size_t>(y)] = bestOneIdx;
                rowMinZero[static_cast<size_t>(y)] = bestZero;
                rowMinZeroIdx[static_cast<size_t>(y)] = bestZeroIdx;
            };

            // Branchless Phase 2+3 row scan: placed pixels have energy == +inf so min finds the largest void directly.
            auto recomputeRowMinOnly = [&](int y) {
                const int rowBase = y * w;
                const float* eRow = energy.data() + static_cast<size_t>(rowBase);
                float bestZero = std::numeric_limits<float>::infinity();
                int bestX = -1;
                for (int x = 0; x < w; ++x) {
                    const float e = eRow[x];
                    if (e < bestZero) {
                        bestZero = e;
                        bestX = x;
                    }
                }
                rowMinZero[static_cast<size_t>(y)] = bestZero;
                rowMinZeroIdx[static_cast<size_t>(y)] = bestX >= 0 ? (rowBase + bestX) : -1;
            };

            auto recomputeAllRows = [&]() {
                for (int y = 0; y < w; ++y) {
                    recomputeRowBoth(y);
                }
            };

            int xWrapped[16] = {};
            auto addKernel = [&](int px, int py, float sign) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    xWrapped[dx + radius] = wrap(px + dx);
                }
                for (int dy = -radius; dy <= radius; ++dy) {
                    const int y = wrap(py + dy);
                    float* row = energy.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                    const float* krow = kernel.data() + static_cast<size_t>(dy + radius) * static_cast<size_t>(kSpan);
                    for (int i = 0; i < kSpan; ++i) {
                        row[xWrapped[i]] += sign * krow[i];
                    }
                }
            };

            auto setPixelAndUpdate = [&](int idx, uint8_t newVal) {
                const float sign = newVal != 0u ? 1.0f : -1.0f;
                const int px = idx % w;
                const int py = idx / w;
                binary[static_cast<size_t>(idx)] = newVal;
                addKernel(px, py, sign);
                for (int dy = -radius; dy <= radius; ++dy) {
                    recomputeRowBoth(wrap(py + dy));
                }
            };

            auto findTightestOne = [&]() -> int {
                float best = -std::numeric_limits<float>::infinity();
                int bestIdx = -1;
                for (int y = 0; y < w; ++y) {
                    const int idx = rowMaxOneIdx[static_cast<size_t>(y)];
                    if (idx >= 0 && rowMaxOne[static_cast<size_t>(y)] > best) {
                        best = rowMaxOne[static_cast<size_t>(y)];
                        bestIdx = idx;
                    }
                }
                return bestIdx;
            };

            auto findLargestVoid = [&]() -> int {
                float best = std::numeric_limits<float>::infinity();
                int bestIdx = -1;
                for (int y = 0; y < w; ++y) {
                    const int idx = rowMinZeroIdx[static_cast<size_t>(y)];
                    if (idx >= 0 && rowMinZero[static_cast<size_t>(y)] < best) {
                        best = rowMinZero[static_cast<size_t>(y)];
                        bestIdx = idx;
                    }
                }
                return bestIdx;
            };

            // 1. Seed initial binary pattern (~10% ones) deterministically.
            SplitMix64 rng(seed);
            const uint32_t initOnes = (std::max)(1u, (std::min)(n / 2u, n / 10u));
            std::vector<uint32_t> perm(n);
            for (uint32_t i = 0; i < n; ++i) {
                perm[i] = i;
            }
            for (uint32_t i = 0; i < initOnes; ++i) {
                const uint32_t j = i + static_cast<uint32_t>(rng.Next() % static_cast<uint64_t>(n - i));
                std::swap(perm[i], perm[j]);
                const int idx = static_cast<int>(perm[i]);
                binary[static_cast<size_t>(idx)] = 1u;
                addKernel(idx % w, idx / w, 1.0f);
            }
            recomputeAllRows();

            // Relax initial binary pattern by moving tightest clusters into largest voids.
            const uint32_t maxRelax = (std::min)(n, 256u);
            for (uint32_t iter = 0; iter < maxRelax; ++iter) {
                const int tight = findTightestOne();
                if (tight < 0) {
                    break;
                }
                setPixelAndUpdate(tight, 0u);
                const int voidIdx = findLargestVoid();
                if (voidIdx < 0 || voidIdx == tight) {
                    setPixelAndUpdate(tight, 1u);
                    break;
                }
                setPixelAndUpdate(voidIdx, 1u);
            }

            // Snapshot initial pattern for Phase 2+3.
            const std::vector<uint8_t> initBinary = binary;
            const std::vector<float> initEnergy = energy;

            std::vector<uint32_t> ranks(n, 0u);

            // 2. Phase 1: assign ranks (initOnes - 1) down to 0 by iteratively removing tightest clusters.
            for (int r = static_cast<int>(initOnes) - 1; r >= 0; --r) {
                const int tight = findTightestOne();
                if (tight < 0) {
                    break;
                }
                ranks[static_cast<size_t>(tight)] = static_cast<uint32_t>(r);
                setPixelAndUpdate(tight, 0u);
            }

            // 3. Phase 2 & 3: restore initial pattern and assign ranks initOnes .. n-1.
            // Mark already-placed pixels with +inf so addKernel preserves +inf and row min scans stay branchless.
            energy = initEnergy;
            for (uint32_t i = 0; i < n; ++i) {
                if (initBinary[i] != 0u) {
                    energy[i] = std::numeric_limits<float>::infinity();
                }
            }
            for (int y = 0; y < w; ++y) {
                recomputeRowMinOnly(y);
            }

            for (uint32_t r = initOnes; r < n; ++r) {
                const int voidIdx = findLargestVoid();
                if (voidIdx < 0) {
                    break;
                }
                ranks[static_cast<size_t>(voidIdx)] = r;
                const int px = voidIdx % w;
                const int py = voidIdx / w;
                energy[static_cast<size_t>(voidIdx)] = std::numeric_limits<float>::infinity();
                addKernel(px, py, 1.0f);
                for (int dy = -radius; dy <= radius; ++dy) {
                    recomputeRowMinOnly(wrap(py + dy));
                }
            }

            // Quantize uniform rank permutation [0..n-1] into R8_UNORM bytes [0..255].
            for (uint32_t i = 0; i < n; ++i) {
                dst[i] = static_cast<uint8_t>((static_cast<uint64_t>(ranks[i]) * 256ull) / static_cast<uint64_t>(n));
            }
        }

        void ApplyDihedral(uint32_t x, uint32_t y, uint32_t size, uint32_t sym, uint32_t& outX, uint32_t& outY) {
            const uint32_t last = size - 1u;
            switch (sym & 7u) {
                case 0u: outX = x;        outY = y;        break;
                case 1u: outX = last - y; outY = x;        break;
                case 2u: outX = last - x; outY = last - y; break;
                case 3u: outX = y;        outY = last - x; break;
                case 4u: outX = last - x; outY = y;        break;
                case 5u: outX = x;        outY = last - y; break;
                case 6u: outX = y;        outY = x;        break;
                case 7u: outX = last - y; outY = last - x; break;
            }
        }

        void RecordFullscreenPass(const VolkDeviceTable& vk,
                                  VkCommandBuffer cmd,
                                  VkPipelineLayout layout,
                                  VkDescriptorSet bindlessSet,
                                  VkPipeline pipeline,
                                  const Target& dst,
                                  bool loadExisting,
                                  const FrameToolsPush& push) {
            if (!pipeline || !dst.view) {
                return;
            }

            VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color.imageView = dst.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = loadExisting ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rendering = { VK_STRUCTURE_TYPE_RENDERING_INFO };
            rendering.renderArea = { { 0, 0 }, { dst.desc.width, dst.desc.height } };
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &color;

            vk.vkCmdBeginRendering(cmd, &rendering);

            const VkViewport viewport = {
                0.0f, 0.0f,
                static_cast<float>(dst.desc.width),
                static_cast<float>(dst.desc.height),
                0.0f, 1.0f,
            };
            const VkRect2D scissor = { { 0, 0 }, { dst.desc.width, dst.desc.height } };
            vk.vkCmdSetViewport(cmd, 0, 1, &viewport);
            vk.vkCmdSetScissor(cmd, 0, 1, &scissor);

            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindlessSet, 0, nullptr);
            vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
            vk.vkCmdDraw(cmd, 3, 1, 0, 0);

            vk.vkCmdEndRendering(cmd);
        }

        // Ensures depth/stencil targets sampled through Bindless (which registers descriptors with
        // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) are transitioned from DEPTH_STENCIL_READ_ONLY_OPTIMAL
        // to SHADER_READ_ONLY_OPTIMAL before sampling so Vulkan 1.3 validation stays strictly clean.
        void EnsureDepthSampledLayout(const VolkDeviceTable& vk, VkCommandBuffer cmd, Target* target) {
            if (!target || !target->image.handle || !target->desc.isDepth) {
                return;
            }
            if (target->state.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                return;
            }
            VkImageAspectFlags aspect = 0;
            if (FormatHasDepth(target->desc.format)) {
                aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            if (FormatHasStencil(target->desc.format)) {
                aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            if (aspect == 0) {
                aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            }

            VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.srcStageMask = target->state.stage ? target->state.stage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            barrier.srcAccessMask = target->state.access;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout = target->state.layout;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = target->image.handle;
            barrier.subresourceRange = { aspect, 0, target->desc.mips, 0, target->desc.layers };

            VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &barrier;
            vk.vkCmdPipelineBarrier2(cmd, &dep);

            target->state = {
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            };
        }
    } // namespace

    const char* ScenePyramidTargetName(uint32_t level) {
        return level < kMaxScenePyramidMips ? kScenePyramidTargetNames[level] : kScenePyramidTargetNames[0];
    }

    void GenerateSpatioTemporalBlueNoise(uint8_t* dst, uint32_t size, uint32_t slices, uint32_t seed) {
        if (!dst || size == 0u || slices == 0u) {
            return;
        }

        const size_t slicePixels = static_cast<size_t>(size) * static_cast<size_t>(size);
        const uint32_t baseTileCount = (std::min)(slices, 8u);
        std::vector<uint8_t> baseTiles(static_cast<size_t>(baseTileCount) * slicePixels);

        for (uint32_t t = 0u; t < baseTileCount; ++t) {
            const uint64_t tileSeed = (static_cast<uint64_t>(seed) << 32u) ^
                                      (static_cast<uint64_t>(t + 1u) * 0x9E3779B97F4A7C15ull);
            GenerateVoidAndClusterTile(baseTiles.data() + static_cast<size_t>(t) * slicePixels, size, tileSeed);
        }

        // Plastic-constant R2 quasirandom toroidal shifts for slice decorrelation.
        constexpr double kAlpha1 = 0.75487766624669276005;
        constexpr double kAlpha2 = 0.56984029099805326591;

        for (uint32_t s = 0u; s < slices; ++s) {
            const uint32_t baseIdx = s % baseTileCount;
            const uint32_t sym = (s / baseTileCount) & 7u;
            const double fx = std::fmod(static_cast<double>(s) * kAlpha1, 1.0);
            const double fy = std::fmod(static_cast<double>(s) * kAlpha2, 1.0);
            const uint32_t ox = static_cast<uint32_t>(std::floor(fx * static_cast<double>(size))) % size;
            const uint32_t oy = static_cast<uint32_t>(std::floor(fy * static_cast<double>(size))) % size;

            const uint8_t* srcTile = baseTiles.data() + static_cast<size_t>(baseIdx) * slicePixels;
            uint8_t* outSlice = dst + static_cast<size_t>(s) * slicePixels;

            for (uint32_t y = 0u; y < size; ++y) {
                for (uint32_t x = 0u; x < size; ++x) {
                    uint32_t sx = 0u;
                    uint32_t sy = 0u;
                    ApplyDihedral((x + ox) % size, (y + oy) % size, size, sym, sx, sy);
                    outSlice[static_cast<size_t>(y) * size + x] = srcTile[static_cast<size_t>(sy) * size + sx];
                }
            }
        }
    }

    std::vector<uint8_t> GenerateSpatioTemporalBlueNoise(uint32_t size, uint32_t slices, uint32_t seed) {
        std::vector<uint8_t> data(static_cast<size_t>(size) * static_cast<size_t>(size) * static_cast<size_t>(slices));
        GenerateSpatioTemporalBlueNoise(data.data(), size, slices, seed);
        return data;
    }

    Result<VkShaderModule> FrameTools::CreateShaderModule(const uint32_t* words, size_t bytes, const char* label) {
        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = bytes;
        info.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &mod);
        if (vr != VK_SUCCESS || !mod) {
            return Error(std::format("FrameTools: vkCreateShaderModule({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return mod;
    }

    Result<VkPipeline> FrameTools::CreateFullscreenPipeline(VkShaderModule vs, VkShaderModule ps, const char* psEntry,
                                                            VkFormat colorFormat, bool additiveBlend, const char* label) {
        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "VsFullscreen";

        stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = ps;
        stages[1].pName = psEntry;

        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo depthStencil = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

        VkPipelineColorBlendAttachmentState blendAttachment = {};
        blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (additiveBlend) {
            blendAttachment.blendEnable = VK_TRUE;
            blendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
            blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
        }

        VkPipelineColorBlendStateCreateInfo colorBlend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        colorBlend.attachmentCount = 1;
        colorBlend.pAttachments = &blendAttachment;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamicState.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamicState.pDynamicStates = dynamics;

        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &colorFormat;

        VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        info.pNext = &rendering;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depthStencil;
        info.pColorBlendState = &colorBlend;
        info.pDynamicState = &dynamicState;
        info.layout = m_pipelineLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult vr = m_device->Vk().vkCreateGraphicsPipelines(
            m_device->Handle(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        if (vr != VK_SUCCESS || !pipeline) {
            return Error(std::format("FrameTools: vkCreateGraphicsPipelines({}) failed ({})", label, static_cast<int>(vr)), vr);
        }
        return pipeline;
    }

    Result<std::unique_ptr<FrameTools>> FrameTools::Create(rhi::Device& device,
                                                           rhi::Allocator& allocator,
                                                           core::Bindless& bindless,
                                                           core::Frames* frames) {
        std::unique_ptr<FrameTools> tools(new FrameTools());
        tools->m_device = &device;
        tools->m_allocator = &allocator;
        tools->m_bindless = &bindless;
        tools->m_frames = frames;

        core::SamplerKey linearClamp;
        linearClamp.magFilter = VK_FILTER_LINEAR;
        linearClamp.minFilter = VK_FILTER_LINEAR;
        linearClamp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        linearClamp.addressU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.addressW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linearClamp.anisotropy = 1;
        tools->m_linearSampler = bindless.Sampler(linearClamp);
        if (tools->m_linearSampler == core::kNoSlot) {
            return Error("FrameTools::Create: failed to allocate linear clamp sampler in Bindless");
        }

        const VkDescriptorSetLayout bindlessLayout = bindless.Layout();
        const VkPushConstantRange pushRange = { VK_SHADER_STAGE_ALL, 0, core::kPushBytes };
        VkPipelineLayoutCreateInfo layoutInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &bindlessLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;

        const VkResult lr = device.Vk().vkCreatePipelineLayout(device.Handle(), &layoutInfo, nullptr, &tools->m_pipelineLayout);
        if (lr != VK_SUCCESS || !tools->m_pipelineLayout) {
            return Error(std::format("FrameTools::Create: vkCreatePipelineLayout failed ({})", static_cast<int>(lr)), lr);
        }

        auto vsRes = tools->CreateShaderModule(kFrameToolsVs, sizeof(kFrameToolsVs), "VsFullscreen");
        if (!vsRes) {
            return vsRes.Failure();
        }
        tools->m_vsModule = vsRes.Value();

        auto depthRes = tools->CreateShaderModule(kFrameToolsHalfResDepthPs, sizeof(kFrameToolsHalfResDepthPs), "PsHalfResDepth");
        auto bilatRes = tools->CreateShaderModule(kFrameToolsBilateralUpsamplePs, sizeof(kFrameToolsBilateralUpsamplePs), "PsBilateralUpsample");
        auto pyrRes = tools->CreateShaderModule(kFrameToolsColorPyramidDownsamplePs, sizeof(kFrameToolsColorPyramidDownsamplePs), "PsColorPyramidDownsample");

        auto destroyTemp = [&](VkShaderModule& m) {
            if (m) {
                device.Vk().vkDestroyShaderModule(device.Handle(), m, nullptr);
                m = VK_NULL_HANDLE;
            }
        };

        if (!depthRes || !bilatRes || !pyrRes) {
            VkShaderModule mDepth = depthRes ? depthRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mBilat = bilatRes ? bilatRes.Value() : VK_NULL_HANDLE;
            VkShaderModule mPyr = pyrRes ? pyrRes.Value() : VK_NULL_HANDLE;
            destroyTemp(mDepth);
            destroyTemp(mBilat);
            destroyTemp(mPyr);
            if (!depthRes) return depthRes.Failure();
            if (!bilatRes) return bilatRes.Failure();
            return pyrRes.Failure();
        }

        VkShaderModule depthMod = depthRes.Value();
        tools->m_bilateralModule = bilatRes.Value();
        tools->m_pyramidModule = pyrRes.Value();

        auto pDepth = tools->CreateFullscreenPipeline(
            tools->m_vsModule, depthMod, "PsHalfResDepth", VK_FORMAT_R32G32B32A32_SFLOAT, false, "frame-tools-half-res-depth");
        auto pBilat = tools->CreateFullscreenPipeline(
            tools->m_vsModule, tools->m_bilateralModule, "PsBilateralUpsample",
            VK_FORMAT_R16G16B16A16_SFLOAT, false, "frame-tools-bilateral-rgba16f");
        auto pPyr = tools->CreateFullscreenPipeline(
            tools->m_vsModule, tools->m_pyramidModule, "PsColorPyramidDownsample",
            VK_FORMAT_R16G16B16A16_SFLOAT, false, "frame-tools-pyramid-rgba16f");

        destroyTemp(depthMod);

        if (!pDepth || !pBilat || !pPyr) {
            if (pDepth) tools->m_halfResDepthPipeline = pDepth.Value();
            if (pBilat) tools->m_bilateralPipelines.emplace(PipelineKey{ VK_FORMAT_R16G16B16A16_SFLOAT, false }, pBilat.Value());
            if (pPyr) tools->m_pyramidPipelines.emplace(VK_FORMAT_R16G16B16A16_SFLOAT, pPyr.Value());
            if (!pDepth) return pDepth.Failure();
            if (!pBilat) return pBilat.Failure();
            return pPyr.Failure();
        }

        tools->m_halfResDepthPipeline = pDepth.Value();
        tools->m_bilateralPipelines.emplace(PipelineKey{ VK_FORMAT_R16G16B16A16_SFLOAT, false }, pBilat.Value());
        tools->m_pyramidPipelines.emplace(VK_FORMAT_R16G16B16A16_SFLOAT, pPyr.Value());

        return tools;
    }

    FrameTools::~FrameTools() {
        if (m_allocator) {
            for (rhi::Buffer& buf : m_retainedStagingBuffers) {
                if (buf.handle) {
                    m_allocator->Destroy(buf);
                }
            }
            m_retainedStagingBuffers.clear();
        }

        if (!m_device) {
            return;
        }
        const VolkDeviceTable& vk = m_device->Vk();
        VkDevice dev = m_device->Handle();

        if (m_halfResDepthPipeline) {
            vk.vkDestroyPipeline(dev, m_halfResDepthPipeline, nullptr);
        }
        for (auto& [key, pipe] : m_bilateralPipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        for (auto& [fmt, pipe] : m_pyramidPipelines) {
            if (pipe) {
                vk.vkDestroyPipeline(dev, pipe, nullptr);
            }
        }
        if (m_pyramidModule) {
            vk.vkDestroyShaderModule(dev, m_pyramidModule, nullptr);
        }
        if (m_bilateralModule) {
            vk.vkDestroyShaderModule(dev, m_bilateralModule, nullptr);
        }
        if (m_vsModule) {
            vk.vkDestroyShaderModule(dev, m_vsModule, nullptr);
        }
        if (m_pipelineLayout) {
            vk.vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        }
    }

    VkPipeline FrameTools::BilateralPipelineFor(VkFormat format, bool additiveBlend) {
        const PipelineKey key{ format, additiveBlend };
        if (const auto it = m_bilateralPipelines.find(key); it != m_bilateralPipelines.end()) {
            return it->second;
        }
        auto res = CreateFullscreenPipeline(
            m_vsModule, m_bilateralModule, "PsBilateralUpsample", format, additiveBlend, "frame-tools-bilateral-dynamic");
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_bilateralPipelines.emplace(key, pipe);
        return pipe;
    }

    VkPipeline FrameTools::PyramidPipelineFor(VkFormat format) {
        if (const auto it = m_pyramidPipelines.find(format); it != m_pyramidPipelines.end()) {
            return it->second;
        }
        auto res = CreateFullscreenPipeline(
            m_vsModule, m_pyramidModule, "PsColorPyramidDownsample", format, false, "frame-tools-pyramid-dynamic");
        VkPipeline pipe = res ? res.Value() : VK_NULL_HANDLE;
        m_pyramidPipelines.emplace(format, pipe);
        return pipe;
    }

    Result<TargetHandle> FrameTools::EnsureBlueNoiseInternal(VkCommandBuffer cmd, TargetPool& targets, rhi::Buffer* callerStagingOut) {
        if (!cmd) {
            return Error("FrameTools::EnsureBlueNoise: null command buffer");
        }

        TargetDesc desc = TargetDesc::BlueNoise(kBlueNoiseSize, kBlueNoiseSlices, kBlueNoiseTargetName);
        desc.format = VK_FORMAT_R8_UNORM;

        auto handleRes = targets.Ensure(kBlueNoiseTargetName, desc);
        if (!handleRes) {
            return handleRes.Failure();
        }
        const TargetHandle handle = handleRes.Value();
        const Target* target = targets.Get(handle);
        if (!target || !target->image.handle) {
            return Error("FrameTools::EnsureBlueNoise: target allocation missing image handle");
        }

        m_blueNoiseTarget = handle;
        if (m_blueNoiseUploadedImage == target->image.handle) {
            return handle;
        }

        const size_t byteCount = static_cast<size_t>(kBlueNoiseSize) * kBlueNoiseSize * kBlueNoiseSlices;
        if (m_blueNoiseCpuCache.size() != byteCount) {
            m_blueNoiseCpuCache.resize(byteCount);
            GenerateSpatioTemporalBlueNoise(m_blueNoiseCpuCache.data(), kBlueNoiseSize, kBlueNoiseSlices);
        }

        rhi::BufferDesc stageDesc;
        stageDesc.size = byteCount;
        stageDesc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        stageDesc.use = rhi::MemoryUse::CpuToGpu;
        stageDesc.name = "stbn-blue-noise-staging";
        auto stageRes = m_allocator->CreateBuffer(stageDesc);
        if (!stageRes) {
            return stageRes.Failure();
        }
        rhi::Buffer staging = stageRes.Value();
        if (!staging.mapped) {
            m_allocator->Destroy(staging);
            return Error("FrameTools::EnsureBlueNoise: staging buffer is not host-mapped");
        }

        std::memcpy(staging.mapped, m_blueNoiseCpuCache.data(), byteCount);
        m_allocator->Flush(staging);

        targets.Transition(cmd, handle, ResourceUse::TransferDst);

        VkBufferImageCopy copy = {};
        copy.bufferOffset = 0;
        copy.bufferRowLength = 0;
        copy.bufferImageHeight = 0;
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kBlueNoiseSlices };
        copy.imageOffset = { 0, 0, 0 };
        copy.imageExtent = { kBlueNoiseSize, kBlueNoiseSize, 1 };

        m_device->Vk().vkCmdCopyBufferToImage(
            cmd, staging.handle, target->image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        targets.Transition(cmd, handle, ResourceUse::ReadSampledFragment);
        m_blueNoiseUploadedImage = target->image.handle;

        if (callerStagingOut) {
            *callerStagingOut = staging;
        } else if (m_frames) {
            rhi::Allocator* alloc = m_allocator;
            m_frames->Defer([alloc, staging]() mutable {
                if (staging.handle) {
                    alloc->Destroy(staging);
                }
            });
        } else {
            m_retainedStagingBuffers.push_back(staging);
        }

        return handle;
    }

    Result<TargetHandle> FrameTools::EnsureBlueNoise(VkCommandBuffer cmd, TargetPool& targets) {
        return EnsureBlueNoiseInternal(cmd, targets, nullptr);
    }

    Result<TargetHandle> FrameTools::EnsureBlueNoise(VkCommandBuffer cmd, TargetPool& targets, rhi::Buffer& stagingOut) {
        return EnsureBlueNoiseInternal(cmd, targets, &stagingOut);
    }

    uint32_t FrameTools::BlueNoiseSlot(const TargetPool& targets) const {
        const Target* t = targets.Get(m_blueNoiseTarget);
        return t ? t->bindlessSlot : core::kNoSlot;
    }

    Result<TargetHandle> FrameTools::AddHalfResDepthPass(FrameGraph& graph,
                                                         TargetPool& targets,
                                                         TargetHandle fullDepth,
                                                         std::string_view halfDepthName) {
        const Target* srcDepth = targets.Get(fullDepth);
        if (!srcDepth || !srcDepth->image.handle) {
            return Error("FrameTools::AddHalfResDepthPass: invalid fullDepth target");
        }

        const TargetDesc halfDesc = HalfResDepthDesc(srcDepth->desc.width, srcDepth->desc.height, kHalfResDepthTargetName);
        auto halfRes = targets.Ensure(halfDepthName, halfDesc);
        if (!halfRes) {
            return halfRes.Failure();
        }
        const TargetHandle halfDepth = halfRes.Value();

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const VkPipeline pipe = m_halfResDepthPipeline;
        const uint32_t linearSampler = m_linearSampler;

        graph.AddPass({
            "frame-tools-half-res-depth",
            {
                { fullDepth, ResourceUse::ReadSampledFragment },
                { halfDepth, ResourceUse::WriteColor },
            },
            [&vk, layout, bindlessSet, pipe, linearSampler, fullDepth, halfDepth](const FrameContext& fc) {
                Target* src = fc.targets ? fc.targets->Get(fullDepth) : nullptr;
                const Target* dst = fc.targets ? fc.targets->Get(halfDepth) : nullptr;
                if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                    return;
                }
                EnsureDepthSampledLayout(vk, fc.commands, src);

                FrameToolsPush push;
                push.srcSlot = src->bindlessSlot;
                push.samplerSlot = linearSampler;
                push.srcWidth = src->desc.width;
                push.srcHeight = src->desc.height;
                push.dstWidth = dst->desc.width;
                push.dstHeight = dst->desc.height;
                push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);

                RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, false, push);
            },
        });

        return halfDepth;
    }

    Result<uint32_t> FrameTools::AddBilateralUpsamplePass(FrameGraph& graph,
                                                          TargetPool& targets,
                                                          TargetHandle halfColor,
                                                          TargetHandle halfDepth,
                                                          TargetHandle fullDepth,
                                                          TargetHandle dstOut,
                                                          const BilateralUpsampleParams& params,
                                                          TargetHandle normalRoughness,
                                                          TargetHandle depthStencilForStencil) {
        const Target* tHalfColor = targets.Get(halfColor);
        const Target* tHalfDepth = targets.Get(halfDepth);
        const Target* tFullDepth = targets.Get(fullDepth);
        const Target* tDst = targets.Get(dstOut);
        if (!tHalfColor || !tHalfColor->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid halfColor target");
        }
        if (!tHalfDepth || !tHalfDepth->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid halfDepth target");
        }
        if (!tFullDepth || !tFullDepth->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid fullDepth target");
        }
        if (!tDst || !tDst->image.handle) {
            return Error("FrameTools::AddBilateralUpsamplePass: invalid dstOut target");
        }

        const VkPipeline pipe = BilateralPipelineFor(tDst->desc.format, params.additiveBlend);
        if (!pipe) {
            return Error(std::format("FrameTools::AddBilateralUpsamplePass: failed to create pipeline for format {}",
                                     static_cast<int>(tDst->desc.format)));
        }

        // Resolve stencil source: explicit depthStencilForStencil, else fall back to fullDepth if it has a stencil aspect.
        TargetHandle resolvedStencil = depthStencilForStencil;
        if (resolvedStencil == kInvalidTarget && params.stencilMask != 0u && tFullDepth->stencilBindlessSlot != core::kNoSlot) {
            resolvedStencil = fullDepth;
        }

        std::vector<PassUsage> usages;
        usages.reserve(6);
        usages.push_back({ halfColor, ResourceUse::ReadSampledFragment });
        usages.push_back({ halfDepth, ResourceUse::ReadSampledFragment });
        usages.push_back({ fullDepth, ResourceUse::ReadSampledFragment });
        if (normalRoughness != kInvalidTarget && targets.Get(normalRoughness)) {
            usages.push_back({ normalRoughness, ResourceUse::ReadSampledFragment });
        }
        if (resolvedStencil != kInvalidTarget && resolvedStencil != fullDepth && targets.Get(resolvedStencil)) {
            usages.push_back({ resolvedStencil, ResourceUse::ReadSampledFragment });
        }
        usages.push_back({ dstOut, ResourceUse::WriteColor });

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const uint32_t linearSampler = m_linearSampler;

        const uint32_t passIndex = graph.AddPass({
            "frame-tools-bilateral-upsample",
            std::move(usages),
            [&vk, layout, bindlessSet, pipe, linearSampler, halfColor, halfDepth, fullDepth,
             dstOut, normalRoughness, resolvedStencil, params](const FrameContext& fc) {
                const Target* hc = fc.targets ? fc.targets->Get(halfColor) : nullptr;
                const Target* hd = fc.targets ? fc.targets->Get(halfDepth) : nullptr;
                Target* fd = fc.targets ? fc.targets->Get(fullDepth) : nullptr;
                const Target* dst = fc.targets ? fc.targets->Get(dstOut) : nullptr;
                if (!hc || !hd || !fd || !dst ||
                    hc->bindlessSlot == core::kNoSlot ||
                    hd->bindlessSlot == core::kNoSlot ||
                    fd->bindlessSlot == core::kNoSlot) {
                    return;
                }

                const Target* nrm = (normalRoughness != kInvalidTarget) ? fc.targets->Get(normalRoughness) : nullptr;
                Target* stn = (resolvedStencil != kInvalidTarget) ? fc.targets->Get(resolvedStencil) : nullptr;

                EnsureDepthSampledLayout(vk, fc.commands, fd);
                if (stn && stn != fd) {
                    EnsureDepthSampledLayout(vk, fc.commands, stn);
                }

                uint32_t stencilSlot = core::kNoSlot;
                if (stn && params.stencilMask != 0u) {
                    if (stn->stencilBindlessSlot != core::kNoSlot) {
                        stencilSlot = stn->stencilBindlessSlot;
                    } else if (stn->desc.format == VK_FORMAT_R8_UINT) {
                        stencilSlot = stn->bindlessSlot;
                    }
                }

                FrameToolsPush push;
                push.srcSlot = hc->bindlessSlot;
                push.halfDepthSlot = hd->bindlessSlot;
                push.fullDepthSlot = fd->bindlessSlot;
                push.normalSlot = nrm ? nrm->bindlessSlot : core::kNoSlot;
                push.stencilSlot = stencilSlot;
                push.samplerSlot = linearSampler;
                push.srcWidth = hc->desc.width;
                push.srcHeight = hc->desc.height;
                push.dstWidth = dst->desc.width;
                push.dstHeight = dst->desc.height;
                push.stencilMask = params.stencilMask;
                push.flags = (static_cast<uint32_t>(params.depthChannel) & 3u) << 1u;
                push.invSrcSize[0] = 1.0f / static_cast<float>(hc->desc.width);
                push.invSrcSize[1] = 1.0f / static_cast<float>(hc->desc.height);
                push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);
                push.depthWeight = params.depthWeight;
                push.normalPower = params.normalPower;

                RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, params.additiveBlend, push);
            },
        });

        return passIndex;
    }

    Result<SceneColorPyramidResult> FrameTools::AddSceneColorPyramidPasses(FrameGraph& graph,
                                                                           TargetPool& targets,
                                                                           TargetHandle opaqueHdrColor,
                                                                           const SceneColorPyramidParams& params) {
        const Target* hdr = targets.Get(opaqueHdrColor);
        if (!hdr || !hdr->image.handle) {
            return Error("FrameTools::AddSceneColorPyramidPasses: invalid opaqueHdrColor target");
        }

        const uint32_t fullW = hdr->desc.width;
        const uint32_t fullH = hdr->desc.height;
        const uint32_t mipCount = ComputeBloomMipCount(fullW, fullH, params.mipCount);

        SceneColorPyramidResult result;
        result.mipCount = mipCount;
        if (mipCount == 0u) {
            return result;
        }

        const VkFormat pyramidFormat = hdr->desc.format;
        const VkPipeline pipe = PyramidPipelineFor(pyramidFormat);
        if (!pipe) {
            return Error(std::format("FrameTools::AddSceneColorPyramidPasses: failed to create pipeline for format {}",
                                     static_cast<int>(pyramidFormat)));
        }

        for (uint32_t i = 0u; i < mipCount; ++i) {
            TargetDesc mipDesc = TargetDesc::BloomLevel(fullW, fullH, i, pyramidFormat, kScenePyramidTargetNames[i]);
            mipDesc.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            auto mipRes = targets.Ensure(kScenePyramidTargetNames[i], mipDesc);
            if (!mipRes) {
                return mipRes.Failure();
            }
            result.mips[i] = mipRes.Value();
        }

        const VolkDeviceTable& vk = m_device->Vk();
        const VkPipelineLayout layout = m_pipelineLayout;
        const VkDescriptorSet bindlessSet = m_bindless->Set();
        const uint32_t linearSampler = m_linearSampler;

        for (uint32_t i = 0u; i < mipCount; ++i) {
            const TargetHandle srcHandle = (i == 0u) ? opaqueHdrColor : result.mips[i - 1u];
            const TargetHandle dstHandle = result.mips[i];
            const uint32_t passFlags = (i == 0u && params.karisFirstMip) ? 1u : 0u;

            graph.AddPass({
                kScenePyramidPassNames[i],
                {
                    { srcHandle, ResourceUse::ReadSampledFragment },
                    { dstHandle, ResourceUse::WriteColor },
                },
                [&vk, layout, bindlessSet, pipe, linearSampler, srcHandle, dstHandle, passFlags](const FrameContext& fc) {
                    const Target* src = fc.targets ? fc.targets->Get(srcHandle) : nullptr;
                    const Target* dst = fc.targets ? fc.targets->Get(dstHandle) : nullptr;
                    if (!src || !dst || src->bindlessSlot == core::kNoSlot) {
                        return;
                    }
                    FrameToolsPush push;
                    push.srcSlot = src->bindlessSlot;
                    push.samplerSlot = linearSampler;
                    push.srcWidth = src->desc.width;
                    push.srcHeight = src->desc.height;
                    push.dstWidth = dst->desc.width;
                    push.dstHeight = dst->desc.height;
                    push.flags = passFlags;
                    push.invSrcSize[0] = 1.0f / static_cast<float>(src->desc.width);
                    push.invSrcSize[1] = 1.0f / static_cast<float>(src->desc.height);
                    push.invDstSize[0] = 1.0f / static_cast<float>(dst->desc.width);
                    push.invDstSize[1] = 1.0f / static_cast<float>(dst->desc.height);

                    RecordFullscreenPass(vk, fc.commands, layout, bindlessSet, pipe, *dst, false, push);
                },
            });
            ++result.passesAdded;
        }

        return result;
    }

} // namespace wxl::vulkan::render::frame
