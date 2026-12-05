// Spatio-temporal blue noise (STBN) generator and its GPU texture upload for FrameTools.

#include "wxl/vulkan/render/frame/FrameTools.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace wxl::vulkan::render::frame {

    namespace {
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

    } // namespace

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

} // namespace wxl::vulkan::render::frame
