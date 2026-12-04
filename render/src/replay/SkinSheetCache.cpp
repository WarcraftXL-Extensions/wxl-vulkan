// Asynchronous BLP2 loader worker pool and VRAM LRU layer cache for the 64-bit GPU skin-sheet compositor.

#include "replay/SkinSheetCache.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>

#include "replay/Common.hpp"

namespace wxl::vulkan::render::replay::skin {

    namespace {
        double ElapsedMs(std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    } // namespace

    SheetCache::SheetCache(std::shared_ptr<native::Registry> native) : m_native(std::move(native)) {}

    SheetCache::~SheetCache() {
        Shutdown(nullptr, nullptr);
    }

    void SheetCache::StartWorkers() {
        if (m_started) return;
        m_started  = true;
        m_stopping = false;
        m_workers.reserve(kWorkerCount);
        for (uint32_t i = 0; i < kWorkerCount; ++i) {
            m_workers.emplace_back([this] { WorkerLoop(); });
        }
    }

    void SheetCache::Shutdown(rhi::Device* device, rhi::Allocator* allocator) {
        {
            std::lock_guard lock(m_mutex);
            m_stopping = true;
            m_pending.clear();
            m_ready.clear();
        }
        m_cv.notify_all();
        for (std::thread& t : m_workers) {
            if (t.joinable()) t.join();
        }
        m_workers.clear();
        m_started = false;

        if (device && allocator) {
            const auto& vk = device->Vk();
            for (auto& [key, layer] : m_gpuCache) {
                if (layer.view) vk.vkDestroyImageView(device->Handle(), layer.view, nullptr);
                if (layer.image.handle) allocator->Destroy(layer.image);
            }
        }
        m_gpuCache.clear();
        m_missing.clear();
        m_generations.clear();
        m_pendingIds.clear();
        m_cacheBytes = 0;
    }

    uint64_t SheetCache::NextGeneration(uint64_t textureId) {
        const uint64_t gen       = m_nextGen++;
        m_generations[textureId] = gen;
        return gen;
    }

    void SheetCache::Cancel(uint64_t textureId) {
        m_generations.erase(textureId);
        m_pendingIds.erase(textureId);
    }

    bool SheetCache::IsCurrent(uint64_t textureId, uint64_t generation) const {
        auto it = m_generations.find(textureId);
        return it != m_generations.end() && it->second == generation;
    }

    bool SheetCache::AllLayersResolved(const ParsedRecipe& recipe) const {
        for (const RecipeLayer& layer : recipe.layers) {
            if (m_gpuCache.contains(layer.cacheKey) || m_missing.contains(layer.cacheKey)) continue;
            return false;
        }
        return true;
    }

    void SheetCache::EnqueueReady(ReadySheet&& sheet) {
        m_pendingIds.insert(sheet.record.id);
        std::lock_guard lock(m_mutex);
        m_ready.push_back(std::move(sheet));
    }

    void SheetCache::SubmitAsync(const cap::TextureRecord& rec, uint64_t generation, ParsedRecipe&& recipe) {
        StartWorkers();
        m_pendingIds.insert(rec.id);
        AsyncJob job;
        job.record     = rec;
        job.generation = generation;
        for (const RecipeLayer& layer : recipe.layers) {
            if (!m_gpuCache.contains(layer.cacheKey) && !m_missing.contains(layer.cacheKey)) {
                job.needPaths.push_back(layer.cacheKey);
            }
        }
        job.recipe = std::move(recipe);
        {
            std::lock_guard lock(m_mutex);
            m_pending.push_back(std::move(job));
        }
        m_cv.notify_one();
    }

    ReadySheet SheetCache::LoadSync(const cap::TextureRecord& rec, uint64_t generation, ParsedRecipe&& recipe) {
        AsyncJob job;
        job.record     = rec;
        job.generation = generation;
        for (const RecipeLayer& layer : recipe.layers) {
            if (!m_gpuCache.contains(layer.cacheKey) && !m_missing.contains(layer.cacheKey)) {
                job.needPaths.push_back(layer.cacheKey);
            }
        }
        job.recipe = std::move(recipe);
        return ExecuteLoad(std::move(job));
    }

    std::vector<ReadySheet> SheetCache::TakeReady(size_t maxCount) {
        std::vector<ReadySheet> out;
        std::lock_guard         lock(m_mutex);
        while (!m_ready.empty() && out.size() < maxCount) {
            out.push_back(std::move(m_ready.front()));
            m_ready.pop_front();
        }
        return out;
    }

    void SheetCache::WorkerLoop() {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-skin-io");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            AsyncJob job;
            {
                std::unique_lock lock(m_mutex);
                m_cv.wait(lock, [this] { return m_stopping || !m_pending.empty(); });
                if (m_stopping) return;
                job = std::move(m_pending.front());
                m_pending.pop_front();
            }
            ReadySheet ready = ExecuteLoad(std::move(job));
            {
                std::lock_guard lock(m_mutex);
                if (!m_stopping) m_ready.push_back(std::move(ready));
            }
        }
    }

    ReadySheet SheetCache::ExecuteLoad(AsyncJob&& job) {
        const auto t0 = std::chrono::steady_clock::now();
        ReadySheet out;
        out.record     = job.record;
        out.generation = job.generation;
        out.recipe     = std::move(job.recipe);

        ankerl::unordered_dense::set<std::string> wanted(job.needPaths.begin(), job.needPaths.end());
        ankerl::unordered_dense::set<std::string> seen;
        std::vector<uint8_t>                      blpBytes;
        std::string                               where;

        for (const RecipeLayer& layer : out.recipe.layers) {
            if (!wanted.contains(layer.cacheKey) || !seen.insert(layer.cacheKey).second) continue;
            PreparedBlp prepared;
            if (!layer.inlineBlp.empty()) {
                if (PrepareBlpForGpu(layer.inlineBlp.data(), layer.inlineBlp.size(), prepared)) {
                    out.loaded.emplace(layer.cacheKey, std::move(prepared));
                } else {
                    out.missing.push_back(layer.cacheKey);
                }
                continue;
            }
            if (!m_native || layer.path.empty()) {
                out.missing.push_back(layer.cacheKey);
                continue;
            }
            if (!m_native->ReadData("wxl-modern-m2", layer.path, blpBytes, where, 16u << 20)) {
                out.missing.push_back(layer.cacheKey);
                continue;
            }
            if (PrepareBlpForGpu(blpBytes.data(), blpBytes.size(), prepared)) {
                out.loaded.emplace(layer.cacheKey, std::move(prepared));
            } else {
                out.missing.push_back(layer.cacheKey);
            }
        }

        out.ioMs = ElapsedMs(t0);
        return out;
    }

    void SheetCache::EvictIfNeeded(uint64_t incomingBytes, uint64_t currentFrame, rhi::Device& device,
                                   rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames) {
        while (m_cacheBytes + incomingBytes > kVramBudgetBytes && !m_gpuCache.empty()) {
            auto oldest = m_gpuCache.end();
            for (auto it = m_gpuCache.begin(); it != m_gpuCache.end(); ++it) {
                if (it->second.lastUsed == currentFrame) continue;
                if (oldest == m_gpuCache.end() || it->second.lastUsed < oldest->second.lastUsed) {
                    oldest = it;
                }
            }
            if (oldest == m_gpuCache.end()) break;

            CachedGpuLayer dead = std::move(oldest->second);
            m_cacheBytes        = (m_cacheBytes >= dead.bytes) ? (m_cacheBytes - dead.bytes) : 0;
            m_gpuCache.erase(oldest);

            if (dead.bindlessSlot != core::kNoSlot && frames) {
                bindless.RemoveImage(dead.bindlessSlot, *frames);
            }
            rhi::Device*    dev   = &device;
            rhi::Allocator* alloc = &allocator;
            rhi::Image      img   = dead.image;
            VkImageView     view  = dead.view;
            auto destroyFn = [dev, alloc, img, view]() mutable {
                if (view) dev->Vk().vkDestroyImageView(dev->Handle(), view, nullptr);
                if (img.handle) alloc->Destroy(img);
            };
            if (frames) frames->Defer(std::move(destroyFn));
            else destroyFn();
        }
    }

    bool SheetCache::UploadPreparedLayers(const ReadySheet& sheet, uint64_t frameSerial, rhi::Device& device,
                                          rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames,
                                          core::Ring& ring, VkCommandBuffer cmd, std::string& error) {
        for (const std::string& miss : sheet.missing) {
            if (m_missing.size() < 4096) m_missing.insert(miss);
        }

        const auto& vk = device.Vk();
        for (const auto& [key, blp] : sheet.loaded) {
            if (m_gpuCache.contains(key)) continue;
            if (blp.mips.empty() || blp.data.empty()) continue;

            EvictIfNeeded(blp.data.size(), frameSerial, device, allocator, bindless, frames);

            rhi::ImageDesc desc;
            desc.format = blp.format;
            desc.width  = blp.width;
            desc.height = blp.height;
            desc.mips   = static_cast<uint32_t>(blp.mips.size());
            desc.layers = 1;
            desc.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            desc.name   = "skin-layer";

            auto imgRes = allocator.CreateImage(desc);
            if (!imgRes) {
                error = std::format("CreateImage skin-layer: {}", imgRes.Failure().what);
                return false;
            }
            rhi::Image img = imgRes.Value();

            VkImageViewCreateInfo iv = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            iv.image            = img.handle;
            iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
            iv.format           = blp.format;
            iv.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, desc.mips, 0, 1 };
            VkImageView view    = VK_NULL_HANDLE;
            if (vk.vkCreateImageView(device.Handle(), &iv, nullptr, &view) != VK_SUCCESS) {
                allocator.Destroy(img);
                error = "vkCreateImageView skin-layer";
                return false;
            }

            const uint32_t slot = bindless.AddImage(view);
            if (slot == core::kNoSlot) {
                vk.vkDestroyImageView(device.Handle(), view, nullptr);
                allocator.Destroy(img);
                error = "bindless image slots full (skin-layer)";
                return false;
            }

            const core::RingSpan sp = ring.Allocate(blp.data.size(), 16);
            if (!sp.data) {
                if (frames) bindless.RemoveImage(slot, *frames);
                vk.vkDestroyImageView(device.Handle(), view, nullptr);
                allocator.Destroy(img);
                error = "staging ring full (skin-layer)";
                return false;
            }
            std::memcpy(sp.data, blp.data.data(), blp.data.size());

            ImageBarrier(vk, cmd, img.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         desc.mips, 1, 0, 0);

            std::vector<VkBufferImageCopy> copies(blp.mips.size());
            for (uint32_t m = 0; m < blp.mips.size(); ++m) {
                copies[m]                  = {};
                copies[m].bufferOffset     = sp.offset + blp.mips[m].offset;
                copies[m].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1 };
                copies[m].imageExtent      = { blp.mips[m].width, blp.mips[m].height, 1 };
            }
            vk.vkCmdCopyBufferToImage(cmd, sp.buffer, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      static_cast<uint32_t>(copies.size()), copies.data());

            ImageBarrier(vk, cmd, img.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         desc.mips, 1, 0, 0);

            CachedGpuLayer entry;
            entry.image        = img;
            entry.view         = view;
            entry.bindlessSlot = slot;
            entry.width        = blp.width;
            entry.height       = blp.height;
            entry.mips         = desc.mips;
            entry.forceOpaque  = blp.forceOpaque;
            entry.bytes        = blp.data.size();
            entry.lastUsed     = frameSerial;
            m_cacheBytes += entry.bytes;
            m_gpuCache.emplace(key, std::move(entry));
            ++m_stats.layerMisses;
        }
        return true;
    }

    const CachedGpuLayer* SheetCache::FindLayer(const std::string& cacheKey, uint64_t frameSerial) {
        auto it = m_gpuCache.find(cacheKey);
        if (it == m_gpuCache.end()) return nullptr;
        it->second.lastUsed = frameSerial;
        ++m_stats.layerHits;
        return &it->second;
    }

    CacheStats SheetCache::Stats() const {
        CacheStats s   = m_stats;
        s.cacheBytes   = m_cacheBytes;
        s.cacheEntries = m_gpuCache.size();
        s.missingCached = m_missing.size();
        return s;
    }

} // namespace wxl::vulkan::render::replay::skin
