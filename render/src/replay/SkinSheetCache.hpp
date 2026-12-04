// Asynchronous BLP2 loader worker pool and VRAM LRU layer cache for the 64-bit GPU skin-sheet compositor.
// Keeps all archive I/O and legacy palette unpacking off the Vulkan replay thread, storing raw BC1/BC2/BC3 or
// BGRA8 layer textures in a bounded VRAM cache with LRU eviction.

#pragma once

#include <volk.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "wxl/host/capture/Format.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/core/Frames.hpp"
#include "wxl/vulkan/render/core/Ring.hpp"
#include "wxl/vulkan/render/native/NativeShaders.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"
#include "wxl/vulkan/render/rhi/Memory.hpp"
#include "replay/SkinBlpParser.hpp"

namespace wxl::vulkan::render::replay::skin {

    namespace cap = wxl::host::capture;

    struct CachedGpuLayer {
        rhi::Image  image;
        VkImageView view         = VK_NULL_HANDLE;
        uint32_t    bindlessSlot = core::kNoSlot;
        uint32_t    width        = 0;
        uint32_t    height       = 0;
        uint32_t    mips         = 0;
        bool        forceOpaque  = false;
        uint64_t    bytes        = 0;
        uint64_t    lastUsed     = 0;
    };

    struct ReadySheet {
        cap::TextureRecord                                     record     = {};
        uint64_t                                               generation = 0;
        ParsedRecipe                                           recipe;
        ankerl::unordered_dense::map<std::string, PreparedBlp> loaded;
        std::vector<std::string>                               missing;
        double                                                 ioMs = 0.0;
    };

    struct CacheStats {
        uint32_t composedCount = 0;
        uint32_t asyncCompleted = 0;
        uint32_t immediateHits = 0;
        uint64_t layerHits     = 0;
        uint64_t layerMisses   = 0;
        uint64_t cacheBytes    = 0;
        size_t   cacheEntries  = 0;
        size_t   missingCached = 0;
    };

    class SheetCache {
    public:
        static constexpr uint64_t kVramBudgetBytes = 128ull << 20; // 128 MiB compressed BCn VRAM cache
        static constexpr uint32_t kWorkerCount     = 4;

        explicit SheetCache(std::shared_ptr<native::Registry> native);
        ~SheetCache();

        SheetCache(const SheetCache&)            = delete;
        SheetCache& operator=(const SheetCache&) = delete;

        /// Stops background workers and destroys all cached GPU layer textures (call after GPU WaitIdle).
        void Shutdown(rhi::Device* device, rhi::Allocator* allocator);

        /// Records a new recipe generation for textureId (invalidating any older in-flight job for it).
        uint64_t NextGeneration(uint64_t textureId);

        /// Marks a destroyed textureId so any in-flight async job for it is dropped on completion.
        void Cancel(uint64_t textureId);

        /// True while textureId has an async/deferred skin-sheet composition pending.
        bool IsPending(uint64_t textureId) const { return m_pendingIds.contains(textureId); }

        /// Clears the pending flag once textureId has been composed on the GPU.
        void MarkCompleted(uint64_t textureId) { m_pendingIds.erase(textureId); }

        /// True if textureId + generation is still the latest active request.
        bool IsCurrent(uint64_t textureId, uint64_t generation) const;

        /// Returns true if every layer of the recipe is already in the GPU cache or known-missing.
        bool AllLayersResolved(const ParsedRecipe& recipe) const;

        /// Queues a recipe whose layers are all resolved to run at the next BeginFrame (avoids mid-frame pass split).
        void EnqueueReady(ReadySheet&& sheet);

        /// Submits an async background job to read/prepare missing layers for a recipe.
        void SubmitAsync(const cap::TextureRecord& rec, uint64_t generation, ParsedRecipe&& recipe);

        /// Synchronously reads/prepares missing layers (for single-frame offline replay / tests).
        ReadySheet LoadSync(const cap::TextureRecord& rec, uint64_t generation, ParsedRecipe&& recipe);

        /// Pops up to maxCount ready sheets completed by workers or deferred from mid-frame.
        std::vector<ReadySheet> TakeReady(size_t maxCount);

        /// Uploads all newly prepared layers from a ReadySheet into the VRAM cache (on the replay thread).
        bool UploadPreparedLayers(const ReadySheet& sheet, uint64_t frameSerial, rhi::Device& device,
                                  rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames,
                                  core::Ring& ring, VkCommandBuffer cmd, std::string& error);

        /// Looks up a cached GPU layer and updates its LRU stamp. Returns nullptr if absent/missing.
        const CachedGpuLayer* FindLayer(const std::string& cacheKey, uint64_t frameSerial);

        void RecordComposed(bool wasAsync) {
            ++m_stats.composedCount;
            if (wasAsync) ++m_stats.asyncCompleted;
            else ++m_stats.immediateHits;
        }

        CacheStats Stats() const;

    private:
        struct AsyncJob {
            cap::TextureRecord       record     = {};
            uint64_t                 generation = 0;
            ParsedRecipe             recipe;
            std::vector<std::string> needPaths;  // (cacheKey, path) pairs resolved via recipe
        };

        void StartWorkers();
        void WorkerLoop();
        ReadySheet ExecuteLoad(AsyncJob&& job);
        void EvictIfNeeded(uint64_t incomingBytes, uint64_t currentFrame, rhi::Device& device,
                           rhi::Allocator& allocator, core::Bindless& bindless, core::Frames* frames);

        std::shared_ptr<native::Registry> m_native;

        // Replay-thread state (no lock needed on replay thread)
        ankerl::unordered_dense::map<std::string, CachedGpuLayer> m_gpuCache;
        ankerl::unordered_dense::set<std::string>                 m_missing;
        ankerl::unordered_dense::map<uint64_t, uint64_t>          m_generations;
        ankerl::unordered_dense::set<uint64_t>                    m_pendingIds;
        uint64_t                                                  m_nextGen = 1;
        uint64_t                                                  m_cacheBytes = 0;
        CacheStats                                                m_stats;

        // Shared state with background I/O worker pool
        std::mutex              m_mutex;
        std::condition_variable m_cv;
        std::deque<AsyncJob>    m_pending;
        std::deque<ReadySheet>  m_ready;
        bool                    m_stopping = false;
        bool                    m_started  = false;
        std::vector<std::thread> m_workers;
    };

} // namespace wxl::vulkan::render::replay::skin
