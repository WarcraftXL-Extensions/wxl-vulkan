// Graphics pipelines: a description reduced to a key, one pipeline per key, created the first time it
// is asked for (the draw waits for it), kept in a VkPipelineCache that is saved to disk and checked
// against the GPU and driver that wrote it. What Vulkan 1.3 lets change per draw (viewport, scissor,
// culling, depth test and write, depth bias, topology within its class) is dynamic and not in the key.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_CORE_PIPELINES_HPP
#define WXL_VULKAN_RENDER_CORE_PIPELINES_HPP

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <ankerl/unordered_dense.h>
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/core/Bindless.hpp"
#include "wxl/vulkan/render/rhi/Device.hpp"

namespace wxl::vulkan::render::core {

    constexpr uint32_t kMaxColorTargets = 4;
    constexpr uint32_t kMaxVertexBindings = 4;
    constexpr uint32_t kMaxVertexAttributes = 16;

    /// A compiled program (SPIR-V), named by the hash of its words.
    constexpr uint32_t kMaxSpecialization = 16;

    struct ShaderCode {
        const uint32_t* words = nullptr;
        size_t bytes = 0;
        const char* entry = "main";
        /// Specialization constants 0 to constantCount - 1, a 32-bit word each: part of the key, so
        /// the same module specialized two ways gives two pipelines.
        const uint32_t* constants = nullptr;
        uint32_t constantCount = 0;
        /// The hash of the words, when the caller keeps it (Pipelines::CodeKey): the key then does not hash the
        /// words again. A caller that asks for a pipeline per draw must give it (hashing the SPIR-V of both
        /// stages byte by byte at each draw was most of a frame's recording).
        uint64_t codeKey = 0;
    };

    struct BlendTarget {
        bool enable = false;
        VkBlendFactor srcColor = VK_BLEND_FACTOR_ONE;
        VkBlendFactor dstColor = VK_BLEND_FACTOR_ZERO;
        VkBlendOp colorOp = VK_BLEND_OP_ADD;
        VkBlendFactor srcAlpha = VK_BLEND_FACTOR_ONE;
        VkBlendFactor dstAlpha = VK_BLEND_FACTOR_ZERO;
        VkBlendOp alphaOp = VK_BLEND_OP_ADD;
        VkColorComponentFlags writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    };

    struct VertexLayout {
        uint32_t bindingCount = 0;
        VkVertexInputBindingDescription bindings[kMaxVertexBindings] = {};
        uint32_t attributeCount = 0;
        VkVertexInputAttributeDescription attributes[kMaxVertexAttributes] = {};
    };

    struct GraphicsPipelineDesc {
        ShaderCode vertex;
        ShaderCode fragment;
        VertexLayout vertexLayout;
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; ///< its class is in the key, the topology itself is dynamic
        VkPolygonMode polygonMode = VK_POLYGON_MODE_FILL;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        bool alphaToCoverage = false;
        uint32_t colorCount = 1;
        VkFormat colorFormats[kMaxColorTargets] = { VK_FORMAT_B8G8R8A8_UNORM };
        BlendTarget blend[kMaxColorTargets];
        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        const char* name = nullptr;
    };

    struct PipelinesDesc {
        std::string cacheFile; ///< empty: no cache on disk
        /// The pipelines of the last sessions, their descriptions and programs kept beside the cache
        /// (<cacheFile>.warm), built again at once on a thread of their own, so that a frame that needs one finds it
        /// made (the same description: the same pipeline). Off: each is built in the frame that first needs it.
        bool warm = false;
    };

    /// What the warm-up did, for the log.
    struct PipelinesWarmReport {
        bool     on = false;
        uint32_t known = 0;         ///< descriptions in the warm file
        uint32_t built = 0;         ///< built by the warm-up thread
        uint32_t taken = 0;         ///< of them, asked for by a draw since
        uint32_t waited = 0;        ///< asked for while the thread was building it: the draw waited for it
        uint32_t refused = 0;       ///< refused by the driver, or a program missing
        bool     done = false;
        double   ms = 0;            ///< the thread's time so far
        std::string state;          ///< the warm file read, or why not
    };

    /// A description compacted into 32-bit words, what its key is the hash of, and what two descriptions are
    /// compared by when their keys are equal: the programs' hashes and entry points, the specialization constants, the
    /// vertex layout, the topology's class, the polygon mode, the samples, alpha to coverage, the formats and the blend.
    /// Only the first `count` words are meaningful; the rest is never read.
    struct PipelineKeyWords {
        static constexpr uint32_t kMaxWords = 4 + 2 + 10 + 2 * kMaxSpecialization + 3 * kMaxVertexBindings + 4 * kMaxVertexAttributes +
                                              9 * kMaxColorTargets;
        uint32_t count = 0;
        uint32_t words[kMaxWords];

        bool operator==(const PipelineKeyWords& other) const;
    };

    /// A pipeline the driver refused, or that Pipelines refused before asking it: its key, the VkResult (or
    /// VK_ERROR_UNKNOWN for a check of its own), what failed, and the description in one line for the log.
    struct PipelineRefusal {
        uint64_t    key = 0;
        VkResult    result = VK_SUCCESS;
        std::string what;         ///< "vkCreateGraphicsPipelines", "vkCreateShaderModule (pixel)", or the check that failed
        std::string description;  ///< programs, vertex layout, topology class, formats, blend
        std::string dump;         ///< where its programs and description were written, or empty
    };

    class Pipelines {
        public:
        static Result<std::unique_ptr<Pipelines>> Create(rhi::Device& device, const Bindless& bindless, const PipelinesDesc& desc);

        /// Saves the cache to its file.
        ~Pipelines();
        Pipelines(const Pipelines&) = delete;
        Pipelines& operator=(const Pipelines&) = delete;

        /// The pipeline for @p desc, created now when it is new. VK_NULL_HANDLE when the driver
        /// refuses it, or when the description asks what the GPU cannot do (a format it cannot draw into or
        /// blend, a vertex format or offset past its limits: checked before the driver). A refusal is
        /// written once to the log with its VkResult and description, kept (Refusals), and the same description
        /// asked again gives VK_NULL_HANDLE at once.
        VkPipeline Get(const GraphicsPipelineDesc& desc);

        /// The compute pipeline of @p code (its entry point, no specialization) over the bindless layout, for
        /// the native compute passes; made once per program (its codeKey, else the hash of its words), through the
        /// pipeline cache, kept until the end. VK_NULL_HANDLE when the driver refuses it (said once per program).
        VkPipeline GetCompute(const ShaderCode& code, const char* name);

        /// The refusals since the last call, for the caller's own count.
        uint32_t TakeRefused() {
            const uint32_t count = m_refusedSince;
            m_refusedSince       = 0;
            return count;
        }

        /// The first refusals of the session, as written to the log (at most kMaxRefusalsKept).
        const std::vector<PipelineRefusal>& Refusals() const { return m_refusals; }
        static constexpr uint32_t kMaxRefusalsKept = 16;

        /// The description of @p desc in one line: what a refusal writes to the log.
        static std::string Describe(const GraphicsPipelineDesc& desc);

        /// The key of @p desc, for callers that keep their own tables: the hash of its compacted words.
        static uint64_t Key(const GraphicsPipelineDesc& desc);

        /// @p desc compacted (PipelineKeyWords), and the hash of such words (XXH3-64).
        static void Compact(const GraphicsPipelineDesc& desc, PipelineKeyWords& out);
        static uint64_t Hash(const PipelineKeyWords& words);

        /// The hash of a program's words, for ShaderCode::codeKey (the same as the key hashes when it is 0).
        static uint64_t CodeKey(const uint32_t* words, size_t bytes);

        /// The lookups so far: asked for, answered by the draw before's (the same description), and keys that
        /// two different descriptions gave (each kept apart: never the same pipeline for both).
        struct Lookups {
            uint64_t asked = 0;
            uint64_t sameAsLast = 0;
            uint32_t sharedKeys = 0;
        };
        Lookups LookupCounts() const { return m_lookups; }

        /// Pipelines built since the last call, and the milliseconds their creation took the caller.
        uint32_t TakeBuilt(double& ms) {
            const uint32_t count = m_builtCount;
            ms                   = m_builtMs;
            m_builtCount         = 0;
            m_builtMs            = 0;
            m_builtHits          = 0;
            m_builtSlowestMs     = 0;
            return count;
        }

        /// Of the pipelines built since the last TakeBuilt: those the driver found whole in the cache
        /// (VkPipelineCreationFeedback, APPLICATION_PIPELINE_CACHE_HIT), and the slowest one in milliseconds.
        uint32_t BuiltCacheHits() const { return m_builtHits; }
        double BuiltSlowestMs() const { return m_builtSlowestMs; }

        /// Writes the cache to its file now (and the warm-up's descriptions beside it).
        void Save();

        /// The warm-up so far.
        PipelinesWarmReport WarmReport();

        uint32_t Count() const {
            return static_cast<uint32_t>(m_pipelines.size() + m_sharedKeys.size());
        }

        private:
        Pipelines() = default;

        VkShaderModule Module(const ShaderCode& code, VkResult* result = nullptr);
        /// VK_NULL_HANDLE when refused: then @p refusal (when given) says what failed and with which VkResult.
        VkPipeline Build(const GraphicsPipelineDesc& desc, bool* cacheHit = nullptr, VkShaderModule vertexModule = VK_NULL_HANDLE,
                         VkShaderModule fragmentModule = VK_NULL_HANDLE, PipelineRefusal* refusal = nullptr);
        /// What the description asks that this GPU cannot do, checked before the driver sees it (a driver
        /// may refuse it, or take it and draw garbage); empty when it can. The caller's thread only.
        std::string Check(const GraphicsPipelineDesc& desc);
        const VkFormatProperties& FormatProperties(VkFormat format);
        /// The refusal into the log, the session's list and, for the first ones, a file of its programs.
        void Refused(PipelineRefusal refusal, const GraphicsPipelineDesc& desc);

        /// The warm-up: one description as kept in the warm file.
        struct WarmStage {
            uint64_t codeKey = 0;
            char     entry[32] = {};
            uint32_t constantCount = 0;
            uint32_t constants[kMaxSpecialization] = {};
        };
        struct WarmRecord {
            uint64_t     key = 0;
            uint32_t     lastSession = 0;  ///< the session that last built or asked for it
            WarmStage    stages[2];
            VertexLayout vertexLayout;
            uint32_t     topology = 0, polygonMode = 0, samples = 0, alphaToCoverage = 0, colorCount = 0;
            uint32_t     colorFormats[kMaxColorTargets] = {};
            uint32_t     blend[kMaxColorTargets][8] = {};
            uint32_t     depthFormat = 0;
        };
        enum class WarmState : uint8_t { Pending, Building, Ready, Claimed };
        struct WarmEntry {
            WarmState  state = WarmState::Pending;
            VkPipeline pipeline = VK_NULL_HANDLE;
            /// What the thread built, compacted: a draw takes the pipeline only when its own words are these.
            std::unique_ptr<PipelineKeyWords> words;
        };
        /// One pipeline of the table: its description's words (in m_keyWords, from @p first) and the pipeline.
        struct Slot {
            uint32_t   first = 0;
            uint32_t   count = 0;
            VkPipeline pipeline = VK_NULL_HANDLE;
        };
        /// The key is already a hash (XXH3): the table takes it as it is.
        struct KeyHash {
            using is_avalanching = void;
            uint64_t operator()(uint64_t key) const noexcept { return key; }
        };
        bool Same(const Slot& slot, const PipelineKeyWords& words) const;
        Slot Keep(const PipelineKeyWords& words, VkPipeline pipeline);
        /// The pipeline of @p words under @p key, from the table or the keys shared by two descriptions; false when new.
        bool Find(uint64_t key, const PipelineKeyWords& words, VkPipeline& pipeline, bool& shared);
        void Remember(const PipelineKeyWords& words, VkPipeline pipeline);
        static WarmRecord Record(const GraphicsPipelineDesc& desc, uint64_t key);
        void LoadWarm();
        void SaveWarm();
        void WarmThread();
        /// The pipeline the warm-up made for @p key, taken out of its table (waited for while the thread builds it);
        /// false when the caller builds it itself (not in the warm file, refused, not started on: then claimed; or built
        /// for other words under the same key: then left to the table's end).
        bool TakeWarm(uint64_t key, const PipelineKeyWords& words, VkPipeline& pipeline);
        void StopWarm();

        rhi::Device* m_device = nullptr;
        VkPipelineLayout m_layout = VK_NULL_HANDLE;
        VkPipelineCache m_cache = VK_NULL_HANDLE;
        std::string m_cacheFile;
        std::unordered_map<uint64_t, VkShaderModule> m_modules;
        /// The compute pipelines by their program's key (VK_NULL_HANDLE: refused).
        std::unordered_map<uint64_t, VkPipeline> m_compute;
        // A flat table by key; the words of each description in one array (compared on a hit); the rare keys
        // two descriptions gave, apart; the description of the draw before and its pipeline (most draws ask the same).
        ankerl::unordered_dense::map<uint64_t, Slot, KeyHash> m_pipelines;
        std::vector<uint32_t> m_keyWords;
        std::vector<Slot> m_sharedKeys;
        PipelineKeyWords m_last;
        VkPipeline m_lastPipeline = VK_NULL_HANDLE;
        Lookups m_lookups;
        double m_slowestMs = 0.0;
        uint32_t m_builtCount = 0;
        double m_builtMs = 0;
        uint32_t m_builtHits = 0;
        double m_builtSlowestMs = 0;
        // The refusals.
        std::unordered_map<uint32_t, VkFormatProperties> m_formats;
        VkPhysicalDeviceLimits m_limits = {};
        bool m_limitsRead = false;
        std::vector<PipelineRefusal> m_refusals;
        uint32_t m_refusedTotal = 0;
        uint32_t m_refusedSince = 0;

        // The warm-up.
        bool m_warmOn = false;
        uint32_t m_session = 0;                                       ///< this session's number (the warm file's + 1)
        // Read from the warm file, then left as they are while the thread runs (it reads them).
        std::vector<WarmRecord> m_warmRecords;
        std::unordered_map<uint64_t, std::vector<uint32_t>> m_warmCodes;  ///< their programs (SPIR-V), by codeKey
        // The caller's own: the loaded descriptions asked for this session, the new ones and their programs.
        std::unordered_map<uint64_t, uint32_t> m_warmKeys;                ///< key -> index in m_warmRecords
        std::vector<uint64_t> m_warmUsed;
        std::vector<WarmRecord> m_newRecords;
        std::unordered_map<uint64_t, std::vector<uint32_t>> m_newCodes;
        std::mutex m_warmLock;                                        ///< m_warm, m_warmReport (the thread and the caller)
        std::condition_variable m_warmChanged;
        std::unordered_map<uint64_t, WarmEntry> m_warm;
        PipelinesWarmReport m_warmReport;
        bool m_warmStop = false;
        std::thread m_warmThread;
    };

} // namespace wxl::vulkan::render::core

#endif
