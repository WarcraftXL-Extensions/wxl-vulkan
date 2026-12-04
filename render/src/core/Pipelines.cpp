// Graphics pipelines and their cache (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>

#include "wxl/host/kernels/Kernels.hpp"

namespace wxl::vulkan::render::core {

    namespace {
        // The one hash of the pipelines' keys and of the programs, XXH3-64 (the hash kernels: the variant
        // chosen at start, the same value bit for bit whichever it is).
        uint64_t Hash64(const void* data, size_t size, uint64_t seed = 0) {
            return host::kernels::Hash64(data, size, seed);
        }

        // Point, line and triangle topologies form the three classes a pipeline is made for.
        uint32_t TopologyClass(VkPrimitiveTopology topology) {
            switch (topology) {
                case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
                    return 0;
                case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
                case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
                    return 1;
                default:
                    return 2;
            }
        }

        bool FormatHasStencil(VkFormat format) {
            return format == VK_FORMAT_D24_UNORM_S8_UINT ||
                   format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                   format == VK_FORMAT_D16_UNORM_S8_UINT ||
                   format == VK_FORMAT_S8_UINT;
        }

        bool ReadFile(const std::string& path, std::vector<uint8_t>& bytes) {
            FILE* file = nullptr;

            if (fopen_s(&file, path.c_str(), "rb") != 0 || !file) {
                return false;
            }

            uint8_t chunk[1 << 16];
            size_t got = 0;

            while ((got = std::fread(chunk, 1, sizeof(chunk), file)) > 0) {
                bytes.insert(bytes.end(), chunk, chunk + got);
            }

            std::fclose(file);
            return true;
        }
    }

    uint64_t Pipelines::CodeKey(const uint32_t* words, size_t bytes) {
        return Hash64(words, bytes);
    }

    bool PipelineKeyWords::operator==(const PipelineKeyWords& other) const {
        return count == other.count && std::memcmp(words, other.words, count * sizeof(uint32_t)) == 0;
    }

    // The key's fields, written as words once, then hashed once (not one hash call per field, about 25 a draw). The
    // fields are in a fixed order; the entry points go in by their hash (a few bytes each).
    void Pipelines::Compact(const GraphicsPipelineDesc& desc, PipelineKeyWords& out) {
        uint32_t* w = out.words;
        uint32_t n = 0;
        auto put64 = [&](uint64_t value) {
            w[n++] = static_cast<uint32_t>(value);
            w[n++] = static_cast<uint32_t>(value >> 32);
        };
        const ShaderCode& vs = desc.vertex;
        const ShaderCode& fs = desc.fragment;
        put64(vs.codeKey ? vs.codeKey : CodeKey(vs.words, vs.bytes));
        put64(fs.codeKey ? fs.codeKey : CodeKey(fs.words, fs.bytes));
        const char* vsEntry = vs.entry ? vs.entry : "";
        const char* fsEntry = fs.entry ? fs.entry : "";
        put64(Hash64(fsEntry, std::strlen(fsEntry), Hash64(vsEntry, std::strlen(vsEntry))));

        const VertexLayout& layout = desc.vertexLayout;
        const uint32_t vsConstants = (std::min)(vs.constantCount, kMaxSpecialization);
        const uint32_t fsConstants = (std::min)(fs.constantCount, kMaxSpecialization);
        const uint32_t bindings = (std::min)(layout.bindingCount, kMaxVertexBindings);
        const uint32_t attributes = (std::min)(layout.attributeCount, kMaxVertexAttributes);
        const uint32_t colors = (std::min)(desc.colorCount, kMaxColorTargets);
        // The counts as given (Build refuses more constants than kMaxSpecialization): two descriptions that differ only
        // past a limit still differ.
        w[n++] = vs.constantCount;
        w[n++] = fs.constantCount;
        w[n++] = layout.bindingCount;
        w[n++] = layout.attributeCount;
        w[n++] = TopologyClass(desc.topology);
        w[n++] = static_cast<uint32_t>(desc.polygonMode);
        w[n++] = static_cast<uint32_t>(desc.samples);
        w[n++] = desc.alphaToCoverage ? 1u : 0u;
        w[n++] = desc.colorCount;
        w[n++] = static_cast<uint32_t>(desc.depthFormat);

        for (uint32_t i = 0; i < vsConstants; i++) {
            w[n++] = vs.constants[i];
        }
        for (uint32_t i = 0; i < fsConstants; i++) {
            w[n++] = fs.constants[i];
        }
        for (uint32_t i = 0; i < bindings; i++) {
            const VkVertexInputBindingDescription& b = layout.bindings[i];
            w[n++] = b.binding;
            w[n++] = b.stride;
            w[n++] = static_cast<uint32_t>(b.inputRate);
        }
        for (uint32_t i = 0; i < attributes; i++) {
            const VkVertexInputAttributeDescription& a = layout.attributes[i];
            w[n++] = a.location;
            w[n++] = a.binding;
            w[n++] = static_cast<uint32_t>(a.format);
            w[n++] = a.offset;
        }
        for (uint32_t i = 0; i < colors; i++) {
            // Field by field: BlendTarget has padding after its bool.
            const BlendTarget& blend = desc.blend[i];
            w[n++] = static_cast<uint32_t>(desc.colorFormats[i]);
            w[n++] = blend.enable ? 1u : 0u;
            w[n++] = static_cast<uint32_t>(blend.srcColor);
            w[n++] = static_cast<uint32_t>(blend.dstColor);
            w[n++] = static_cast<uint32_t>(blend.colorOp);
            w[n++] = static_cast<uint32_t>(blend.srcAlpha);
            w[n++] = static_cast<uint32_t>(blend.dstAlpha);
            w[n++] = static_cast<uint32_t>(blend.alphaOp);
            w[n++] = static_cast<uint32_t>(blend.writeMask);
        }

        out.count = n;
    }

    uint64_t Pipelines::Hash(const PipelineKeyWords& words) {
        return Hash64(words.words, words.count * sizeof(uint32_t));
    }

    uint64_t Pipelines::Key(const GraphicsPipelineDesc& desc) {
        PipelineKeyWords words;
        Compact(desc, words);
        return Hash(words);
    }

    bool Pipelines::Same(const Slot& slot, const PipelineKeyWords& words) const {
        return slot.count == words.count && std::memcmp(m_keyWords.data() + slot.first, words.words, words.count * sizeof(uint32_t)) == 0;
    }

    Pipelines::Slot Pipelines::Keep(const PipelineKeyWords& words, VkPipeline pipeline) {
        Slot slot;
        slot.first = static_cast<uint32_t>(m_keyWords.size());
        slot.count = words.count;
        slot.pipeline = pipeline;
        m_keyWords.insert(m_keyWords.end(), words.words, words.words + words.count);
        return slot;
    }

    bool Pipelines::Find(uint64_t key, const PipelineKeyWords& words, VkPipeline& pipeline, bool& shared) {
        shared = false;
        auto found = m_pipelines.find(key);

        if (found == m_pipelines.end()) {
            return false;
        }

        if (Same(found->second, words)) {
            pipeline = found->second.pipeline;
            return true;
        }

        // Another description under this key (2^-64 a pair: never seen, but never the wrong pipeline either).
        shared = true;

        for (const Slot& slot : m_sharedKeys) {
            if (Same(slot, words)) {
                pipeline = slot.pipeline;
                return true;
            }
        }

        return false;
    }

    void Pipelines::Remember(const PipelineKeyWords& words, VkPipeline pipeline) {
        m_last.count = words.count;
        std::memcpy(m_last.words, words.words, words.count * sizeof(uint32_t));
        m_lastPipeline = pipeline;
    }

    Result<std::unique_ptr<Pipelines>> Pipelines::Create(rhi::Device& device, const Bindless& bindless, const PipelinesDesc& desc) {
        std::unique_ptr<Pipelines> pipelines(new Pipelines());
        pipelines->m_device = &device;
        pipelines->m_layout = bindless.PipelineLayout();
        pipelines->m_cacheFile = desc.cacheFile;

        // A cache from another GPU or driver is refused by its header, not handed to the driver.
        std::vector<uint8_t> bytes;
        const char* state = "none on disk";

        if (!desc.cacheFile.empty() && ReadFile(desc.cacheFile, bytes)) {
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(device.Adapter().handle, &properties);
            VkPipelineCacheHeaderVersionOne header = {};
            const bool fits = bytes.size() >= sizeof(header) && (std::memcpy(&header, bytes.data(), sizeof(header)), true) &&
                              header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header.vendorID == properties.vendorID &&
                              header.deviceID == properties.deviceID && std::memcmp(header.pipelineCacheUUID, properties.pipelineCacheUUID, VK_UUID_SIZE) == 0;

            if (!fits) {
                bytes.clear();
                state = "on disk from another GPU or driver, ignored";
            } else {
                state = "loaded";
            }
        }

        VkPipelineCacheCreateInfo info = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        info.initialDataSize = bytes.size();
        info.pInitialData = bytes.empty() ? nullptr : bytes.data();
        const VkResult result = device.Vk().vkCreatePipelineCache(device.Handle(), &info, nullptr, &pipelines->m_cache);

        if (result != VK_SUCCESS) {
            return Error { std::format("the pipeline cache could not be made: {}", rhi::ResultString(result)), result };
        }

        device.Log().Info("render: pipeline cache {} ({} KiB) from {}", state, bytes.size() >> 10, desc.cacheFile.empty() ? "nowhere" : desc.cacheFile);

        if (desc.warm && !desc.cacheFile.empty()) {
            pipelines->m_warmOn = true;
            pipelines->m_warmReport.on = true;
            pipelines->LoadWarm();
            if (!pipelines->m_warmRecords.empty()) {
                pipelines->m_warmThread = std::thread([p = pipelines.get()] { p->WarmThread(); });
            } else {
                pipelines->m_warmReport.done = true;
            }
        }
        return pipelines;
    }

    Pipelines::~Pipelines() {
        StopWarm();
        Save();
        const VolkDeviceTable& vk = m_device->Vk();

        for (auto& [key, slot] : m_pipelines) {
            if (slot.pipeline) {
                vk.vkDestroyPipeline(m_device->Handle(), slot.pipeline, nullptr);
            }
        }

        for (const Slot& slot : m_sharedKeys) {
            if (slot.pipeline) {
                vk.vkDestroyPipeline(m_device->Handle(), slot.pipeline, nullptr);
            }
        }

        for (auto& [key, pipeline] : m_compute) {
            if (pipeline) {
                vk.vkDestroyPipeline(m_device->Handle(), pipeline, nullptr);
            }
        }

        for (auto& [key, module] : m_modules) {
            vk.vkDestroyShaderModule(m_device->Handle(), module, nullptr);
        }

        if (m_cache) {
            vk.vkDestroyPipelineCache(m_device->Handle(), m_cache, nullptr);
        }

        m_device->Log().Info("render: pipelines: {} made, the slowest in {:.1f} ms; {} asked for, {} the draw before's ("
                             "the key hashed once, XXH3, only when the description changed), {} keys given by two descriptions",
                             Count(), m_slowestMs, m_lookups.asked, m_lookups.sameAsLast, m_lookups.sharedKeys);
    }

    void Pipelines::Save() {
        if (m_cacheFile.empty() || !m_cache) {
            return;
        }

        size_t size = 0;
        m_device->Vk().vkGetPipelineCacheData(m_device->Handle(), m_cache, &size, nullptr);
        std::vector<uint8_t> bytes(size);

        if (!size || m_device->Vk().vkGetPipelineCacheData(m_device->Handle(), m_cache, &size, bytes.data()) != VK_SUCCESS) {
            return;
        }

        // Written beside, then moved over: a crash while writing leaves the old cache whole.
        const std::string temporary = m_cacheFile + ".tmp";
        FILE* file = nullptr;

        if (fopen_s(&file, temporary.c_str(), "wb") != 0 || !file) {
            return;
        }

        const bool written = std::fwrite(bytes.data(), 1, size, file) == size;
        std::fclose(file);
        std::error_code error;

        if (written) {
            std::filesystem::rename(temporary, m_cacheFile, error);
        }

        if (m_warmOn) {
            SaveWarm();
        }
    }

    VkShaderModule Pipelines::Module(const ShaderCode& code, VkResult* result) {
        const uint64_t key = code.codeKey ? code.codeKey : CodeKey(code.words, code.bytes);
        auto found = m_modules.find(key);

        if (found != m_modules.end()) {
            return found->second;
        }

        VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = code.bytes;
        info.pCode = code.words;
        VkShaderModule module = VK_NULL_HANDLE;
        const VkResult made = code.words && code.bytes ? m_device->Vk().vkCreateShaderModule(m_device->Handle(), &info, nullptr, &module)
                                                       : VK_ERROR_INITIALIZATION_FAILED;

        if (made != VK_SUCCESS) {
            if (result) {
                *result = made;
            }
            return VK_NULL_HANDLE;
        }

        m_modules.emplace(key, module);
        return module;
    }

    VkPipeline Pipelines::GetCompute(const ShaderCode& code, const char* name) {
        const uint64_t key = code.codeKey ? code.codeKey : CodeKey(code.words, code.bytes);
        if (const auto found = m_compute.find(key); found != m_compute.end()) {
            return found->second;
        }

        VkResult made = VK_SUCCESS;
        const VkShaderModule module = Module(code, &made);
        VkPipeline pipeline = VK_NULL_HANDLE;
        if (module) {
            VkComputePipelineCreateInfo info = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
            info.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.module = module;
            info.stage.pName = code.entry;
            info.layout = m_layout;
            made = m_device->Vk().vkCreateComputePipelines(m_device->Handle(), m_cache, 1, &info, nullptr, &pipeline);
            if (made != VK_SUCCESS) {
                pipeline = VK_NULL_HANDLE;
            }
        }

        if (!pipeline) {
            m_device->Log().Error("render: compute pipeline {} ({:016x}) refused: {} ({})", name ? name : "?", key,
                                  module ? "vkCreateComputePipelines" : "vkCreateShaderModule", static_cast<int>(made));
        } else {
            m_device->Log().Info("render: compute pipeline {} ({:016x}) made", name ? name : "?", key);
        }

        m_compute.emplace(key, pipeline);
        return pipeline;
    }

    VkPipeline Pipelines::Get(const GraphicsPipelineDesc& desc) {
        // Compacted, then compared with the draw before's: the key is hashed only when the description changed.
        PipelineKeyWords words;
        Compact(desc, words);
        ++m_lookups.asked;

        if (words == m_last) {
            ++m_lookups.sameAsLast;
            return m_lastPipeline;
        }

        const uint64_t key = Hash(words);
        VkPipeline known = VK_NULL_HANDLE;
        bool shared = false;

        if (Find(key, words, known, shared)) {
            Remember(words, known);
            return known;
        }

        if (shared) {
            // Built apart, kept apart, never in the warm file (whose records are by key).
            ++m_lookups.sharedKeys;
            m_device->Log().Error("render: pipeline key {:016x} given by two descriptions: the second built and kept apart", key);
        }

        if (m_warmOn && !shared) {
            if (m_warmKeys.contains(key)) {
                m_warmUsed.push_back(key);
            }

            VkPipeline warm = VK_NULL_HANDLE;

            if (TakeWarm(key, words, warm)) {
                m_pipelines.emplace(key, Keep(words, warm));
                Remember(words, warm);
                return warm;
            }
        }

        const auto start = std::chrono::steady_clock::now();
        bool cacheHit = false;
        PipelineRefusal refusal;
        refusal.key = key;
        // What this GPU cannot do is refused here, with the reason, before the driver sees it.
        refusal.what = Check(desc);
        VkPipeline pipeline = VK_NULL_HANDLE;

        if (!refusal.what.empty()) {
            refusal.result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        } else {
            pipeline = Build(desc, &cacheHit, VK_NULL_HANDLE, VK_NULL_HANDLE, &refusal);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        m_slowestMs = ms > m_slowestMs ? ms : m_slowestMs;
        m_builtSlowestMs = ms > m_builtSlowestMs ? ms : m_builtSlowestMs;
        m_builtHits += cacheHit ? 1u : 0u;
        ++m_builtCount;
        m_builtMs += ms;
        // A refused description keeps its VK_NULL_HANDLE: asked again, it is refused at once.
        if (shared) {
            m_sharedKeys.push_back(Keep(words, pipeline));
        } else {
            m_pipelines.emplace(key, Keep(words, pipeline));
        }
        Remember(words, pipeline);

        if (pipeline && m_warmOn && !shared && !m_warmKeys.contains(key)) {
            // Kept for the next sessions' warm-up, with its programs.
            m_newRecords.push_back(Record(desc, key));
            m_newRecords.back().lastSession = m_session;
            const ShaderCode* codes[2] = { &desc.vertex, &desc.fragment };

            for (uint32_t i = 0; i < 2; i++) {
                const uint64_t codeKey = m_newRecords.back().stages[i].codeKey;

                if (!m_warmCodes.contains(codeKey) && !m_newCodes.contains(codeKey)) {
                    m_newCodes.emplace(codeKey, std::vector<uint32_t>(codes[i]->words, codes[i]->words + codes[i]->bytes / 4));
                }
            }

            m_warmKeys.emplace(key, UINT32_MAX);
        }

        if (!pipeline) {
            Refused(std::move(refusal), desc);
        } else if (ms > 2.0) {
            m_device->Log().Info("render: pipeline {:016x} ({}) made in {:.1f} ms", key, desc.name ? desc.name : "?", ms);
        }

        return pipeline;
    }

    VkPipeline Pipelines::Build(const GraphicsPipelineDesc& desc, bool* cacheHit, VkShaderModule vertexModule, VkShaderModule fragmentModule,
                                PipelineRefusal* refusal) {
        auto fail = [refusal](const char* what, VkResult result) -> VkPipeline {
            if (refusal) {
                refusal->what = what;
                refusal->result = result;
            }
            return VK_NULL_HANDLE;
        };
        // Constant i of a stage is word i of its list: one map serves both stages.
        VkSpecializationMapEntry entries[kMaxSpecialization];

        for (uint32_t i = 0; i < kMaxSpecialization; i++) {
            entries[i] = { i, i * 4, 4 };
        }

        const ShaderCode* codes[2] = { &desc.vertex, &desc.fragment };
        const VkShaderStageFlagBits kinds[2] = { VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT };
        VkSpecializationInfo specialization[2] = {};
        VkPipelineShaderStageCreateInfo stages[2] = {};

        for (uint32_t i = 0; i < 2; i++) {
            stages[i] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            stages[i].stage = kinds[i];
            const VkShaderModule given = i == 0 ? vertexModule : fragmentModule;
            VkResult moduleResult = VK_SUCCESS;
            stages[i].module = given ? given : Module(*codes[i], &moduleResult);
            stages[i].pName = codes[i]->entry;

            if (!stages[i].module) {
                return fail(i == 0 ? "vkCreateShaderModule (vertex)" : "vkCreateShaderModule (pixel)", moduleResult);
            }

            if (codes[i]->constantCount > kMaxSpecialization) {
                m_device->Log().Error("render: pipeline {} has more than {} specialization constants", desc.name ? desc.name : "?", kMaxSpecialization);
                return fail("more specialization constants than kMaxSpecialization", VK_ERROR_INITIALIZATION_FAILED);
            }

            if (codes[i]->constantCount) {
                specialization[i].mapEntryCount = codes[i]->constantCount;
                specialization[i].pMapEntries = entries;
                specialization[i].dataSize = codes[i]->constantCount * 4;
                specialization[i].pData = codes[i]->constants;
                stages[i].pSpecializationInfo = &specialization[i];
            }
        }


        VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vertexInput.vertexBindingDescriptionCount = desc.vertexLayout.bindingCount;
        vertexInput.pVertexBindingDescriptions = desc.vertexLayout.bindings;
        vertexInput.vertexAttributeDescriptionCount = desc.vertexLayout.attributeCount;
        vertexInput.pVertexAttributeDescriptions = desc.vertexLayout.attributes;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        inputAssembly.topology = desc.topology;

        VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = desc.polygonMode;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = desc.samples;
        multisample.alphaToCoverageEnable = desc.alphaToCoverage;

        VkPipelineDepthStencilStateCreateInfo depth = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depth.front.compareMask = 0xFFu;
        depth.back.compareMask  = 0xFFu;

        VkPipelineColorBlendAttachmentState blends[kMaxColorTargets] = {};

        for (uint32_t i = 0; i < desc.colorCount && i < kMaxColorTargets; i++) {
            const BlendTarget& from = desc.blend[i];
            blends[i].blendEnable = from.enable;
            blends[i].srcColorBlendFactor = from.srcColor;
            blends[i].dstColorBlendFactor = from.dstColor;
            blends[i].colorBlendOp = from.colorOp;
            blends[i].srcAlphaBlendFactor = from.srcAlpha;
            blends[i].dstAlphaBlendFactor = from.dstAlpha;
            blends[i].alphaBlendOp = from.alphaOp;
            blends[i].colorWriteMask = from.writeMask;
        }

        VkPipelineColorBlendStateCreateInfo blend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        blend.attachmentCount = desc.colorCount;
        blend.pAttachments = blends;

        const VkDynamicState dynamics[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dynamic = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamic.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamics) / sizeof(dynamics[0]));
        dynamic.pDynamicStates = dynamics;

        // Whether the driver found the pipeline whole in the cache (core in Vulkan 1.3).
        VkPipelineCreationFeedback feedback = {};
        VkPipelineCreationFeedback stageFeedback[2] = {};
        VkPipelineCreationFeedbackCreateInfo feedbackInfo = { VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO };
        feedbackInfo.pPipelineCreationFeedback = &feedback;
        feedbackInfo.pipelineStageCreationFeedbackCount = 2;
        feedbackInfo.pPipelineStageCreationFeedbacks = stageFeedback;

        VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
        rendering.pNext = &feedbackInfo;
        rendering.colorAttachmentCount = desc.colorCount;
        rendering.pColorAttachmentFormats = desc.colorFormats;
        rendering.depthAttachmentFormat = desc.depthFormat;
        rendering.stencilAttachmentFormat = FormatHasStencil(desc.depthFormat) ? desc.depthFormat : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        info.pNext = &rendering;
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = m_layout;

        VkPipeline pipeline = VK_NULL_HANDLE;

        const VkResult made = m_device->Vk().vkCreateGraphicsPipelines(m_device->Handle(), m_cache, 1, &info, nullptr, &pipeline);

        if (made != VK_SUCCESS || !pipeline) {
            // A failed create may still hand back a handle for the pipelines it made: none here (one asked for).
            return fail("vkCreateGraphicsPipelines", made != VK_SUCCESS ? made : VK_ERROR_UNKNOWN);
        }

        if (cacheHit) {
            *cacheHit = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) &&
                        (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
        }
        return pipeline;
    }

    // A refused pipeline said with its VkResult and description; what the GPU cannot do, checked first.
    namespace {
        const char* FormatName(VkFormat format) {
            switch (format) {
                case VK_FORMAT_UNDEFINED: return "none";
                case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
                case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
                case VK_FORMAT_R8G8B8A8_USCALED: return "R8G8B8A8_USCALED";
                case VK_FORMAT_R8G8_SNORM: return "R8G8_SNORM";
                case VK_FORMAT_R16G16_SFLOAT: return "R16G16_SFLOAT";
                case VK_FORMAT_R16G16_SSCALED: return "R16G16_SSCALED";
                case VK_FORMAT_R32_SFLOAT: return "R32_SFLOAT";
                case VK_FORMAT_R32G32_SFLOAT: return "R32G32_SFLOAT";
                case VK_FORMAT_R32G32B32_SFLOAT: return "R32G32B32_SFLOAT";
                case VK_FORMAT_R32G32B32A32_SFLOAT: return "R32G32B32A32_SFLOAT";
                case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return "BC1_RGBA_UNORM";
                case VK_FORMAT_BC2_UNORM_BLOCK: return "BC2_UNORM";
                case VK_FORMAT_BC3_UNORM_BLOCK: return "BC3_UNORM";
                case VK_FORMAT_D24_UNORM_S8_UINT: return "D24_UNORM_S8_UINT";
                case VK_FORMAT_D32_SFLOAT: return "D32_SFLOAT";
                case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32_SFLOAT_S8_UINT";
                default: return nullptr;
            }
        }

        std::string Format(VkFormat format) {
            const char* name = FormatName(format);
            return name ? std::string(name) : std::format("format {}", static_cast<int>(format));
        }

        void WriteBytes(const std::filesystem::path& path, const void* data, size_t size) {
            FILE* file = nullptr;
            if (_wfopen_s(&file, path.c_str(), L"wb") == 0 && file) {
                std::fwrite(data, 1, size, file);
                std::fclose(file);
            }
        }
    }

    std::string Pipelines::Describe(const GraphicsPipelineDesc& desc) {
        const uint64_t vertexKey = desc.vertex.codeKey ? desc.vertex.codeKey : CodeKey(desc.vertex.words, desc.vertex.bytes);
        const uint64_t pixelKey = desc.fragment.codeKey ? desc.fragment.codeKey : CodeKey(desc.fragment.words, desc.fragment.bytes);
        std::string out = std::format("vertex program {:016x} ({}, {} words), pixel program {:016x} ({}, {} words); topology {} (class {}), polygons {}, "
                                      "samples {}, alpha to coverage {}; ",
                                      vertexKey, desc.vertex.entry ? desc.vertex.entry : "?", desc.vertex.bytes / 4, pixelKey,
                                      desc.fragment.entry ? desc.fragment.entry : "?", desc.fragment.bytes / 4, static_cast<int>(desc.topology),
                                      TopologyClass(desc.topology), desc.polygonMode == VK_POLYGON_MODE_FILL ? "filled" : "lines or points",
                                      static_cast<int>(desc.samples), desc.alphaToCoverage ? "on" : "off");

        for (uint32_t i = 0; i < desc.colorCount && i < kMaxColorTargets; i++) {
            const BlendTarget& b = desc.blend[i];
            out += std::format("colour {} {}, blend {} ({} {} {} / {} {} {}, mask {:#x}); ", i, Format(desc.colorFormats[i]), b.enable ? "on" : "off",
                               static_cast<int>(b.srcColor), static_cast<int>(b.dstColor), static_cast<int>(b.colorOp), static_cast<int>(b.srcAlpha),
                               static_cast<int>(b.dstAlpha), static_cast<int>(b.alphaOp), static_cast<uint32_t>(b.writeMask));
        }

        out += std::format("depth {}; vertex bindings", Format(desc.depthFormat));

        for (uint32_t i = 0; i < desc.vertexLayout.bindingCount && i < kMaxVertexBindings; i++) {
            const auto& binding = desc.vertexLayout.bindings[i];
            out += std::format(" {} stride {}", binding.binding, binding.stride);
        }

        out += ", attributes (location format offset binding)";

        for (uint32_t i = 0; i < desc.vertexLayout.attributeCount && i < kMaxVertexAttributes; i++) {
            const auto& a = desc.vertexLayout.attributes[i];
            out += std::format(" {} {} {} {}", a.location, Format(a.format), a.offset, a.binding);
        }

        return out;
    }

    const VkFormatProperties& Pipelines::FormatProperties(VkFormat format) {
        auto found = m_formats.find(static_cast<uint32_t>(format));

        if (found != m_formats.end()) {
            return found->second;
        }

        VkFormatProperties properties = {};
        vkGetPhysicalDeviceFormatProperties(m_device->Adapter().handle, format, &properties);
        return m_formats.emplace(static_cast<uint32_t>(format), properties).first->second;
    }

    std::string Pipelines::Check(const GraphicsPipelineDesc& desc) {
        if (!m_limitsRead) {
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(m_device->Adapter().handle, &properties);
            m_limits = properties.limits;
            m_limitsRead = true;
        }

        for (uint32_t i = 0; i < desc.colorCount && i < kMaxColorTargets; i++) {
            const VkFormat format = desc.colorFormats[i];

            if (format == VK_FORMAT_UNDEFINED) {
                continue;
            }

            const VkFormatFeatureFlags features = FormatProperties(format).optimalTilingFeatures;

            if (!(features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
                return std::format("colour target {} in {}, a format this GPU cannot draw into", i, Format(format));
            }

            if (desc.blend[i].enable && !(features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT)) {
                return std::format("blending into colour target {} in {}, a format this GPU cannot blend", i, Format(format));
            }
        }

        if (desc.depthFormat != VK_FORMAT_UNDEFINED &&
            !(FormatProperties(desc.depthFormat).optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            return std::format("depth target in {}, not a depth format of this GPU", Format(desc.depthFormat));
        }

        const VertexLayout& layout = desc.vertexLayout;

        if (layout.bindingCount > kMaxVertexBindings || layout.bindingCount > m_limits.maxVertexInputBindings ||
            layout.attributeCount > kMaxVertexAttributes || layout.attributeCount > m_limits.maxVertexInputAttributes) {
            return std::format("{} vertex bindings and {} attributes", layout.bindingCount, layout.attributeCount);
        }

        for (uint32_t i = 0; i < layout.bindingCount; i++) {
            if (layout.bindings[i].stride > m_limits.maxVertexInputBindingStride) {
                return std::format("vertex stride {} past the GPU's {}", layout.bindings[i].stride, m_limits.maxVertexInputBindingStride);
            }
        }

        uint32_t locations = 0;

        for (uint32_t i = 0; i < layout.attributeCount; i++) {
            const VkVertexInputAttributeDescription& a = layout.attributes[i];
            bool bound = false;

            for (uint32_t b = 0; b < layout.bindingCount; b++) {
                bound = bound || layout.bindings[b].binding == a.binding;
            }

            if (!bound || a.location >= 32 || a.location >= m_limits.maxVertexInputAttributes || (locations & (1u << a.location))) {
                return std::format("vertex attribute at location {} (binding {}): unbound, past the limits or given twice", a.location, a.binding);
            }

            locations |= 1u << a.location;

            if (a.offset > m_limits.maxVertexInputAttributeOffset) {
                return std::format("vertex attribute at location {}: offset {} past the GPU's {}", a.location, a.offset,
                                   m_limits.maxVertexInputAttributeOffset);
            }

            if (!(FormatProperties(a.format).bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
                return std::format("vertex attribute at location {} in {}, not a vertex format of this GPU", a.location, Format(a.format));
            }
        }

        return {};
    }

    void Pipelines::Refused(PipelineRefusal refusal, const GraphicsPipelineDesc& desc) {
        ++m_refusedTotal;
        ++m_refusedSince;
        refusal.description = Describe(desc);
        const bool detailed = m_refusals.size() < kMaxRefusalsKept;

        // The first ones' programs beside the cache, for spirv-val and the replay out of the game.
        if (detailed && !m_cacheFile.empty()) {
            std::error_code error;
            const std::filesystem::path folder = std::filesystem::path(m_cacheFile).parent_path() / "refused-pipelines";
            std::filesystem::create_directories(folder, error);
            const std::string stem = std::format("{:016x}", refusal.key);

            if (!error) {
                if (desc.vertex.words) {
                    WriteBytes(folder / (stem + ".vs.spv"), desc.vertex.words, desc.vertex.bytes);
                }
                if (desc.fragment.words) {
                    WriteBytes(folder / (stem + ".ps.spv"), desc.fragment.words, desc.fragment.bytes);
                }
                const std::string text = std::format("pipeline {} ({}): {}: {}\n{}\n", stem, desc.name ? desc.name : "?", refusal.what,
                                                     rhi::ResultString(refusal.result), refusal.description);
                WriteBytes(folder / (stem + ".txt"), text.data(), text.size());
                const std::u8string u8 = (folder / stem).u8string();
                refusal.dump = std::string(reinterpret_cast<const char*>(u8.data()), u8.size()) + ".*";
            }
        }

        // Once per description (a refused key stays refused); detailed for the first ones, then at 32, 64, 128...
        if (detailed) {
            m_device->Log().Error("render: pipeline {:016x} ({}) refused: {}: {} (its draws are skipped, counted as \"pipeline\"); {}{}",
                                  refusal.key, desc.name ? desc.name : "?", refusal.what, rhi::ResultString(refusal.result),
                                  refusal.description, refusal.dump.empty() ? std::string() : "; programs and description in " + refusal.dump);
            m_refusals.push_back(std::move(refusal));
        } else if ((m_refusedTotal & (m_refusedTotal - 1)) == 0) {
            m_device->Log().Error("render: {} pipelines refused this session (the last {:016x}: {}: {})", m_refusedTotal, refusal.key, refusal.what,
                                  rhi::ResultString(refusal.result));
        }
    }

} // namespace wxl::vulkan::render::core

// The warm-up of the pipelines of the last sessions.
namespace wxl::vulkan::render::core {

    namespace {
        constexpr uint32_t kWarmMagic = 0x5750534Du;  // 'MSPW'
        /// The keys and the programs' hashes are XXH3. A file of another version is ignored, then
        /// written again at the end of the session: the warm-up starts cold once.
        constexpr uint32_t kWarmVersion = 2;
        /// A description no session asked for in this many sessions is left out of the warm file (a guess).
        constexpr uint32_t kWarmKeepSessions = 8;

        struct WarmHeader {
            uint32_t magic = kWarmMagic;
            uint32_t version = kWarmVersion;
            uint32_t recordBytes = 0;
            uint32_t session = 0;
            uint32_t codes = 0;
            uint32_t records = 0;
        };
    }

    Pipelines::WarmRecord Pipelines::Record(const GraphicsPipelineDesc& desc, uint64_t key) {
        WarmRecord r;
        r.key = key;
        const ShaderCode* codes[2] = { &desc.vertex, &desc.fragment };

        for (uint32_t i = 0; i < 2; i++) {
            WarmStage& stage = r.stages[i];
            stage.codeKey = codes[i]->codeKey ? codes[i]->codeKey : CodeKey(codes[i]->words, codes[i]->bytes);
            strncpy_s(stage.entry, codes[i]->entry ? codes[i]->entry : "main", _TRUNCATE);
            stage.constantCount = (std::min)(codes[i]->constantCount, kMaxSpecialization);

            for (uint32_t c = 0; c < stage.constantCount; c++) {
                stage.constants[c] = codes[i]->constants[c];
            }
        }

        r.vertexLayout = desc.vertexLayout;
        r.topology = static_cast<uint32_t>(desc.topology);
        r.polygonMode = static_cast<uint32_t>(desc.polygonMode);
        r.samples = static_cast<uint32_t>(desc.samples);
        r.alphaToCoverage = desc.alphaToCoverage ? 1u : 0u;
        r.colorCount = desc.colorCount;

        for (uint32_t i = 0; i < kMaxColorTargets; i++) {
            const BlendTarget& b = desc.blend[i];
            r.colorFormats[i] = static_cast<uint32_t>(desc.colorFormats[i]);
            const uint32_t fields[8] = { static_cast<uint32_t>(b.enable), static_cast<uint32_t>(b.srcColor), static_cast<uint32_t>(b.dstColor),
                                         static_cast<uint32_t>(b.colorOp), static_cast<uint32_t>(b.srcAlpha), static_cast<uint32_t>(b.dstAlpha),
                                         static_cast<uint32_t>(b.alphaOp), static_cast<uint32_t>(b.writeMask) };
            std::memcpy(r.blend[i], fields, sizeof(fields));
        }

        r.depthFormat = static_cast<uint32_t>(desc.depthFormat);
        return r;
    }

    void Pipelines::LoadWarm() {
        const std::string path = m_cacheFile + ".warm";
        std::vector<uint8_t> bytes;
        m_session = 1;

        if (!ReadFile(path, bytes)) {
            m_warmReport.state = "no warm file yet (" + path + ")";
            return;
        }

        WarmHeader header;
        size_t at = sizeof(header);

        if (bytes.size() < sizeof(header) || (std::memcpy(&header, bytes.data(), sizeof(header)), header.magic != kWarmMagic) ||
            header.version != kWarmVersion || header.recordBytes != sizeof(WarmRecord)) {
            const bool ours = bytes.size() >= sizeof(header) && header.magic == kWarmMagic;
            m_warmReport.state = ours && header.version < kWarmVersion
                                     ? std::format("warm file of version {} ({} KiB), ignored: version {} hashes the keys with XXH3, "
                                                   "this session's pipelines are written over it ({})",
                                                   header.version, bytes.size() >> 10, kWarmVersion, path)
                                     : "warm file of another version, ignored (" + path + ")";
            return;
        }

        m_session = header.session + 1;

        for (uint32_t i = 0; i < header.codes; i++) {
            uint64_t key = 0;
            uint32_t words = 0;

            if (at + 12 > bytes.size()) {
                break;
            }

            std::memcpy(&key, bytes.data() + at, 8);
            std::memcpy(&words, bytes.data() + at + 8, 4);
            at += 12;

            if (at + static_cast<size_t>(words) * 4 > bytes.size()) {
                break;
            }

            std::vector<uint32_t> code(words);
            std::memcpy(code.data(), bytes.data() + at, static_cast<size_t>(words) * 4);
            at += static_cast<size_t>(words) * 4;
            m_warmCodes.emplace(key, std::move(code));
        }

        for (uint32_t i = 0; i < header.records && at + sizeof(WarmRecord) <= bytes.size(); i++, at += sizeof(WarmRecord)) {
            WarmRecord r;
            std::memcpy(&r, bytes.data() + at, sizeof(r));

            if (!m_warmCodes.contains(r.stages[0].codeKey) || !m_warmCodes.contains(r.stages[1].codeKey) || m_warmKeys.contains(r.key) ||
                r.colorCount > kMaxColorTargets || r.vertexLayout.bindingCount > kMaxVertexBindings ||
                r.vertexLayout.attributeCount > kMaxVertexAttributes) {
                continue;
            }

            m_warmKeys.emplace(r.key, static_cast<uint32_t>(m_warmRecords.size()));
            m_warm.emplace(r.key, WarmEntry {});
            m_warmRecords.push_back(r);
        }

        m_warmReport.known = static_cast<uint32_t>(m_warmRecords.size());
        m_warmReport.state = std::format("{} descriptions and {} programs from {} ({} KiB), session {}", m_warmRecords.size(), m_warmCodes.size(),
                                         path, bytes.size() >> 10, m_session);
    }

    void Pipelines::SaveWarm() {
        std::vector<WarmRecord> records;
        std::unordered_map<uint64_t, bool> used;

        for (uint64_t key : m_warmUsed) {
            used[key] = true;
        }

        for (const WarmRecord& r : m_warmRecords) {
            WarmRecord kept = r;

            if (used.contains(r.key)) {
                kept.lastSession = m_session;
            }

            if (m_session - kept.lastSession < kWarmKeepSessions) {
                records.push_back(kept);
            }
        }

        records.insert(records.end(), m_newRecords.begin(), m_newRecords.end());
        std::vector<uint8_t> out(sizeof(WarmHeader));
        std::unordered_map<uint64_t, bool> written;
        uint32_t codes = 0;

        auto put = [&out](const void* data, size_t size) {
            const uint8_t* b = static_cast<const uint8_t*>(data);
            out.insert(out.end(), b, b + size);
        };

        for (const WarmRecord& r : records) {
            for (const WarmStage& stage : r.stages) {
                if (written.contains(stage.codeKey)) {
                    continue;
                }

                const std::vector<uint32_t>* code = nullptr;

                if (auto a = m_warmCodes.find(stage.codeKey); a != m_warmCodes.end()) {
                    code = &a->second;
                } else if (auto b = m_newCodes.find(stage.codeKey); b != m_newCodes.end()) {
                    code = &b->second;
                }

                if (!code) {
                    continue;
                }

                const uint32_t words = static_cast<uint32_t>(code->size());
                put(&stage.codeKey, 8);
                put(&words, 4);
                put(code->data(), static_cast<size_t>(words) * 4);
                written.emplace(stage.codeKey, true);
                codes++;
            }
        }

        for (const WarmRecord& r : records) {
            put(&r, sizeof(r));
        }

        WarmHeader header;
        header.recordBytes = sizeof(WarmRecord);
        header.session = m_session;
        header.codes = codes;
        header.records = static_cast<uint32_t>(records.size());
        std::memcpy(out.data(), &header, sizeof(header));

        // Written beside, then moved over, as the cache.
        const std::string path = m_cacheFile + ".warm";
        const std::string temporary = path + ".tmp";
        FILE* file = nullptr;

        if (fopen_s(&file, temporary.c_str(), "wb") != 0 || !file) {
            return;
        }

        const bool ok = std::fwrite(out.data(), 1, out.size(), file) == out.size();
        std::fclose(file);
        std::error_code error;

        if (ok) {
            std::filesystem::rename(temporary, path, error);
        }
    }

    void Pipelines::WarmThread() {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-pipeline-warm");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        const auto start = std::chrono::steady_clock::now();
        const VolkDeviceTable& vk = m_device->Vk();

        // In the order of the file: the order the pipelines were first asked for (the login screen's first).
        for (const WarmRecord& r : m_warmRecords) {
            {
                std::lock_guard lock(m_warmLock);

                if (m_warmStop) {
                    break;
                }

                WarmEntry& entry = m_warm[r.key];

                if (entry.state != WarmState::Pending) {
                    continue;  // claimed by a draw that builds it itself
                }

                entry.state = WarmState::Building;
            }

            GraphicsPipelineDesc desc;
            VkShaderModule modules[2] = {};
            ShaderCode* stages[2] = { &desc.vertex, &desc.fragment };
            bool ok = true;

            for (uint32_t i = 0; i < 2; i++) {
                const std::vector<uint32_t>& code = m_warmCodes.at(r.stages[i].codeKey);
                stages[i]->words = code.data();
                stages[i]->bytes = code.size() * 4;
                stages[i]->entry = r.stages[i].entry;
                stages[i]->constants = r.stages[i].constants;
                stages[i]->constantCount = r.stages[i].constantCount;
                stages[i]->codeKey = r.stages[i].codeKey;
                VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
                info.codeSize = stages[i]->bytes;
                info.pCode = stages[i]->words;
                ok = ok && vk.vkCreateShaderModule(m_device->Handle(), &info, nullptr, &modules[i]) == VK_SUCCESS;
            }

            desc.vertexLayout = r.vertexLayout;
            desc.topology = static_cast<VkPrimitiveTopology>(r.topology);
            desc.polygonMode = static_cast<VkPolygonMode>(r.polygonMode);
            desc.samples = static_cast<VkSampleCountFlagBits>(r.samples);
            desc.alphaToCoverage = r.alphaToCoverage != 0;
            desc.colorCount = r.colorCount;

            for (uint32_t i = 0; i < kMaxColorTargets; i++) {
                desc.colorFormats[i] = static_cast<VkFormat>(r.colorFormats[i]);
                BlendTarget& b = desc.blend[i];
                b.enable = r.blend[i][0] != 0;
                b.srcColor = static_cast<VkBlendFactor>(r.blend[i][1]);
                b.dstColor = static_cast<VkBlendFactor>(r.blend[i][2]);
                b.colorOp = static_cast<VkBlendOp>(r.blend[i][3]);
                b.srcAlpha = static_cast<VkBlendFactor>(r.blend[i][4]);
                b.dstAlpha = static_cast<VkBlendFactor>(r.blend[i][5]);
                b.alphaOp = static_cast<VkBlendOp>(r.blend[i][6]);
                b.writeMask = static_cast<VkColorComponentFlags>(r.blend[i][7]);
            }

            desc.depthFormat = static_cast<VkFormat>(r.depthFormat);
            desc.name = "warm";
            // The same description gives the same key, or the record is not that pipeline: it is not built.
            auto words = std::make_unique<PipelineKeyWords>();
            Compact(desc, *words);
            ok = ok && Hash(*words) == r.key;
            VkPipeline pipeline = ok ? Build(desc, nullptr, modules[0], modules[1]) : VK_NULL_HANDLE;

            for (VkShaderModule module : modules) {
                if (module) {
                    vk.vkDestroyShaderModule(m_device->Handle(), module, nullptr);
                }
            }

            {
                std::lock_guard lock(m_warmLock);
                WarmEntry& entry = m_warm[r.key];
                entry.state = WarmState::Ready;
                entry.pipeline = pipeline;
                entry.words = std::move(words);
                m_warmReport.built += pipeline ? 1u : 0u;
                m_warmReport.refused += pipeline ? 0u : 1u;
                m_warmReport.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            }

            m_warmChanged.notify_all();
        }

        std::lock_guard lock(m_warmLock);
        m_warmReport.done = true;
        m_warmReport.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

    bool Pipelines::TakeWarm(uint64_t key, const PipelineKeyWords& words, VkPipeline& pipeline) {
        std::unique_lock lock(m_warmLock);
        auto found = m_warm.find(key);

        if (found == m_warm.end()) {
            return false;
        }

        if (found->second.state == WarmState::Pending) {
            found->second.state = WarmState::Claimed;
            return false;
        }

        if (found->second.state == WarmState::Building) {
            m_warmReport.waited++;
            m_warmChanged.wait(lock, [&] { return found->second.state != WarmState::Building; });
        }

        if (found->second.state != WarmState::Ready) {
            return false;
        }

        // Built for other words under this key (a record of another description): left to StopWarm, which
        // keeps it for the table's end; the draw builds its own.
        if (found->second.pipeline && (!found->second.words || !(*found->second.words == words))) {
            return false;
        }

        pipeline = found->second.pipeline;
        m_warm.erase(found);

        if (!pipeline) {
            return false;
        }

        m_warmReport.taken++;
        return true;
    }

    void Pipelines::StopWarm() {
        {
            std::lock_guard lock(m_warmLock);
            m_warmStop = true;
        }

        if (m_warmThread.joinable()) {
            m_warmThread.join();
        }

        // What the thread made and no draw asked for is destroyed with the others (apart when its key is taken).
        for (auto& [key, entry] : m_warm) {
            if (entry.state == WarmState::Ready && entry.pipeline && entry.words) {
                const Slot slot = Keep(*entry.words, entry.pipeline);
                if (!m_pipelines.emplace(key, slot).second) {
                    m_sharedKeys.push_back(slot);
                }
            }
        }

        m_warm.clear();
    }

    PipelinesWarmReport Pipelines::WarmReport() {
        std::lock_guard lock(m_warmLock);
        return m_warmReport;
    }

} // namespace wxl::vulkan::render::core
