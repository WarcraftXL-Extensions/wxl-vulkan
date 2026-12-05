// Graphics pipelines and their cache (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "core/PipelinesInternal.hpp"

#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>

namespace wxl::vulkan::render::core {

    using namespace detail;

    namespace detail {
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

} // namespace wxl::vulkan::render::core
