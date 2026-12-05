// The warm-up thread: the pipelines of the last sessions built in the background, then taken by the draws that ask
// for them (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"

#include <windows.h>

#include <chrono>

namespace wxl::vulkan::render::core {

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
