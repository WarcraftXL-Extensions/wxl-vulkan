// The pipelines' keys: a description compacted to words, hashed once, then looked up in the flat tables
// (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "core/PipelinesInternal.hpp"

#include <algorithm>
#include <cstring>

#include "wxl/host/kernels/Kernels.hpp"

namespace wxl::vulkan::render::core {

    using namespace detail;

    namespace {
        // The one hash of the pipelines' keys and of the programs, XXH3-64 (the hash kernels: the variant
        // chosen at start, the same value bit for bit whichever it is).
        uint64_t Hash64(const void* data, size_t size, uint64_t seed = 0) {
            return host::kernels::Hash64(data, size, seed);
        }
    }

    namespace detail {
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

} // namespace wxl::vulkan::render::core
