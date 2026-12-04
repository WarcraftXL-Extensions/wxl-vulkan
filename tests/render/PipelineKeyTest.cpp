// The pipelines' key: a description compacted into words, hashed once with XXH3. No GPU.
//
// What the key must guarantee: two descriptions that differ in a field the pipeline is made from give two keys, and
// what the pipeline is not made from (the topology within its class, the array entries past their counts, a blend
// target past colorCount, the name) gives the same key.

#include <doctest/doctest.h>

#include "wxl/host/cpu/Features.hpp"
#include "wxl/host/kernels/Kernels.hpp"
#include "wxl/vulkan/render/core/Pipelines.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <vector>

using namespace wxl::vulkan::render;
using core::GraphicsPipelineDesc;
using core::Pipelines;
using core::PipelineKeyWords;

namespace {
    const uint32_t kConstants[2] = { 7, 9 };

    GraphicsPipelineDesc Typical() {
        GraphicsPipelineDesc d;
        d.vertex.codeKey = 0x1111222233334444ull;
        d.vertex.entry = "main";
        d.fragment.codeKey = 0x5555666677778888ull;
        d.fragment.entry = "main";
        d.vertexLayout.bindingCount = 2;
        d.vertexLayout.bindings[0] = { 0, 32, VK_VERTEX_INPUT_RATE_VERTEX };
        d.vertexLayout.bindings[1] = { 1, 0, VK_VERTEX_INPUT_RATE_VERTEX };
        d.vertexLayout.attributeCount = 3;
        d.vertexLayout.attributes[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 };
        d.vertexLayout.attributes[1] = { 3, 0, VK_FORMAT_R8G8B8A8_UNORM, 12 };
        d.vertexLayout.attributes[2] = { 7, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0 };
        d.colorFormats[0] = VK_FORMAT_B8G8R8A8_UNORM;
        d.depthFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        d.blend[0].enable = true;
        d.blend[0].srcColor = VK_BLEND_FACTOR_SRC_ALPHA;
        d.blend[0].dstColor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        d.name = "typical";
        return d;
    }

    PipelineKeyWords Words(const GraphicsPipelineDesc& d) {
        PipelineKeyWords w;
        Pipelines::Compact(d, w);
        return w;
    }
}

TEST_CASE("pipeline key: the key is the hash of the words, the same description gives the same key") {
    const GraphicsPipelineDesc a = Typical();
    const PipelineKeyWords words = Words(a);
    CHECK(words.count > 0);
    CHECK(words.count <= PipelineKeyWords::kMaxWords);
    CHECK(Pipelines::Key(a) == Pipelines::Hash(words));
    CHECK(Pipelines::Key(a) == Pipelines::Key(Typical()));

    // What the pipeline is not made from.
    GraphicsPipelineDesc b = Typical();
    b.name = "another name";
    b.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;                        // the same class: dynamic
    b.vertexLayout.attributes[5] = { 9, 3, VK_FORMAT_R32_SFLOAT, 44 };       // past attributeCount
    b.vertexLayout.bindings[3] = { 3, 16, VK_VERTEX_INPUT_RATE_INSTANCE };  // past bindingCount
    b.blend[2].enable = true;                                                // past colorCount
    b.colorFormats[3] = VK_FORMAT_R32_SFLOAT;
    std::string entry = "main";  // the same entry point at another address
    b.vertex.entry = entry.c_str();
    CHECK(Words(b) == words);
    CHECK(Pipelines::Key(b) == Pipelines::Key(a));
}

TEST_CASE("pipeline key: every field the pipeline is made from changes the words and the key") {
    const GraphicsPipelineDesc base = Typical();
    const PipelineKeyWords baseWords = Words(base);
    const uint64_t baseKey = Pipelines::Key(base);

    const std::vector<std::pair<const char*, std::function<void(GraphicsPipelineDesc&)>>> changes = {
        { "vertex program", [](GraphicsPipelineDesc& d) { d.vertex.codeKey ^= 1; } },
        { "pixel program", [](GraphicsPipelineDesc& d) { d.fragment.codeKey ^= 1ull << 40; } },
        { "vertex entry", [](GraphicsPipelineDesc& d) { d.vertex.entry = "FixedVs"; } },
        { "pixel entry", [](GraphicsPipelineDesc& d) { d.fragment.entry = "FixedPs"; } },
        { "entries swapped across stages", [](GraphicsPipelineDesc& d) { d.vertex.entry = "mai"; d.fragment.entry = "nmain"; } },
        { "vertex constants", [](GraphicsPipelineDesc& d) { d.vertex.constants = kConstants; d.vertex.constantCount = 1; } },
        { "pixel constants", [](GraphicsPipelineDesc& d) { d.fragment.constants = kConstants; d.fragment.constantCount = 2; } },
        { "a constant's value", [](GraphicsPipelineDesc& d) { d.fragment.constants = kConstants + 1; d.fragment.constantCount = 1; } },
        { "binding count", [](GraphicsPipelineDesc& d) { d.vertexLayout.bindingCount = 1; } },
        { "binding stride", [](GraphicsPipelineDesc& d) { d.vertexLayout.bindings[0].stride = 36; } },
        { "binding rate", [](GraphicsPipelineDesc& d) { d.vertexLayout.bindings[1].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE; } },
        { "attribute count", [](GraphicsPipelineDesc& d) { d.vertexLayout.attributeCount = 2; } },
        { "attribute location", [](GraphicsPipelineDesc& d) { d.vertexLayout.attributes[1].location = 4; } },
        { "attribute binding", [](GraphicsPipelineDesc& d) { d.vertexLayout.attributes[2].binding = 0; } },
        { "attribute format", [](GraphicsPipelineDesc& d) { d.vertexLayout.attributes[0].format = VK_FORMAT_R32G32_SFLOAT; } },
        { "attribute offset", [](GraphicsPipelineDesc& d) { d.vertexLayout.attributes[1].offset = 16; } },
        { "topology class", [](GraphicsPipelineDesc& d) { d.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; } },
        { "polygon mode", [](GraphicsPipelineDesc& d) { d.polygonMode = VK_POLYGON_MODE_LINE; } },
        { "samples", [](GraphicsPipelineDesc& d) { d.samples = VK_SAMPLE_COUNT_4_BIT; } },
        { "alpha to coverage", [](GraphicsPipelineDesc& d) { d.alphaToCoverage = true; } },
        { "colour count", [](GraphicsPipelineDesc& d) { d.colorCount = 2; } },
        { "colour format", [](GraphicsPipelineDesc& d) { d.colorFormats[0] = VK_FORMAT_R8G8B8A8_UNORM; } },
        { "depth format", [](GraphicsPipelineDesc& d) { d.depthFormat = VK_FORMAT_UNDEFINED; } },
        { "blend on", [](GraphicsPipelineDesc& d) { d.blend[0].enable = false; } },
        { "blend src colour", [](GraphicsPipelineDesc& d) { d.blend[0].srcColor = VK_BLEND_FACTOR_ONE; } },
        { "blend dst colour", [](GraphicsPipelineDesc& d) { d.blend[0].dstColor = VK_BLEND_FACTOR_ONE; } },
        { "blend colour op", [](GraphicsPipelineDesc& d) { d.blend[0].colorOp = VK_BLEND_OP_SUBTRACT; } },
        { "blend src alpha", [](GraphicsPipelineDesc& d) { d.blend[0].srcAlpha = VK_BLEND_FACTOR_ZERO; } },
        { "blend dst alpha", [](GraphicsPipelineDesc& d) { d.blend[0].dstAlpha = VK_BLEND_FACTOR_ONE; } },
        { "blend alpha op", [](GraphicsPipelineDesc& d) { d.blend[0].alphaOp = VK_BLEND_OP_MAX; } },
        { "write mask", [](GraphicsPipelineDesc& d) { d.blend[0].writeMask = VK_COLOR_COMPONENT_R_BIT; } },
    };

    std::vector<uint64_t> keys = { baseKey };
    for (const auto& [what, change] : changes) {
        CAPTURE(what);
        GraphicsPipelineDesc d = Typical();
        change(d);
        CHECK_FALSE(Words(d) == baseWords);
        CHECK(Pipelines::Key(d) != baseKey);
        keys.push_back(Pipelines::Key(d));
    }
    std::sort(keys.begin(), keys.end());
    CHECK(std::adjacent_find(keys.begin(), keys.end()) == keys.end());
}

TEST_CASE("pipeline key: the same key whichever kernel variant hashes it") {
    const GraphicsPipelineDesc d = Typical();
    const uint64_t base = Pipelines::Key(d);  // before Select: the base variant
    wxl::host::kernels::Select(wxl::host::kernels::Request{}, wxl::host::cpu::Detect());
    CHECK(Pipelines::Key(d) == base);
    // A program's hash: the words as they are, the same value as before Select.
    const uint32_t program[5] = { 0x07230203u, 0x00010300u, 1, 2, 3 };
    const uint64_t code = Pipelines::CodeKey(program, sizeof(program));
    wxl::host::kernels::Request sse2;
    sse2.automatic = false;
    sse2.cap = wxl::host::kernels::Level::Sse2;
    wxl::host::kernels::Select(sse2, wxl::host::cpu::Detect());
    CHECK(Pipelines::CodeKey(program, sizeof(program)) == code);
    CHECK(Pipelines::Key(d) == base);
}
