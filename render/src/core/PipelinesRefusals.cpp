// The refused pipelines: what the GPU cannot do checked before the driver sees it, then each refusal said with its
// VkResult and description, its programs written beside the cache (Pipelines.hpp).
//
// Vulkan 1.3 RHI / core component.

#include "wxl/vulkan/render/core/Pipelines.hpp"
#include "core/PipelinesInternal.hpp"

#include <windows.h>

#include <cstdio>
#include <filesystem>
#include <format>

namespace wxl::vulkan::render::core {

    using namespace detail;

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
