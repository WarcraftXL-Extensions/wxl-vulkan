// The stream's programs: each DX9 shader taken from the session's library or translated now to SPIR-V,
// with its variant without the alpha test.
//
// Used by the live switch session and by wxl-vulkan-gx-replay alike.

#include "replay/ReplayExecutor.hpp"

#include <format>

namespace wxl::vulkan::render::replay {

    bool ReplayExecutor::OnShader(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code) {
        if (m_steady && m_shaders.contains(rec.id)) return true;  // a steady frame: translated already
        const double start      = NowUs();
        bool         translated = false;
        const bool   ok         = ShaderOne(rec, name, code, translated);
        m_frameLoading.shaderUs += NowUs() - start;
        ++m_frameLoading.shaders;
        ++(translated ? m_frameLoading.shadersTranslated : m_frameLoading.shadersFromLibrary);
        return ok;
    }

    std::shared_ptr<const legacy::Dx9Module> ReplayExecutor::ShaderModule(std::span<const uint8_t> code, legacy::Dx9Variant variant, bool& translated) {
        if (m_library) {
            bool made = false;
            auto module = m_library->Get(code, variant, &made);
            translated  = translated || made;
            return module;
        }
        translated = true;
        return std::make_shared<const legacy::Dx9Module>(legacy::TranslateDx9Module(code, variant));
    }

    bool ReplayExecutor::ShaderOne(const cap::ShaderRecord& rec, std::string_view name, const uint8_t* code, bool& translated) {
        m_report.shaders++;
        TranslatedShader entry;
        entry.target = rec.target;
        entry.name   = std::string(name);

        const std::span<const uint8_t> bytes(code, code ? rec.codeSize : 0u);
        // The program as tools/device_fault.py names it (its key in the pack), for the trail and the loss's list.
        if (!bytes.empty()) entry.dx9Hash = legacy::Dx9KeyOf(bytes.data(), bytes.size(), legacy::Dx9Variant::Default).hash;
        entry.dx9Size = static_cast<uint32_t>(bytes.size());
        const auto                     base = ShaderModule(bytes, legacy::Dx9Variant::Default, translated);
        if (base->Valid()) {
            entry.valid       = true;
            entry.translation = base->translation;
            entry.codeKey     = core::Pipelines::CodeKey(entry.translation.spirv.data(), entry.translation.spirv.size() * 4);
            m_report.shadersTranslated++;
            // The module without the alpha test: a module that may discard a pixel makes the GPU test
            // and write depth after the program for every draw, where D3D9's drivers do it only for the draws
            // whose alpha test is on.
            if (legacy::HasNoAlphaTestVariant(*base)) {
                const auto noTest = ShaderModule(bytes, legacy::Dx9Variant::NoAlphaTest, translated);
                if (noTest->Valid()) {
                    entry.noAlphaTest    = noTest->translation;
                    entry.noAlphaTestKey = core::Pipelines::CodeKey(entry.noAlphaTest.spirv.data(), entry.noAlphaTest.spirv.size() * 4);
                }
            }
            if (!translated) m_report.shadersFromLibrary++;
            if (!m_opt.shaderDump.empty()) DumpShader(entry, rec.id);
        } else {
            entry.valid = false;
            entry.error = base->error.empty() ? "empty or untranslated bytecode" : base->error;
            m_report.shadersRefused++;
            if (m_report.shaderNotes.size() < 32) {
                m_report.shaderNotes.push_back(std::format("{} ({}): {}", entry.name, rec.target, entry.error));
            }
            if (m_opt.strictShaders) {
                m_report.error = std::format("shader refused '{}': {}", entry.name, entry.error);
                return false;
            }
        }
        m_shaders[rec.id] = std::move(entry);
        return true;
    }

} // namespace wxl::vulkan::render::replay
