// For tools and tests only, never the library: a SPIR-V module checked by the validator of SPIRV-Tools
// against Vulkan 1.3's rules (what spirv-val --target-env vulkan1.3 says), and its disassembly. Built
// with RENDER_HAVE_SPIRV_TOOLS=1 (cmake/SpirvTools.cmake); without it, Validate says so and fails.

#ifndef RENDER_LEGACY_SPIRVVALIDATE_HPP
#define RENDER_LEGACY_SPIRVVALIDATE_HPP

#include <cstdint>
#include <string>
#include <vector>

#if RENDER_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

namespace wxl::vulkan::render::legacy {

    class SpirvValidator {
        public:
        SpirvValidator() {
#if RENDER_HAVE_SPIRV_TOOLS
            m_context = spvContextCreate(SPV_ENV_VULKAN_1_3);
#endif
        }

        ~SpirvValidator() {
#if RENDER_HAVE_SPIRV_TOOLS
            spvContextDestroy(m_context);
#endif
        }

        SpirvValidator(const SpirvValidator&) = delete;
        SpirvValidator& operator=(const SpirvValidator&) = delete;

        static constexpr bool Available() {
            return RENDER_HAVE_SPIRV_TOOLS != 0;
        }

        /// True when @p words is a valid module; else false with the validator's message.
        bool Validate(const std::vector<uint32_t>& words, std::string* message) const {
#if RENDER_HAVE_SPIRV_TOOLS
            spv_diagnostic diagnostic = nullptr;
            const spv_result_t result = spvValidateBinary(m_context, words.data(), words.size(), &diagnostic);

            if (message) {
                *message = diagnostic && diagnostic->error ? diagnostic->error : "";
            }

            spvDiagnosticDestroy(diagnostic);
            return result == SPV_SUCCESS;
#else
            (void)words;

            if (message) {
                *message = "built without SPIRV-Tools";
            }

            return false;
#endif
        }

        /// The module as text, for a report.
        std::string Disassemble(const std::vector<uint32_t>& words) const {
#if RENDER_HAVE_SPIRV_TOOLS
            spv_text text = nullptr;
            spv_diagnostic diagnostic = nullptr;
            std::string out;

            if (spvBinaryToText(m_context, words.data(), words.size(), SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES | SPV_BINARY_TO_TEXT_OPTION_INDENT,
                    &text, &diagnostic) == SPV_SUCCESS) {
                out.assign(text->str, text->length);
            } else if (diagnostic && diagnostic->error) {
                out = diagnostic->error;
            }

            spvTextDestroy(text);
            spvDiagnosticDestroy(diagnostic);
            return out;
#else
            (void)words;
            return {};
#endif
        }

        private:
#if RENDER_HAVE_SPIRV_TOOLS
        spv_context m_context = nullptr;
#endif
    };

} // namespace wxl::vulkan::render::legacy

#endif
