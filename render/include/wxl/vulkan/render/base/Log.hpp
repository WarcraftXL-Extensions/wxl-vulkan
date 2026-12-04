// Where the renderer's lines go. The renderer never picks a log file itself: whoever creates it hands
// it a sink (the client's gx.log, a tool's standard output, a test's buffer).
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_BASE_LOG_HPP
#define WXL_VULKAN_RENDER_BASE_LOG_HPP

#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace wxl::vulkan::render {

    enum class LogLevel {
        Info,
        Warning,
        Error,
    };

    /// A line's destination: @p user is the sink's own pointer, @p line has no trailing newline.
    using LogSinkFunction = void (*)(void* user, LogLevel level, std::string_view line);

    class Logger {
        public:
        Logger() = default;

        Logger(LogSinkFunction sink, void* user) : m_sink(sink), m_user(user) {
        }

        void Write(LogLevel level, std::string_view line) const {
            if (m_sink) {
                m_sink(m_user, level, line);
            }
        }

        template <class... Args>
        void Info(std::format_string<Args...> format, Args&&... args) const {
            if (m_sink) {
                Write(LogLevel::Info, std::format(format, std::forward<Args>(args)...));
            }
        }

        template <class... Args>
        void Warning(std::format_string<Args...> format, Args&&... args) const {
            if (m_sink) {
                Write(LogLevel::Warning, std::format(format, std::forward<Args>(args)...));
            }
        }

        template <class... Args>
        void Error(std::format_string<Args...> format, Args&&... args) const {
            if (m_sink) {
                Write(LogLevel::Error, std::format(format, std::forward<Args>(args)...));
            }
        }

        private:
        LogSinkFunction m_sink = nullptr;
        void* m_user = nullptr;
    };

} // namespace wxl::vulkan::render

#endif
