// An expected failure, returned rather than thrown: a value, or the reason there is none. The
// renderer throws nothing; a broken invariant goes to the client's fatal path instead.
//
// Vulkan 1.3 RHI / core component.

#ifndef WXL_VULKAN_RENDER_BASE_RESULT_HPP
#define WXL_VULKAN_RENDER_BASE_RESULT_HPP

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace wxl::vulkan::render {

    struct Error {
        std::string what;
        int32_t code = 0; ///< the VkResult when the failure came from Vulkan, else 0
    };

    template <class T>
    class [[nodiscard]] Result {
        public:
        Result(T value) : m_state(std::move(value)) {
        }

        Result(Error error) : m_state(std::move(error)) {
        }

        explicit operator bool() const {
            return m_state.index() == 0;
        }

        T& Value() {
            return std::get<0>(m_state);
        }

        const T& Value() const {
            return std::get<0>(m_state);
        }

        const Error& Failure() const {
            return std::get<1>(m_state);
        }

        private:
        std::variant<T, Error> m_state;
    };

} // namespace wxl::vulkan::render

#endif
