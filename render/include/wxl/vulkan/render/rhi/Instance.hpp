// The Vulkan instance: the loader found, the API version checked, and the validation layer on request.
//
// Vulkan 1.3 RHI / core component. The host presents nothing
// (wxl_docs: host/vulkan-design/presentation.md#who-owns-what), so the instance asks for no surface extension;
// the validation messages are counted, for the tests that require none.

#ifndef WXL_VULKAN_RENDER_RHI_INSTANCE_HPP
#define WXL_VULKAN_RENDER_RHI_INSTANCE_HPP

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>
#include "wxl/vulkan/render/base/Log.hpp"
#include "wxl/vulkan/render/base/Result.hpp"
#include "wxl/vulkan/render/rhi/Adapter.hpp"
#include "wxl/vulkan/render/rhi/Vulkan.hpp"

namespace wxl::vulkan::render::rhi {

    /// Where the validation layer's messages go, and their count.
    struct ValidationSink {
        Logger log;
        std::atomic<uint32_t>* count = nullptr;
    };

    struct InstanceDesc {
        const char* application = "wxl-host";
        uint32_t applicationVersion = 0;
        bool validation = false; ///< VK_LAYER_KHRONOS_validation and its messages in the log, when installed
        Logger log;
    };

    class Instance {
        public:
        /// Fails when there is no loader or when the loader is older than Vulkan 1.3.
        static Result<std::unique_ptr<Instance>> Create(const InstanceDesc& desc);

        ~Instance();
        Instance(const Instance&) = delete;
        Instance& operator=(const Instance&) = delete;

        VkInstance Handle() const {
            return m_instance;
        }

        /// The loader's version (vkEnumerateInstanceVersion).
        uint32_t LoaderVersion() const {
            return m_loaderVersion;
        }

        bool Validation() const {
            return m_messenger != VK_NULL_HANDLE;
        }

        /// Warnings and errors the validation layer wrote so far.
        uint32_t ValidationMessages() const {
            return m_validationMessages.load(std::memory_order_relaxed);
        }

        const Logger& Log() const {
            return m_log;
        }

        /// The adapters, checked against the floor (enumerated once).
        const std::vector<AdapterInfo>& Adapters();

        private:
        Instance() = default;

        VkInstance m_instance = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
        uint32_t m_loaderVersion = 0;
        bool m_enumerated = false;
        std::vector<AdapterInfo> m_adapters;
        Logger m_log;
        ValidationSink m_messengerUser;
        std::atomic<uint32_t> m_validationMessages { 0 };
    };

} // namespace wxl::vulkan::render::rhi

#endif
