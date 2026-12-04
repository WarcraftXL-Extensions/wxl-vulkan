// The extension's side of the Vulkan switch (SwitchDisplay.hpp): the session with the engine's Vulkan plugin. The plugin's
// messages (protocol/VulkanOpcodes.hpp) travel as plugin messages through the host's service; their handlers run on the
// host's receiver thread.

#include "gx/switch/SwitchDisplay.hpp"

#include "gx/switch/SwitchDisplayInternal.hpp"
#include "host/HostPort.hpp"
#include "wxl/host/protocol/VulkanOpcodes.hpp"
#include "wxl/host/transport/Atomic.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <vector>

namespace gm = wxl::host::protocol::gxsession;

namespace wxl::vulkan::extension::gx::sw
{
    using namespace internal;
    namespace vk = host::protocol::vulkan;

    void SwitchDisplay::Register()
    {
        if (!m_gpuEvent) m_gpuEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!m_statusEvent) m_statusEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        m_host.OnMessage(vk::kMessageRenderGpuReply, &SwitchDisplay::OnGpuReply, this);
        m_host.OnMessage(vk::kMessageGxSwitchStatus, &SwitchDisplay::OnStatus, this);
    }

    void __cdecl SwitchDisplay::OnGpuReply(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*              self = static_cast<SwitchDisplay*>(user);
        vk::RenderGpuReply r{};
        if (!payload || bytes < sizeof(r)) return;
        std::memcpy(&r, payload, sizeof(r));
        if (bytes - sizeof(r) < r.textBytes) return;
        {
            std::lock_guard guard(self->m_replyLock);
            self->m_gpu.floorMet   = r.floorMet != 0;
            self->m_gpu.keyedMutex = r.keyedMutex != 0;
            self->m_gpu.luidLow    = r.luidLow;
            self->m_gpu.luidHigh   = r.luidHigh;
            self->m_gpu.line.assign(static_cast<const char*>(payload) + sizeof(r), r.textBytes);
        }
        SetEvent(self->m_gpuEvent);
    }

    void __cdecl SwitchDisplay::OnStatus(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*              self = static_cast<SwitchDisplay*>(user);
        vk::GxSwitchStatus r{};
        if (!payload || bytes < sizeof(r)) return;
        std::memcpy(&r, payload, sizeof(r));
        if (bytes - sizeof(r) < r.textBytes) return;
        {
            std::lock_guard guard(self->m_replyLock);
            // A failure's reason (state 2) is kept over the "stopped" (state 3) the plugin sends after it,
            // so that the game's last line says why the stream ended.
            const bool keepReason = r.state == 3 && self->m_statusState == 2 && !self->m_statusText.empty();
            self->m_statusState   = r.state;
            if (!keepReason) self->m_statusText.assign(static_cast<const char*>(payload) + sizeof(r), r.textBytes);
        }
        // A stop or a refusal the plugin sends on its own (its session failed) closes the stream: a frame waited
        // for in Show then ends at once with the reason instead of its timeout.
        if (r.state != 1 && self->m_control) host::transport::StoreRelease(self->m_control->closed, 1u);
        SetEvent(self->m_statusEvent);
    }

    bool SwitchDisplay::QueryGpu(std::string& error)
    {
        ResetEvent(m_gpuEvent);
        vk::RenderGpuQuery query{};
        if (!m_host.Post(vk::kMessageRenderGpuQuery, &query, sizeof(query))) return error = "RenderGpuQuery not sent", false;
        if (WaitForSingleObject(m_gpuEvent, kReplyTimeoutMs) != WAIT_OBJECT_0)
            return error = std::format("no RenderGpuReply from the engine's Vulkan plugin in {} ms", kReplyTimeoutMs), false;
        std::lock_guard guard(m_replyLock);
        if (!m_gpu.floorMet)
            return error = m_gpu.line.empty() ? std::string("no GPU meets the Vulkan 1.3 floor") : m_gpu.line, false;
        // Wine's keyed mutex is local to the process that made the image: the engine's acquire of it fails.
        const bool wine = GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr;
        m_keyedMutex    = m_gpu.keyedMutex && (m_keyedMutexMode == 1 || (m_keyedMutexMode == 2 && !wine));
        return true;
    }

    bool SwitchDisplay::WaitStatus(const char* what, std::string& error)
    {
        if (WaitForSingleObject(m_statusEvent, kReplyTimeoutMs) != WAIT_OBJECT_0)
            return error = std::format("no answer from the engine to {} in {} ms", what, kReplyTimeoutMs), false;
        std::lock_guard guard(m_replyLock);
        if (m_statusState == 1) return true;
        error = m_statusText.empty() ? std::format("{} refused (state {})", what, m_statusState) : m_statusText;
        return false;
    }

    bool SwitchDisplay::Start(HWND hwnd, uint32_t width, uint32_t height, std::string& error)
    {
        const double t0 = NowUs();
        if (m_started) return error = "already started", false;
        if (!m_gpuEvent || !m_statusEvent) return error = "SwitchDisplay::Register was not called", false;
        if (!width || !height) return error = std::format("size {}x{}", width, height), false;
        if (!m_host.EnsureReady()) return error = "the engine is not ready (see the host's log)", false;
        if (!QueryGpu(error)) return false;

        m_engine = OpenProcess(PROCESS_DUP_HANDLE, FALSE, m_host.EnginePid());
        if (!m_engine) return error = std::format("OpenProcess(PROCESS_DUP_HANDLE) on the engine: error {}", GetLastError()), false;
        if (!MakeDevice(error) || !MakeSwapChain(hwnd, width, height, error) || !MakeStream(error)) return false;

        uint32_t handle0 = 0, handle1 = 0;
        if (!MakeSharedPair(width, height, handle0, handle1, error)) return false;

        ResetEvent(m_statusEvent);
        vk::GxSwitchStart start{};
        start.width              = width;
        start.height             = height;
        start.keyedMutex         = m_keyedMutex ? 1u : 0u;
        start.sharedHandle0      = host::protocol::Handle{ handle0 };
        start.sharedHandle1      = host::protocol::Handle{ handle1 };
        start.streamSectionBytes = gm::kStreamBytes;
        start.streamNameBytes    = static_cast<uint32_t>(m_streamName.size() * sizeof(wchar_t));
        // The struct and the UTF-16 name of the stream section after it, in one message.
        std::vector<uint8_t> message(sizeof start + start.streamNameBytes);
        std::memcpy(message.data(), &start, sizeof start);
        std::memcpy(message.data() + sizeof start, m_streamName.data(), start.streamNameBytes);
        if (!m_host.Post(vk::kMessageGxSwitchStart, message.data(), static_cast<uint32_t>(message.size())))
            return error = "GxSwitchStart not sent", false;
        if (!WaitStatus("GxSwitchStart", error)) return false;

        m_width     = width;
        m_height    = height;
        m_submitted = 0;
        m_started   = true;
        m_startMs   = (NowUs() - t0) / 1000.0;
        return true;
    }

    bool SwitchDisplay::Resize(uint32_t width, uint32_t height, std::string& error)
    {
        if (!m_started || !width || !height || (width == m_width && height == m_height)) return true;
        ReleaseSharedPair();
        if (m_swapChain)
        {
            const HRESULT hr = m_swapChain->ResizeBuffers(kSwapChainBuffers, width, height, kImageFormat,
                                                          m_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
            if (FAILED(hr)) return error = Hr(std::format("ResizeBuffers {}x{}", width, height).c_str(), hr), false;
        }
        uint32_t handle0 = 0, handle1 = 0;
        if (!MakeSharedPair(width, height, handle0, handle1, error)) return false;

        ResetEvent(m_statusEvent);
        vk::GxSwitchResize resize{};
        resize.width         = width;
        resize.height        = height;
        resize.keyedMutex    = m_keyedMutex ? 1u : 0u;
        resize.sharedHandle0 = host::protocol::Handle{ handle0 };
        resize.sharedHandle1 = host::protocol::Handle{ handle1 };
        if (!m_host.Post(vk::kMessageGxSwitchResize, &resize, sizeof(resize))) return error = "GxSwitchResize not sent", false;
        if (!WaitStatus("GxSwitchResize", error)) return false;
        m_width  = width;
        m_height = height;
        return true;
    }

    void SwitchDisplay::Stop()
    {
        if (m_control)
        {
            host::transport::StoreRelease(m_control->closed, 1u);
            if (m_dataEvent) SetEvent(m_dataEvent);
        }
        if (m_started)
        {
            ResetEvent(m_statusEvent);
            vk::GxSwitchStop stop{};
            // Not ready: the host's link is down and no message can reach the engine.
            if (m_host.IsReady() && m_host.Post(vk::kMessageGxSwitchStop, &stop, sizeof(stop)))
                WaitForSingleObject(m_statusEvent, 2000);  // the engine let go of the images
        }
        m_started = false;
        ReleaseSharedPair();
        Release(m_probe);
        Release(m_media);
        Release(m_swapChain);
        StopFence();
        Release(m_context);
        Release(m_device);
        Release(m_adapter);
        Release(m_factory);
        Close(m_doneEvent);
        Close(m_spaceEvent);
        Close(m_dataEvent);
        if (m_view) UnmapViewOfFile(m_view);
        m_view    = nullptr;
        m_control = nullptr;
        m_ring    = nullptr;
        Close(m_mapping);
        Close(m_engine);
    }
}
