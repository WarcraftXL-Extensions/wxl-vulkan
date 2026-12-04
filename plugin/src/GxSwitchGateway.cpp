// The switch's gateway (GxSwitchGateway.hpp): the terminal's messages, kept as pending requests until the gateway's
// thread takes them, that thread (one session at a time, switch/SwitchSession.cpp), the answer to RenderGpuQuery, and
// the periodic lines.

#include "GxSwitchGateway.hpp"

#include "HostAccess.hpp"
#include "switch/SwitchStats.hpp"
#include "switch/SwitchStatus.hpp"

#include "wxl/host/protocol/GxSession.hpp"
#include "wxl/host/protocol/VulkanOpcodes.hpp"
#include "wxl/host/transport/Atomic.hpp"

#include <windows.h>

#include <cstring>

namespace wxl::vulkan::plugin
{
    namespace vk = host::protocol::vulkan;

    namespace
    {
        /// The struct at the start of a message's payload, copied out (a payload has no promised alignment); false when the
        /// payload is shorter.
        template <class Message>
        bool ReadMessage(const void* payload, uint32_t bytes, Message& out)
        {
            if (!payload || bytes < sizeof(Message)) return false;
            std::memcpy(&out, payload, sizeof(Message));
            return true;
        }
    }

    void GxSwitchGateway::Pending::CloseHandles()
    {
        if (handle0) CloseHandle(reinterpret_cast<HANDLE>(static_cast<uintptr_t>(handle0)));
        if (handle1) CloseHandle(reinterpret_cast<HANDLE>(static_cast<uintptr_t>(handle1)));
        handle0 = 0;
        handle1 = 0;
    }

    GxSwitchGateway::GxSwitchGateway(GxSwitchOptions options)
        : m_options(std::move(options)), m_status(std::make_unique<sw::SwitchStatus>()), m_stats(std::make_unique<sw::SwitchStats>())
    {
    }

    GxSwitchGateway::~GxSwitchGateway() { Stop(); }

    void GxSwitchGateway::SignalCloseLocked()
    {
        if (m_activeCtrl) host::transport::StoreRelease(m_activeCtrl->closed, 1u);
        if (m_activeDataEvent) SetEvent(static_cast<HANDLE>(m_activeDataEvent));
    }

    void GxSwitchGateway::OnGpuQueryMessage(void* user, uint16_t, const void*, uint32_t)
    {
        auto* self = static_cast<GxSwitchGateway*>(user);
        {
            std::lock_guard guard(self->m_lock);
            self->m_pending.gpuQuery = true;
        }
        self->m_wake.notify_all();
    }

    // A start ends the running session (its stream is closed) and replaces a start or a resize not taken yet.
    void GxSwitchGateway::OnStartMessage(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*             self = static_cast<GxSwitchGateway*>(user);
        vk::GxSwitchStart start{};
        if (!ReadMessage(payload, bytes, start) || (start.streamNameBytes % 2) || bytes - sizeof(start) < start.streamNameBytes) return;
        std::wstring streamName(start.streamNameBytes / 2, L'\0');
        if (start.streamNameBytes) std::memcpy(streamName.data(), static_cast<const uint8_t*>(payload) + sizeof(start), start.streamNameBytes);
        {
            std::lock_guard guard(self->m_lock);
            Pending&        pending = self->m_pending;
            if (pending.start || pending.resize) pending.CloseHandles();
            pending.start       = true;
            pending.resize      = false;
            pending.stop        = false;
            pending.streamName  = std::move(streamName);
            pending.streamBytes = start.streamSectionBytes;
            pending.width       = start.width;
            pending.height      = start.height;
            pending.keyedMutex  = start.keyedMutex;
            pending.flags       = start.flags;
            pending.handle0     = start.sharedHandle0.value;
            pending.handle1     = start.sharedHandle1.value;
            self->SignalCloseLocked();
        }
        self->m_wake.notify_all();
    }

    // A resize is taken by the session between two frames, once the ring is empty (WaitBetweenFrames).
    void GxSwitchGateway::OnResizeMessage(void* user, uint16_t, const void* payload, uint32_t bytes)
    {
        auto*              self = static_cast<GxSwitchGateway*>(user);
        vk::GxSwitchResize resize{};
        if (!ReadMessage(payload, bytes, resize)) return;
        {
            std::lock_guard guard(self->m_lock);
            Pending&        pending = self->m_pending;
            if (pending.resize) pending.CloseHandles();
            pending.resize     = true;
            pending.width      = resize.width;
            pending.height     = resize.height;
            pending.keyedMutex = resize.keyedMutex;
            pending.handle0    = resize.sharedHandle0.value;
            pending.handle1    = resize.sharedHandle1.value;
            if (self->m_activeDataEvent) SetEvent(static_cast<HANDLE>(self->m_activeDataEvent));
        }
        self->m_wake.notify_all();
    }

    void GxSwitchGateway::OnStopMessage(void* user, uint16_t, const void*, uint32_t)
    {
        auto* self = static_cast<GxSwitchGateway*>(user);
        {
            std::lock_guard guard(self->m_lock);
            Pending&        pending = self->m_pending;
            if (pending.start || pending.resize) pending.CloseHandles();
            pending.start  = false;
            pending.resize = false;
            pending.stop   = true;
            self->SignalCloseLocked();
        }
        self->m_wake.notify_all();
    }

    bool GxSwitchGateway::Register()
    {
        const WXL_HostApi& host = Host();
        const bool registered = host.RegisterMessage(vk::kMessageRenderGpuQuery, &GxSwitchGateway::OnGpuQueryMessage, this) &&
                                host.RegisterMessage(vk::kMessageGxSwitchStart, &GxSwitchGateway::OnStartMessage, this) &&
                                host.RegisterMessage(vk::kMessageGxSwitchResize, &GxSwitchGateway::OnResizeMessage, this) &&
                                host.RegisterMessage(vk::kMessageGxSwitchStop, &GxSwitchGateway::OnStopMessage, this);
        if (!registered)
        {
            Log::Info("gx switch: the host refused a message handler (opcodes {} to {})", vk::kMessageRenderGpuQuery, vk::kMessageGxSwitchStop);
            return false;
        }
        m_thread = std::jthread([this](std::stop_token stop) { Loop(stop); });
        return true;
    }

    void GxSwitchGateway::Stop()
    {
        if (!m_thread.joinable()) return;
        m_thread.request_stop();
        {
            std::lock_guard guard(m_lock);
            SignalCloseLocked();
            m_wake.notify_all();
        }
        m_thread.join();
        std::lock_guard guard(m_lock);
        m_pending.CloseHandles();
    }

    void GxSwitchGateway::HandleGpuQuery()
    {
        if (m_options.probeDone.valid()) m_options.probeDone.wait();

        vk::RenderGpuReply reply{};
        std::string        text;
        if (m_options.probeResult)
        {
            const wxl::vulkan::render::ProbeResult& r = *m_options.probeResult;
            reply.floorMet               = r.floorMet ? 1u : 0u;
            reply.keyedMutex             = r.floorMet && r.chosen.caps.win32KeyedMutex ? 1u : 0u;
            reply.luidLow                = static_cast<uint32_t>(r.chosen.luid & 0xFFFFFFFFull);
            reply.luidHigh               = static_cast<int32_t>(static_cast<uint32_t>(r.chosen.luid >> 32));
            text                         = r.floorMet ? r.line : (r.fatalReason.empty() ? r.line : r.fatalReason);
        }
        else
        {
            text = "no probe result";
        }
        sw::PostWithText(reply, text);
        Log::Info("gx switch: RenderGpuReply floorMet={} keyedMutex={} LUID={:08x}:{:08x} ({})", reply.floorMet,
                  reply.keyedMutex, static_cast<uint32_t>(reply.luidHigh), reply.luidLow, text);
    }

    // The gateway's thread: waits for a request, answers a GPU query, runs one session at a time (RunSession returns
    // when the session ends: a stop, a new start, a failure, or the engine's stop).
    void GxSwitchGateway::Loop(std::stop_token stop)
    {
        SetThreadDescription(GetCurrentThread(), L"wxl-host-gx-switch");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        std::stop_callback wake(stop, [this] {
            std::lock_guard guard(m_lock);
            SignalCloseLocked();
            m_wake.notify_all();
        });

        while (!stop.stop_requested())
        {
            bool    doQuery = false;
            Pending req;
            {
                std::unique_lock guard(m_lock);
                m_wake.wait(guard,
                            [&] { return stop.stop_requested() || m_pending.gpuQuery || m_pending.start || m_pending.stop; });
                if (stop.stop_requested()) break;
                if (m_pending.gpuQuery)
                {
                    m_pending.gpuQuery = false;
                    doQuery            = true;
                }
                if (m_pending.stop && !m_pending.start)
                {
                    m_pending.stop = false;
                    m_status->Stopped("GxSwitchStop");
                }
                if (m_pending.start)
                {
                    req               = m_pending;
                    m_pending.start   = false;
                    m_pending.stop    = false;
                    m_pending.handle0 = 0;
                    m_pending.handle1 = 0;
                }
            }
            if (doQuery) HandleGpuQuery();
            if (req.start) RunSession(stop, std::move(req));
        }
    }

    void GxSwitchGateway::LogPeriodic() { m_stats->LogPeriodic(m_active); }
}
