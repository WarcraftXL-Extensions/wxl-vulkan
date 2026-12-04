// The reading side of the switch's GXST stream (SwitchRing.hpp).

#include "switch/SwitchRing.hpp"

#include "wxl/host/transport/Atomic.hpp"

#include <chrono>

namespace wxl::vulkan::plugin::sw
{
    namespace gm = wxl::host::protocol::gxsession;

    namespace
    {
        double MicrosSince(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
    }

    bool RingReader::HasBytes() const { return host::transport::LoadAcquire(m_ctrl.writePos) != m_ctrl.readPos; }

    bool RingReader::Closed() const { return host::transport::LoadAcquire(m_ctrl.closed) != 0; }

    void RingReader::WaitForBytes(uint32_t ms) const { WaitForSingleObject(m_dataEvent, ms); }

    RingReader::Result RingReader::Next(host::capture::ChunkHeader& header, const uint8_t*& payload, uint32_t& padded, double* headerWaitUs,
                                        ChunkTiming& timing, uint32_t* signals)
    {
        timing = {};
        header    = {};
        payload   = nullptr;
        padded    = 0;
        m_inPlace = 0;

        // The header's wait is timed only when the ring lacks the header (a wait is what is measured).
        const bool headerThere = host::transport::LoadAcquire(m_ctrl.writePos) - m_ctrl.readPos >= sizeof(header);
        const bool timeHeader  = headerWaitUs && !headerThere;
        const auto headerStart = timeHeader ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool headerOk    = gm::ReadRing(m_ctrl, m_ring, m_dataEvent, m_spaceEvent, &header, sizeof(header), signals);
        if (timeHeader) *headerWaitUs += MicrosSince(headerStart);
        if (!headerOk) return Result::closed;

        timing.hot   = header.id == host::capture::kChunkDraw || header.id == host::capture::kChunkState ||
                       header.id == host::capture::kChunkRenderStates || header.id == host::capture::kChunkConstants;
        timing.timed = !timing.hot || (m_hotSeq++ % m_sample == 0);

        padded = (header.size + 3u) & ~3u;
        if (padded > gm::kStreamDataBytes) return Result::tooLarge;

        // The payload is timed with its chunk, and always when the ring lacks its bytes (a wait).
        const bool payloadWait  = !timing.timed && padded > 0 && host::transport::LoadAcquire(m_ctrl.writePos) - m_ctrl.readPos < padded;
        const bool timePayload  = timing.timed || payloadWait;
        const auto payloadStart = timePayload ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        payload                 = m_copy.data();
        if (padded > 0)
        {
            if (!gm::PeekRing(m_ctrl, m_ring, m_dataEvent, padded, payload)) return Result::closed;
            if (payload)
            {
                m_inPlace = padded;
            }
            else
            {
                m_copy.resize(padded);
                if (!gm::ReadRing(m_ctrl, m_ring, m_dataEvent, m_spaceEvent, m_copy.data(), padded, signals)) return Result::closed;
                payload = m_copy.data();
            }
        }
        if (timePayload) timing.payloadUs = MicrosSince(payloadStart);
        return Result::ok;
    }

    void RingReader::Release(uint32_t* signals)
    {
        if (m_inPlace) gm::SkipRing(m_ctrl, m_spaceEvent, m_inPlace, signals);
        m_inPlace = 0;
    }
}
